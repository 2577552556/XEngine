
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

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

constexpr int kNumExperts = 256;
constexpr int kBlockM = 16;

// Specialization for 64 pairs. Invalid IDs do not contribute to the histogram.
__global__ void moe_align_64_pairs_kernel(const int* ids, int* pairs, int* experts, int* valid) {
    __shared__ int counts[256], warp_tiles[8], start[256];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const unsigned e = t < 64 ? ids[t] : 256;
    counts[t] = 0;
    __syncthreads();
    // The histogram atomic already assigns a unique position within this expert.
    const int rank = e < 256 ? atomicAdd(counts + e, 1) : 0;
    __syncthreads();

    // At most four 16-slot tiles per expert. Count the preceding tiles
    // within each warp, then add totals from earlier warps.
    const int n = counts[t];
    const unsigned before = (1u << lane) - 1;
    int local = 0, sum = 0;
#pragma unroll
    for (int i = 0; i < 64; i += 16) {
        unsigned mask = __ballot_sync(0xffffffffu, n > i);
        local += __popc(mask & before);
        sum += __popc(mask);
    }
    if (!lane) warp_tiles[warp] = sum;
    __syncthreads();
    int tile = local, total = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        int v = warp_tiles[w];
        if (w < warp) tile += v;
        total += v;
    }
    if (!t) *valid = total;
    start[t] = tile;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (t + i * 256 < total * 16) pairs[t + i * 256] = -1;
        if (n > 16 * i) experts[tile + i] = t;
    }
    __syncthreads();
    if (e < 256) pairs[16 * start[e] + rank] = t;
}

__global__ void moe_align_block_size_256_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ expert_ids_per_tile,
    int32_t* __restrict__ num_valid_tiles_out,
    int64_t num_pairs,
    int64_t max_padded_slots) {
    constexpr int kNumWarps = kNumExperts / 32;
    __shared__ int s_counts[kNumExperts];
    __shared__ int s_warp_tiles[kNumWarps];
    __shared__ int s_tile_offsets[kNumExperts + 1];
    __shared__ int s_write_cursor[kNumExperts];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_counts[tid] = 0;
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += kNumExperts) {
        const int e = topk_ids[i];
        if (static_cast<unsigned>(e) < kNumExperts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    // Block-wide exclusive scan of per-expert tile counts (one expert per thread).
    const int tiles = (s_counts[tid] + kBlockM - 1) / kBlockM;
    int incl = tiles;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) s_warp_tiles[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kNumWarps ? s_warp_tiles[lane] : 0;
#pragma unroll
        for (int off = 1; off < kNumWarps; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += up;
        }
        if (lane < kNumWarps) s_warp_tiles[lane] = w;
    }
    __syncthreads();
    const int excl = incl - tiles + (warp > 0 ? s_warp_tiles[warp - 1] : 0);
    s_tile_offsets[tid] = excl;
    if (tid == kNumExperts - 1) {
        s_tile_offsets[kNumExperts] = excl + tiles;
        *num_valid_tiles_out = excl + tiles;
    }
    __syncthreads();

    const int total_tiles = s_tile_offsets[kNumExperts];
    const int64_t total_slots = static_cast<int64_t>(total_tiles) * kBlockM;
    const int64_t clear_limit = total_slots < max_padded_slots ? total_slots : max_padded_slots;
    for (int64_t idx = tid; idx < clear_limit; idx += kNumExperts) {
        sorted_pair_ids[idx] = -1;
    }

    const int tile_start = s_tile_offsets[tid];
    const int tile_end = s_tile_offsets[tid + 1];
    for (int t = tile_start; t < tile_end; ++t) {
        expert_ids_per_tile[t] = tid;
    }
    s_write_cursor[tid] = tile_start * kBlockM;
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += kNumExperts) {
        const int e = topk_ids[i];
        if (static_cast<unsigned>(e) < kNumExperts) {
            const int dst = atomicAdd(&s_write_cursor[e], 1);
            if (dst < max_padded_slots) {
                sorted_pair_ids[dst] = static_cast<int32_t>(i);
            }
        }
    }
}

__device__ __forceinline__ uint64_t sys_ld_acq_u64(const uint64_t* addr) {
    uint64_t val;
    asm volatile("ld.global.acquire.sys.b64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return val;
}

// Returns false if the host raised `abort_flag` before `*flag_addr >= target`. The abort word
// is polled only every 4096 iterations so the fast path adds no extra PCIe loads.
__device__ __forceinline__ bool spin_wait_ge_or_abort_u64(
    const uint64_t* flag_addr,
    uint64_t target,
    const uint64_t* abort_flag) {
    uint32_t iters = 0;
    while (sys_ld_acq_u64(flag_addr) < target) {
        __nanosleep(32);
        if ((++iters & 0xFFFU) == 0U && sys_ld_acq_u64(abort_flag) != 0ULL) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ void sys_st_rel_u64(uint64_t* addr, uint64_t val) {
    asm volatile("st.global.release.sys.b64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}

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

struct alignas(16) Pack128Bf16Top2 {
    union {
        uint4 raw;
        __nv_bfloat16 elems[8];
    };
};

__device__ __forceinline__ Top2Acc warp_reduce_top2(Top2Acc acc) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Top2Acc oth;
        oth.v1 = __shfl_xor_sync(0xFFFFFFFFU, acc.v1, offset);
        oth.i1 = __shfl_xor_sync(0xFFFFFFFFU, acc.i1, offset);
        oth.v2 = __shfl_xor_sync(0xFFFFFFFFU, acc.v2, offset);
        oth.i2 = __shfl_xor_sync(0xFFFFFFFFU, acc.i2, offset);
        merge_top2(acc, oth);
    }
    return acc;
}

constexpr int kTop2MaxScratchRows = 256;
constexpr int kTop2MaxSplits = 64;
static Top2Acc* g_top2_scratch_per_dev[16] = {};

static Top2Acc* get_top2_scratch_buf(cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return nullptr;
    }
    Top2Acc* ptr = g_top2_scratch_per_dev[dev];
    if (ptr != nullptr) {
        return ptr;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    const size_t bytes =
        static_cast<size_t>(kTop2MaxScratchRows) * kTop2MaxSplits * sizeof(Top2Acc);
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
        return nullptr;
    }
    g_top2_scratch_per_dev[dev] = ptr;
    return ptr;
}

// Two-stage Split-V 128-bit vectorized BF16 Top-2 reduction with strict `(val DESC, idx ASC)`
// tie-breaking, saturating SMs at small batch sizes (decode / MTP draft / verify).
__global__ void local_top2_bf16_split_vec_kernel(
    const __nv_bfloat16* __restrict__ logits,
    Top2Acc* __restrict__ partial_out,
    int64_t stride_row,
    int vocab_per_rank,
    int splits) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int n_u4 = vocab_per_rank >> 3;
    const int chunk = (n_u4 + splits - 1) / splits;
    const int u_start = split_id * chunk;
    const int u_end = (u_start + chunk < n_u4) ? (u_start + chunk) : n_u4;
    const uint4* row_u4 = reinterpret_cast<const uint4*>(logits + row * stride_row);

    Top2Acc acc{-1.0e38f, -1, -1.0e38f, -1};
    for (int u = u_start + tid; u < u_end; u += 256) {
        Pack128Bf16Top2 p;
        p.raw = __ldg(&row_u4[u]);
        const int base = u << 3;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            merge_candidate(acc, __bfloat162float(p.elems[e]), base + e);
        }
    }

    acc = warp_reduce_top2(acc);
    __shared__ Top2Acc s_warp[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();

    if (wid == 0) {
        Top2Acc f = (lane < 8) ? s_warp[lane] : Top2Acc{-1.0e38f, -1, -1.0e38f, -1};
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            Top2Acc oth;
            oth.v1 = __shfl_xor_sync(0xFFFFFFFFU, f.v1, offset);
            oth.i1 = __shfl_xor_sync(0xFFFFFFFFU, f.i1, offset);
            oth.v2 = __shfl_xor_sync(0xFFFFFFFFU, f.v2, offset);
            oth.i2 = __shfl_xor_sync(0xFFFFFFFFU, f.i2, offset);
            merge_top2(f, oth);
        }
        if (lane == 0) {
            partial_out[row * splits + split_id] = f;
        }
    }
}

__global__ void local_top2_bf16_reduce_splits_kernel(
    const Top2Acc* __restrict__ partial_in,
    float* __restrict__ out_top2_vals,
    int32_t* __restrict__ out_top2_ids,
    int splits) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    Top2Acc acc = (tid < splits)
        ? partial_in[row * splits + tid]
        : Top2Acc{-1.0e38f, -1, -1.0e38f, -1};
    acc = warp_reduce_top2(acc);
    __shared__ Top2Acc s_warp[2];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_warp[wid] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        Top2Acc f = s_warp[0];
        merge_top2(f, s_warp[1]);
        out_top2_vals[row * 2 + 0] = f.v1;
        out_top2_vals[row * 2 + 1] = f.v2;
        out_top2_ids[row * 2 + 0] = f.i1;
        out_top2_ids[row * 2 + 1] = f.i2;
    }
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

// Synchronizes per-rank local Top-2 `(logit, global_token_id)` across 8 PCIe ranks via
// mapped host SHM (128 bytes per row across 8 ranks) using a 4-slot lock-free ring.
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
    int vocab_per_rank) {
    constexpr int kSlots = 4;
    constexpr int kMaxRanks = 8;
    // Layout in SHM:
    // [0 .. 64):    ready_flags[8] (uint64_t)
    // [64 .. 128):  done_flags[8]  (uint64_t)
    // [128 .. 136): abort_flag     (uint64_t, set by the host on cluster abort)
    // [256 .. ):    4 slots * 8 ranks * (max_rows_per_step * 2) * sizeof(ValIdxPair)
    uint64_t* ready_flags = reinterpret_cast<uint64_t*>(host_base);
    uint64_t* done_flags = reinterpret_cast<uint64_t*>(host_base + 64);
    const uint64_t* abort_flag = reinterpret_cast<const uint64_t*>(host_base + 128);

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
    const int slot = static_cast<int>((step - 1ULL) & (kSlots - 1));

    if (step > kSlots) {
        const uint64_t min_done = step - kSlots;
        if (threadIdx.x < world_size) {
            if (!spin_wait_ge_or_abort_u64(done_flags + threadIdx.x, min_done, abort_flag)) {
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
        sys_st_rel_u64(ready_flags + rank, step);
    }
    if (threadIdx.x < world_size) {
        if (!spin_wait_ge_or_abort_u64(ready_flags + threadIdx.x, step, abort_flag)) {
            s_aborted = 1;
        }
    }
    __syncthreads();
    if (s_aborted) {
        return;
    }

    // Every rank merges so each GPU holds the sampled tokens for device-resident decode inputs.
    {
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
        sys_st_rel_u64(done_flags + rank, step);
    }
}

// ---------------------------------------------------------------------------
// SM120 Coalesced `[V, K]` GatedDeltaNet Decode & Varlen Prefill Kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFU, val, mask);
    }
    return val;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gate_act_f32(float x, int gate_mode) {
    return (gate_mode != 0) ? (1.0f / (1.0f + expf(-x))) : silu_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float conv1d_silu_bf16_round(
    const __nv_bfloat16* __restrict__ qkvzba_row,
    __nv_bfloat16* __restrict__ conv_slot_base,
    const __nv_bfloat16* __restrict__ conv_w,
    int c,
    int pos) {
    const float x = __bfloat162float(qkvzba_row[c]);
    __nv_bfloat16* st = conv_slot_base + c * 3;
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    if (pos != 0) {
        s0 = __bfloat162float(st[0]);
        s1 = __bfloat162float(st[1]);
        s2 = __bfloat162float(st[2]);
    }
    st[0] = __float2bfloat16_rn(s1);
    st[1] = __float2bfloat16_rn(s2);
    st[2] = __float2bfloat16_rn(x);

    const __nv_bfloat16* cw = conv_w + c * 4;
    const float acc = __bfloat162float(cw[0]) * s0 + __bfloat162float(cw[1]) * s1 +
                      __bfloat162float(cw[2]) * s2 + __bfloat162float(cw[3]) * x;
    return __bfloat162float(__float2bfloat16_rn(silu_f32(acc)));
}

template <typename StateT>
__device__ __forceinline__ float4 load_state4_vk(const StateT* head_base, int v_row, int lane);

template <>
__device__ __forceinline__ float4 load_state4_vk<float>(
    const float* head_base, int v_row, int lane) {
    return reinterpret_cast<const float4*>(head_base)[v_row * 32 + lane];
}

template <>
__device__ __forceinline__ float4 load_state4_vk<__nv_bfloat16>(
    const __nv_bfloat16* head_base, int v_row, int lane) {
    const uint2 packed = reinterpret_cast<const uint2*>(head_base)[v_row * 32 + lane];
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <typename StateT>
__device__ __forceinline__ void store_state4_vk(StateT* head_base, int v_row, int lane, float4 v);

template <>
__device__ __forceinline__ void store_state4_vk<float>(
    float* head_base, int v_row, int lane, float4 v) {
    reinterpret_cast<float4*>(head_base)[v_row * 32 + lane] = v;
}

template <>
__device__ __forceinline__ void store_state4_vk<__nv_bfloat16>(
    __nv_bfloat16* head_base, int v_row, int lane, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&lo);
    packed.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(head_base)[v_row * 32 + lane] = packed;
}

// Single-launch SM120 Cluster-2 (`__cluster_dims__(2, 1, 1)`, 512 threads) `[V, K]` GDN Decode:
// CTA 0 computes Q_kh + V_{2*kh}, CTA 1 computes K_kh + V_{2*kh+1}, all 8 state rows per
// warp are preloaded before DSMEM Q/K exchange, and GatedRMSNormSiLU runs CTA-locally.
template <typename StateT>
__global__ __cluster_dims__(2, 1, 1) __launch_bounds__(512, 1) void gdn_decode_fused_cluster2_512_vk_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const float* __restrict__ norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ gated_out,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_group,
    int64_t stride_conv_slot,
    int64_t stride_ssm_group,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_out_row,
    int num_active_rows,
    float eps,
    int gate_mode) {
    cg::cluster_group cluster = cg::this_cluster();
    const int64_t gi = static_cast<int64_t>(blockIdx.z);
    qkvzba += gi * 1544;
    conv_state += gi * stride_conv_group;
    conv_w += gi * 4096;
    a_log += gi * 4;
    dt_bias += gi * 4;
    ssm_state_vk += gi * stride_ssm_group;
    gated_out += gi * 512;
    const int cta_rank = cluster.block_rank();
    const int kh = blockIdx.x >> 1;
    const int vh = 2 * kh + cta_rank;
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_my_qk_norm[128];
    __shared__ __align__(16) float s_peer_qk_norm[128];
    __shared__ float s_v[128];
    __shared__ float s_out[128];
    __shared__ float s_warp[16];
    __shared__ float s_meta[4];

    const bool active = (row < num_active_rows);
    float4 st_regs[8];
    StateT* state_base = nullptr;
    const __nv_bfloat16* row_ptr = nullptr;

    if (active) {
        const int64_t slot = static_cast<int64_t>(req_slot_ids[row]);
        const int pos = positions[row];
        row_ptr = qkvzba + row * stride_qkvzba_row;
        __nv_bfloat16* conv_slot = conv_state + slot * stride_conv_slot;
        state_base = ssm_state_vk + slot * stride_ssm_slot + vh * stride_ssm_head;

        if (pos == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                st_regs[r] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        } else {
            const int v_base = warp_id * 8;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                st_regs[r] = load_state4_vk(state_base, v_base + r, lane);
            }
        }

        float qk_val = 0.0f;
        if (tid < 128) {
            const int c_qk = (cta_rank == 0) ? (kh * 128 + tid) : (256 + kh * 128 + tid);
            qk_val = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_qk, pos);
        } else if (tid < 256) {
            const int d_v = tid - 128;
            const int c_v = 512 + vh * 128 + d_v;
            s_v[d_v] = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_v, pos);
        } else if (tid == 256) {
            const float b_raw = __bfloat162float(row_ptr[1536 + vh]);
            const float a_raw = __bfloat162float(row_ptr[1540 + vh]);
            const float al = a_log[vh];
            const float db = __bfloat162float(dt_bias[vh]);
            s_meta[1] = 1.0f / (1.0f + expf(-b_raw));
            s_meta[2] = expf(-expf(al) * softplus_f32(a_raw + db));
        }

        if (warp_id < 4) {
            const float w_sq = warp_reduce_sum(qk_val * qk_val);
            if (lane == 0) {
                s_warp[warp_id] = w_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float sq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            const float extra = (cta_rank == 0) ? 0.08838834764831845f : 1.0f;
            s_meta[0] = rsqrtf(sq + 1.0e-6f) * extra;
        }
        __syncthreads();
        if (tid < 128) {
            s_my_qk_norm[tid] = qk_val * s_meta[0];
        }
    }

    cluster.sync();

    if (active) {
        if (tid < 128) {
            s_peer_qk_norm[tid] = cluster.map_shared_rank(s_my_qk_norm, 1 - cta_rank)[tid];
        }
        __syncthreads();

        const float4 q4 = (cta_rank == 0)
            ? reinterpret_cast<const float4*>(s_my_qk_norm)[lane]
            : reinterpret_cast<const float4*>(s_peer_qk_norm)[lane];
        const float4 k4 = (cta_rank == 1)
            ? reinterpret_cast<const float4*>(s_my_qk_norm)[lane]
            : reinterpret_cast<const float4*>(s_peer_qk_norm)[lane];
        const float beta = s_meta[1];
        const float decay = s_meta[2];
        const int v_base = warp_id * 8;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int vr = v_base + r;
            float4 st4 = st_regs[r];
            st4.x *= decay;
            st4.y *= decay;
            st4.z *= decay;
            st4.w *= decay;
            const float kv_p = st4.x * k4.x + st4.y * k4.y + st4.z * k4.z + st4.w * k4.w;
            const float kv_mem = warp_reduce_sum(kv_p);
            const float delta = (s_v[vr] - kv_mem) * beta;
            st4.x += k4.x * delta;
            st4.y += k4.y * delta;
            st4.z += k4.z * delta;
            st4.w += k4.w * delta;
            store_state4_vk(state_base, vr, lane, st4);
            const float out_p = st4.x * q4.x + st4.y * q4.y + st4.z * q4.z + st4.w * q4.w;
            const float out_v = warp_reduce_sum(out_p);
            if (lane == 0) {
                s_out[vr] = __bfloat162float(__float2bfloat16_rn(out_v));
            }
        }
        __syncthreads();

        if (tid < 128) {
            const float x_out = s_out[tid];
            const float w_sq = warp_reduce_sum(x_out * x_out);
            if (lane == 0) {
                s_warp[warp_id] = w_sq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const float h_sq = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            s_meta[3] = rsqrtf(h_sq * (1.0f / 128.0f) + eps);
        }
        __syncthreads();
        if (tid < 128) {
            const float inv_rms = s_meta[3];
            const float normed =
                __bfloat162float(__float2bfloat16_rn(s_out[tid] * inv_rms)) * norm_w[tid];
            const float z = __bfloat162float(row_ptr[1024 + vh * 128 + tid]);
            gated_out[row * stride_out_row + vh * 128 + tid] =
                __float2bfloat16_rn(normed * gate_act_f32(z, gate_mode));
        }
    } else {
        if (tid < 128) {
            gated_out[row * stride_out_row + vh * 128 + tid] = __float2bfloat16_rn(0.0f);
        }
    }

    cluster.sync();
}

__global__ void gdn_decode_prologue_conv_qknorm_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    float* __restrict__ qk_norm_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int num_active_rows) {
    const int64_t row = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (row >= num_active_rows) {
        return;
    }

    __shared__ float s_sq[8];
    __shared__ float s_scales[2];

    const int64_t slot = req_slot_ids[row];
    const int pos = positions[row];
    const __nv_bfloat16* row_ptr = qkvzba + row * stride_qkvzba_row;
    __nv_bfloat16* conv_slot = conv_state + slot * stride_conv_slot;

    const int c_qk = (tid < 128) ? (kh * 128 + tid) : (256 + kh * 128 + (tid - 128));
    const float qk_val = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_qk, pos);
    const int c_v = 512 + kh * 256 + tid;
    const float v_val = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_v, pos);
    v_out[row * 512 + kh * 256 + tid] = __float2bfloat16_rn(v_val);

    const float w_sq = warp_reduce_sum(qk_val * qk_val);
    if (lane == 0) {
        s_sq[warp_id] = w_sq;
    }
    __syncthreads();
    if (tid == 0) {
        s_scales[0] =
            rsqrtf(s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + 1.0e-6f) * 0.08838834764831845f;
        s_scales[1] = rsqrtf(s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7] + 1.0e-6f);
    }
    __syncthreads();
    if (tid < 128) {
        qk_norm_out[row * 512 + kh * 128 + tid] = qk_val * s_scales[0];
    } else {
        qk_norm_out[row * 512 + 256 + kh * 128 + (tid - 128)] = qk_val * s_scales[1];
    }
}

template <typename StateT>
__global__ __launch_bounds__(512, 1) void gdn_decode_vhead512_epilogue_vk_kernel(
    const float* __restrict__ qk_norm,
    const __nv_bfloat16* __restrict__ v_conv,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const float* __restrict__ norm_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ gated_out,
    int64_t stride_qkvzba_row,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int num_active_rows,
    float eps,
    int gate_mode) {
    const int64_t row = blockIdx.x;
    const int vh = blockIdx.y;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (row >= num_active_rows) {
        if (tid < 128) {
            gated_out[row * 512 + vh * 128 + tid] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    __shared__ float s_out[128];
    __shared__ float s_warp[4];
    __shared__ float s_inv_rms;

    const int64_t slot = req_slot_ids[row];
    const int pos = positions[row];
    StateT* state_base = ssm_state_vk + slot * stride_ssm_slot + vh * stride_ssm_head;
    const int v_base = warp_id * 8;

    float4 st_regs[8];
    if (pos == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            st_regs[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            st_regs[r] = load_state4_vk(state_base, v_base + r, lane);
        }
    }

    const float4 q4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + kh * 128)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + 256 + kh * 128)[lane];
    const __nv_bfloat16* row_ptr = qkvzba + row * stride_qkvzba_row;
    const float beta = 1.0f / (1.0f + expf(-__bfloat162float(row_ptr[1536 + vh])));
    const float decay = expf(
        -expf(a_log[vh]) *
        softplus_f32(__bfloat162float(row_ptr[1540 + vh]) + __bfloat162float(dt_bias[vh])));
    const __nv_bfloat16* v_ptr = v_conv + row * 512 + vh * 128;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int vr = v_base + r;
        float4 st4 = st_regs[r];
        st4.x *= decay;
        st4.y *= decay;
        st4.z *= decay;
        st4.w *= decay;
        const float kv_mem =
            warp_reduce_sum(st4.x * k4.x + st4.y * k4.y + st4.z * k4.z + st4.w * k4.w);
        const float delta = (__bfloat162float(v_ptr[vr]) - kv_mem) * beta;
        st4.x += k4.x * delta;
        st4.y += k4.y * delta;
        st4.z += k4.z * delta;
        st4.w += k4.w * delta;
        store_state4_vk(state_base, vr, lane, st4);
        const float out_v =
            warp_reduce_sum(st4.x * q4.x + st4.y * q4.y + st4.z * q4.z + st4.w * q4.w);
        if (lane == 0) {
            s_out[vr] = __bfloat162float(__float2bfloat16_rn(out_v));
        }
    }
    __syncthreads();

    if (tid < 128) {
        const float x_out = s_out[tid];
        const float w_sq = warp_reduce_sum(x_out * x_out);
        if (lane == 0) {
            s_warp[warp_id] = w_sq;
        }
    }
    __syncthreads();
    if (tid == 0) {
        s_inv_rms =
            rsqrtf((s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    if (tid < 128) {
        const float normed =
            __bfloat162float(__float2bfloat16_rn(s_out[tid] * s_inv_rms)) * norm_w[tid];
        const float z = __bfloat162float(row_ptr[1024 + vh * 128 + tid]);
        gated_out[row * 512 + vh * 128 + tid] =
            __float2bfloat16_rn(normed * gate_act_f32(z, gate_mode));
    }
}

template <typename StateT>
__global__ void gdn_decode_32tile_vk_kernel(
    const float* __restrict__ qk_norm,
    const __nv_bfloat16* __restrict__ v_conv,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ raw_out,
    int64_t stride_qkvzba_row,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int num_active_rows) {
    const int64_t row = blockIdx.x;
    if (row >= num_active_rows) {
        return;
    }
    const int hv_tile = blockIdx.y;
    const int vh = hv_tile >> 3;
    const int v_blk = hv_tile & 7;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t slot = req_slot_ids[row];
    const int pos = positions[row];
    const int v_base = v_blk * 16 + warp_id * 4;
    StateT* state_base = ssm_state_vk + slot * stride_ssm_slot + vh * stride_ssm_head;

    float4 st_regs[4];
    if (pos == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st_regs[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st_regs[r] = load_state4_vk(state_base, v_base + r, lane);
        }
    }

    const float4 q4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + kh * 128)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + 256 + kh * 128)[lane];
    const __nv_bfloat16* row_ptr = qkvzba + row * stride_qkvzba_row;
    const float beta = 1.0f / (1.0f + expf(-__bfloat162float(row_ptr[1536 + vh])));
    const float decay = expf(
        -expf(a_log[vh]) *
        softplus_f32(__bfloat162float(row_ptr[1540 + vh]) + __bfloat162float(dt_bias[vh])));
    const __nv_bfloat16* v_ptr = v_conv + row * 512 + vh * 128;
    __nv_bfloat16* out_ptr = raw_out + row * 512 + vh * 128;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int vr = v_base + r;
        float4 st4 = st_regs[r];
        st4.x *= decay;
        st4.y *= decay;
        st4.z *= decay;
        st4.w *= decay;
        const float kv_mem =
            warp_reduce_sum(st4.x * k4.x + st4.y * k4.y + st4.z * k4.z + st4.w * k4.w);
        const float delta = (__bfloat162float(v_ptr[vr]) - kv_mem) * beta;
        st4.x += k4.x * delta;
        st4.y += k4.y * delta;
        st4.z += k4.z * delta;
        st4.w += k4.w * delta;
        store_state4_vk(state_base, vr, lane, st4);
        const float out_v =
            warp_reduce_sum(st4.x * q4.x + st4.y * q4.y + st4.z * q4.z + st4.w * q4.w);
        if (lane == 0) {
            out_ptr[vr] = __float2bfloat16_rn(out_v);
        }
    }
}

__global__ void gdn_rmsnorm_gated_silu_decode_cuda_kernel(
    const __nv_bfloat16* __restrict__ raw_out,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ gated_out,
    int64_t stride_qkvzba_row,
    int num_active_rows,
    float eps,
    int gate_mode) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int v_head = tid >> 5;
    const int lane = tid & 31;
    const int base_off = v_head * 128 + lane * 4;
    if (row >= num_active_rows) {
        *reinterpret_cast<uint2*>(gated_out + row * 512 + base_off) = make_uint2(0, 0);
        return;
    }
    const uint2 rx = *reinterpret_cast<const uint2*>(raw_out + row * 512 + base_off);
    const uint2 rz =
        *reinterpret_cast<const uint2*>(qkvzba + row * stride_qkvzba_row + 1024 + base_off);
    const float4 wf = *reinterpret_cast<const float4*>(norm_w + lane * 4);
    const float2 xf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
    const float2 xf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
    const float2 zf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.x));
    const float2 zf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.y));
    const float sq = xf01.x * xf01.x + xf01.y * xf01.y + xf23.x * xf23.x + xf23.y * xf23.y;
    const float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
    const float2 nf01 =
        __bfloat1622float2(__floats2bfloat162_rn(xf01.x * inv_rms, xf01.y * inv_rms));
    const float2 nf23 =
        __bfloat1622float2(__floats2bfloat162_rn(xf23.x * inv_rms, xf23.y * inv_rms));
    const __nv_bfloat162 out01 = __floats2bfloat162_rn(
        (nf01.x * wf.x) * gate_act_f32(zf01.x, gate_mode),
        (nf01.y * wf.y) * gate_act_f32(zf01.y, gate_mode));
    const __nv_bfloat162 out23 = __floats2bfloat162_rn(
        (nf23.x * wf.z) * gate_act_f32(zf23.x, gate_mode),
        (nf23.y * wf.w) * gate_act_f32(zf23.y, gate_mode));
    uint2 packed_out;
    packed_out.x = *reinterpret_cast<const uint32_t*>(&out01);
    packed_out.y = *reinterpret_cast<const uint32_t*>(&out23);
    *reinterpret_cast<uint2*>(gated_out + row * 512 + base_off) = packed_out;
}

__global__ void gdn_conv1d_prefill_varlen_cuda_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ v_conv_out,
    __nv_bfloat16* __restrict__ cached_conv_state,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_in_row,
    int64_t stride_state_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int c = blockIdx.y * 64 + threadIdx.x;
    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    if (q_start >= q_end) {
        return;
    }

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    __nv_bfloat16* st = conv_state + slot * stride_state_slot + c * 3;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    const int restore_slot =
        (restore_slot_ids != nullptr && cached_conv_state != nullptr)
            ? restore_slot_ids[seq_idx]
            : -1;
    if (restore_slot >= 0 && restore_slot < num_cached_slots) {
        const __nv_bfloat16* cst =
            cached_conv_state + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c * 3;
        s0 = __bfloat162float(cst[0]);
        s1 = __bfloat162float(cst[1]);
        s2 = __bfloat162float(cst[2]);
    } else if (start_pos != 0) {
        s0 = __bfloat162float(st[0]);
        s1 = __bfloat162float(st[1]);
        s2 = __bfloat162float(st[2]);
    }
    const __nv_bfloat16* cw = conv_w + c * 4;
    const float w0 = __bfloat162float(cw[0]);
    const float w1 = __bfloat162float(cw[1]);
    const float w2 = __bfloat162float(cw[2]);
    const float w3 = __bfloat162float(cw[3]);

    for (int64_t row = q_start; row < q_end; ++row) {
        const float x = __bfloat162float(qkvzba[row * stride_in_row + c]);
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float y = silu_f32(acc);
        v_conv_out[row * 1024 + c] = __float2bfloat16_rn(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (save_slot_ids != nullptr && cached_conv_state != nullptr) {
            const int32_t save_slot = save_slot_ids[row];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                __nv_bfloat16* cst =
                    cached_conv_state + static_cast<int64_t>(save_slot) * stride_cached_conv_slot + c * 3;
                cst[0] = __float2bfloat16_rn(s0);
                cst[1] = __float2bfloat16_rn(s1);
                cst[2] = __float2bfloat16_rn(s2);
            }
        }
    }
    st[0] = __float2bfloat16_rn(s0);
    st[1] = __float2bfloat16_rn(s1);
    st[2] = __float2bfloat16_rn(s2);
}

__global__ void gdn_qk_l2norm_rows_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    float* __restrict__ qk_norm,
    int total_rows) {
    const int64_t row = blockIdx.x;
    if (row >= total_rows) {
        return;
    }
    const int vec_id = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float s_w[4];
    __shared__ float s_scale;

    const float v = __bfloat162float(qkv_conv[row * 1024 + vec_id * 128 + tid]);
    const float w_sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) {
        s_w[tid >> 5] = w_sq;
    }
    __syncthreads();
    if (tid == 0) {
        const float sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        const float extra = (vec_id < 2) ? 0.08838834764831845f : 1.0f;
        s_scale = rsqrtf(sq + 1.0e-6f) * extra;
    }
    __syncthreads();
    qk_norm[row * 512 + vec_id * 128 + tid] = v * s_scale;
}

template <typename StateT>
__global__ void gdn_prefill_recurrent_vk_kernel(
    const float* __restrict__ qk_norm,
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ raw_out,
    StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_qkvzba_row,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int hv_tile = blockIdx.y;
    const int v_head = hv_tile >> 3;
    const int v_blk = hv_tile & 7;
    const int k_head = v_head >> 1;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    if (q_start >= q_end) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    const int v_base = v_blk * 16 + warp_id * 4;
    StateT* state_base = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;

    const int restore_slot =
        (restore_slot_ids != nullptr && cached_ssm_state_vk != nullptr)
            ? restore_slot_ids[seq_idx]
            : -1;
    float4 st[4];
    if (restore_slot >= 0 && restore_slot < num_cached_slots) {
        const StateT* cached_base =
            cached_ssm_state_vk
            + static_cast<int64_t>(restore_slot) * stride_cached_ssm_slot
            + v_head * stride_cached_ssm_head;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = load_state4_vk(cached_base, v_base + r, lane);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = (start_pos == 0)
                ? make_float4(0.f, 0.f, 0.f, 0.f)
                : load_state4_vk(state_base, v_base + r, lane);
        }
    }

    const float neg_a = -expf(a_log[v_head]);
    const float db = __bfloat162float(dt_bias[v_head]);

    for (int64_t row = q_start; row < q_end; ++row) {
        const float4 q4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + k_head * 128)[lane];
        const float4 k4 =
            reinterpret_cast<const float4*>(qk_norm + row * 512 + 256 + k_head * 128)[lane];
        const __nv_bfloat16* zb_row = qkvzba + row * stride_qkvzba_row;
        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(zb_row[1536 + v_head])));
        const float decay = expf(neg_a * softplus_f32(__bfloat162float(zb_row[1540 + v_head]) + db));
        const __nv_bfloat16* v_row = qkv_conv + row * 1024 + 512 + v_head * 128;
        __nv_bfloat16* out_row = raw_out + row * 512 + v_head * 128;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vr = v_base + r;
            st[r].x *= decay;
            st[r].y *= decay;
            st[r].z *= decay;
            st[r].w *= decay;
            const float kv_p = st[r].x * k4.x + st[r].y * k4.y + st[r].z * k4.z + st[r].w * k4.w;
            const float kv_mem = warp_reduce_sum(kv_p);
            const float v_val = __bfloat162float(v_row[vr]);
            const float delta = (v_val - kv_mem) * beta;
            st[r].x += k4.x * delta;
            st[r].y += k4.y * delta;
            st[r].z += k4.z * delta;
            st[r].w += k4.w * delta;
            const float out_p = st[r].x * q4.x + st[r].y * q4.y + st[r].z * q4.z + st[r].w * q4.w;
            const float out_v = warp_reduce_sum(out_p);
            if (lane == 0) {
                out_row[vr] = __float2bfloat16_rn(out_v);
            }
        }

        if (save_slot_ids != nullptr && cached_ssm_state_vk != nullptr) {
            const int32_t save_slot = save_slot_ids[row];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                StateT* cached_base =
                    cached_ssm_state_vk
                    + static_cast<int64_t>(save_slot) * stride_cached_ssm_slot
                    + v_head * stride_cached_ssm_head;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    store_state4_vk(cached_base, v_base + r, lane, st[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        store_state4_vk(state_base, v_base + r, lane, st[r]);
    }
}

__global__ void gdn_rmsnorm_gated_silu_cuda_kernel(
    const __nv_bfloat16* __restrict__ raw_out,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ gated_out,
    int64_t stride_qkvzba_row,
    int total_rows,
    float eps,
    int gate_mode) {
    const int64_t row = blockIdx.x;
    if (row >= total_rows) {
        return;
    }
    const int tid = threadIdx.x;
    const int v_head = tid >> 5;
    const int lane = tid & 31;

    const int base_off = v_head * 128 + lane * 4;
    const uint2 rx = *reinterpret_cast<const uint2*>(raw_out + row * 512 + base_off);
    const uint2 rz =
        *reinterpret_cast<const uint2*>(qkvzba + row * stride_qkvzba_row + 1024 + base_off);
    const float4 wf = *reinterpret_cast<const float4*>(norm_w + lane * 4);

    const float2 xf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
    const float2 xf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
    const float2 zf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.x));
    const float2 zf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.y));

    const float sq = xf01.x * xf01.x + xf01.y * xf01.y + xf23.x * xf23.x + xf23.y * xf23.y;
    const float head_sq = warp_reduce_sum(sq);
    const float inv_rms = rsqrtf(head_sq * (1.0f / 128.0f) + eps);

    const float2 nf01 =
        __bfloat1622float2(__floats2bfloat162_rn(xf01.x * inv_rms, xf01.y * inv_rms));
    const float2 nf23 =
        __bfloat1622float2(__floats2bfloat162_rn(xf23.x * inv_rms, xf23.y * inv_rms));

    const __nv_bfloat162 out01 = __floats2bfloat162_rn(
        (nf01.x * wf.x) * gate_act_f32(zf01.x, gate_mode),
        (nf01.y * wf.y) * gate_act_f32(zf01.y, gate_mode));
    const __nv_bfloat162 out23 = __floats2bfloat162_rn(
        (nf23.x * wf.z) * gate_act_f32(zf23.x, gate_mode),
        (nf23.y * wf.w) * gate_act_f32(zf23.y, gate_mode));

    uint2 packed_out;
    packed_out.x = *reinterpret_cast<const uint32_t*>(&out01);
    packed_out.y = *reinterpret_cast<const uint32_t*>(&out23);
    *reinterpret_cast<uint2*>(gated_out + row * 512 + base_off) = packed_out;
}

// When `*mode` is non-zero, each decode row takes the token sampled for its request slot in the
// previous decode step instead of the host-provided one. Padding rows (`slot >= active_slots`)
// receive token 0 rather than reading or racing on `dummy_slot`.
__global__ void decode_select_tokens_kernel(
    int32_t* __restrict__ tokens,
    const int32_t* __restrict__ last_tokens,
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ mode,
    int64_t num_rows,
    int64_t active_slots) {
    if (*mode == 0) {
        return;
    }
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < num_rows) {
        const int32_t slot = req_slot_ids[i];
        tokens[i] = (slot >= 0 && slot < active_slots) ? last_tokens[slot] : 0;
    }
}

__global__ void decode_publish_tokens_kernel(
    int32_t* __restrict__ last_tokens,
    const int32_t* __restrict__ req_slot_ids,
    const int32_t* __restrict__ top2_tokens,
    int64_t num_rows,
    int64_t active_slots) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < num_rows) {
        const int32_t slot = req_slot_ids[i];
        const int32_t tok = top2_tokens[i * 2];
        if (slot >= 0 && slot < active_slots && tok >= 0) {
            last_tokens[slot] = tok;
        }
    }
}

__global__ void gdn_prefill_conv_prep_cuda_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    __nv_bfloat16* __restrict__ cached_conv_state,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_in_row,
    int64_t stride_state_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots,
    float q_scale,
    int output_g_exp,
    int inline_state_update) {
    constexpr int kBlockT = 64;
    const int seq_idx = blockIdx.x;
    const int t_chunk = blockIdx.y;
    const int head_idx = blockIdx.z;  // 0..1: Q, 2..3: K, 4..7: V
    const int tid = threadIdx.x;      // 0..127
    const int c = head_idx * 128 + tid;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    const int64_t t_start = q_start + static_cast<int64_t>(t_chunk) * kBlockT;
    if (t_start >= q_end) {
        return;
    }
    const int64_t t_end = (t_start + kBlockT < q_end) ? (t_start + kBlockT) : q_end;

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    __nv_bfloat16* st = conv_state + slot * stride_state_slot + c * 3;

    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    if (t_chunk > 0) {
        s0 = __bfloat162float(qkvzba[(t_start - 3) * stride_in_row + c]);
        s1 = __bfloat162float(qkvzba[(t_start - 2) * stride_in_row + c]);
        s2 = __bfloat162float(qkvzba[(t_start - 1) * stride_in_row + c]);
    } else {
        const int restore_slot =
            (restore_slot_ids != nullptr && cached_conv_state != nullptr)
                ? restore_slot_ids[seq_idx]
                : -1;
        if (restore_slot >= 0 && restore_slot < num_cached_slots) {
            const __nv_bfloat16* cst =
                cached_conv_state
                + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c * 3;
            s0 = __bfloat162float(cst[0]);
            s1 = __bfloat162float(cst[1]);
            s2 = __bfloat162float(cst[2]);
        } else if (start_pos != 0) {
            s0 = __bfloat162float(st[0]);
            s1 = __bfloat162float(st[1]);
            s2 = __bfloat162float(st[2]);
        }
    }

    const __nv_bfloat16* cw = conv_w + c * 4;
    const float w0 = __bfloat162float(cw[0]);
    const float w1 = __bfloat162float(cw[1]);
    const float w2 = __bfloat162float(cw[2]);
    const float w3 = __bfloat162float(cw[3]);

    __shared__ float s_w[4];
    __shared__ float s_scale;

    for (int64_t row = t_start; row < t_end; ++row) {
        const float x = __bfloat162float(qkvzba[row * stride_in_row + c]);
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float y = silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;

        if (save_slot_ids != nullptr && cached_conv_state != nullptr) {
            const int32_t save_slot = save_slot_ids[row];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                __nv_bfloat16* cst =
                    cached_conv_state
                    + static_cast<int64_t>(save_slot) * stride_cached_conv_slot + c * 3;
                cst[0] = __float2bfloat16_rn(s0);
                cst[1] = __float2bfloat16_rn(s1);
                cst[2] = __float2bfloat16_rn(s2);
            }
        }

        if (head_idx < 4) {
            const float w_sq = warp_reduce_sum(y * y);
            if ((tid & 31) == 0) {
                s_w[tid >> 5] = w_sq;
            }
            __syncthreads();
            if (tid == 0) {
                const float sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
                const float sc = (head_idx < 2) ? q_scale : 1.0f;
                s_scale = rsqrtf(sq + 1.0e-6f) * sc;
            }
            __syncthreads();
            const __nv_bfloat16 y_norm = __float2bfloat16_rn(y * s_scale);
            if (head_idx < 2) {
                q_out[(row * 2 + head_idx) * 128 + tid] = y_norm;
            } else {
                k_out[(row * 2 + (head_idx - 2)) * 128 + tid] = y_norm;
            }
        } else {
            const int vh = head_idx - 4;
            v_out[(row * 4 + vh) * 128 + tid] = __float2bfloat16_rn(y);
        }
    }

    if (head_idx >= 4 && tid < kBlockT) {
        const int vh = head_idx - 4;
        const int64_t r = t_start + tid;
        if (r < t_end) {
            const __nv_bfloat16* row_ptr = qkvzba + r * stride_in_row;
            const float b_val = __bfloat162float(row_ptr[1536 + vh]);
            const float a_val = __bfloat162float(row_ptr[1540 + vh]);
            const float neg_a = -expf(a_log[vh]);
            const float db = __bfloat162float(dt_bias[vh]);
            const float g_val = neg_a * softplus_f32(a_val + db);
            g_out[r * 4 + vh] = output_g_exp ? expf(g_val) : g_val;
            beta_out[r * 4 + vh] = 1.0f / (1.0f + expf(-b_val));
        }
    }

    if (inline_state_update && t_end == q_end) {
        st[0] = __float2bfloat16_rn(s0);
        st[1] = __float2bfloat16_rn(s1);
        st[2] = __float2bfloat16_rn(s2);
    }
}

__global__ void gdn_conv1d_state_update_varlen_cuda_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ cached_conv_state,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    int64_t stride_in_row,
    int64_t stride_state_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int c = blockIdx.y * 128 + threadIdx.x;
    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    const int64_t q_len = q_end - q_start;
    if (q_len <= 0) {
        return;
    }

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    __nv_bfloat16* st = conv_state + slot * stride_state_slot + c * 3;

    __nv_bfloat16 s0 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 s1 = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 s2 = __float2bfloat16_rn(0.0f);
    if (q_len >= 3) {
        s0 = qkvzba[(q_end - 3) * stride_in_row + c];
        s1 = qkvzba[(q_end - 2) * stride_in_row + c];
        s2 = qkvzba[(q_end - 1) * stride_in_row + c];
    } else {
        __nv_bfloat16 prev1 = __float2bfloat16_rn(0.0f);
        __nv_bfloat16 prev2 = __float2bfloat16_rn(0.0f);
        const int restore_slot =
            (restore_slot_ids != nullptr && cached_conv_state != nullptr)
                ? restore_slot_ids[seq_idx]
                : -1;
        if (restore_slot >= 0 && restore_slot < num_cached_slots) {
            const __nv_bfloat16* cst =
                cached_conv_state
                + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c * 3;
            prev1 = cst[1];
            prev2 = cst[2];
        } else if (start_pos != 0) {
            prev1 = st[1];
            prev2 = st[2];
        }
        if (q_len == 2) {
            s0 = prev2;
            s1 = qkvzba[(q_end - 2) * stride_in_row + c];
            s2 = qkvzba[(q_end - 1) * stride_in_row + c];
        } else {
            s0 = prev1;
            s1 = prev2;
            s2 = qkvzba[(q_end - 1) * stride_in_row + c];
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

template <typename StateT>
__global__ void gdn_ssm_state_gather_cuda_kernel(
    const StateT* __restrict__ ssm_state_vk,
    const StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    StateT* __restrict__ packed_init,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int hv_blk = blockIdx.y;
    const int v_head = hv_blk >> 4;
    const int v_blk = hv_blk & 15;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_row = v_blk * 8 + warp_id;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (q_start < q_end) {
        const int restore_slot =
            (restore_slot_ids != nullptr && cached_ssm_state_vk != nullptr)
                ? restore_slot_ids[seq_idx]
                : -1;
        if (restore_slot >= 0 && restore_slot < num_cached_slots) {
            const StateT* src =
                cached_ssm_state_vk
                + static_cast<int64_t>(restore_slot) * stride_cached_ssm_slot
                + v_head * stride_cached_ssm_head;
            val = load_state4_vk(src, v_row, lane);
        } else if (positions[q_start] != 0) {
            const int64_t slot = req_slot_ids[q_start];
            const StateT* src = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;
            val = load_state4_vk(src, v_row, lane);
        }
    }
    StateT* dst = packed_init + (static_cast<int64_t>(seq_idx) * 4 + v_head) * (128 * 128);
    store_state4_vk(dst, v_row, lane, val);
}

template <typename StateT>
__global__ void gdn_ssm_state_scatter_cuda_kernel(
    const StateT* __restrict__ packed_final,
    StateT* __restrict__ ssm_state_vk,
    const StateT* __restrict__ state_checkpoints,
    const int32_t* __restrict__ ckpt_cu_starts,
    StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ save_slot_ids,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ req_slot_ids,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int checkpoint_every_n) {
    const int seq_idx = blockIdx.x;
    const int hv_blk = blockIdx.y;
    const int v_head = hv_blk >> 4;
    const int v_blk = hv_blk & 15;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_row = v_blk * 8 + warp_id;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    if (q_start >= q_end) {
        return;
    }

    const int64_t slot = req_slot_ids[q_start];
    const StateT* src = packed_final + (static_cast<int64_t>(seq_idx) * 4 + v_head) * (128 * 128);
    StateT* dst = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;
    store_state4_vk(dst, v_row, lane, load_state4_vk(src, v_row, lane));

    if (state_checkpoints != nullptr && ckpt_cu_starts != nullptr &&
        cached_ssm_state_vk != nullptr && save_slot_ids != nullptr && checkpoint_every_n > 0) {
        const int ckpt_start = ckpt_cu_starts[seq_idx];
        const int ckpt_end = ckpt_cu_starts[seq_idx + 1];
        for (int c = ckpt_start; c < ckpt_end; ++c) {
            const int local_c = c - ckpt_start;
            const int64_t row = q_start + static_cast<int64_t>(local_c + 1) * checkpoint_every_n - 1;
            if (row < q_end) {
                const int32_t save_slot = save_slot_ids[row];
                if (save_slot >= 0 && save_slot < num_cached_slots) {
                    const StateT* csrc =
                        state_checkpoints + (static_cast<int64_t>(c) * 4 + v_head) * (128 * 128);
                    StateT* cdst =
                        cached_ssm_state_vk
                        + static_cast<int64_t>(save_slot) * stride_cached_ssm_slot
                        + v_head * stride_cached_ssm_head;
                    store_state4_vk(cdst, v_row, lane, load_state4_vk(csrc, v_row, lane));
                }
            }
        }
    }
}

// Single-launch SM120 Cluster-4 Split-V fused MTP / speculative verify kernel for 1 <= W <= 16.
// Grid = (num_seqs, 16, 1) with __cluster_dims__(1, 4, 1): 4 CTAs per (seq_idx, v_head), each
// owning 32 V-rows (8 warps x 4 V-rows, single pass with zero chunk loop). Fuses causal conv1d
// + SiLU + Q/K L2-norm + [V, K] recurrence + per-token rollback checkpoints + cluster-reduced
// gated RMSNorm epilogue into one launch.
constexpr int kMaxGdnMtpTokens = 16;

template <typename StateT>
__global__ __cluster_dims__(1, 8, 1) __launch_bounds__(256, 2) void gdn_verify_mtp_vk_cuda_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const float* __restrict__ norm_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ gated_out,
    __nv_bfloat16* __restrict__ cached_conv_state,
    StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_group,
    int64_t stride_conv_slot,
    int64_t stride_ssm_group,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_conv_group,
    int64_t stride_cached_conv_slot,
    int64_t stride_cached_ssm_group,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int64_t stride_out_row,
    int num_cached_slots,
    float eps,
    int gate_mode,
    int dummy_slot) {
    cg::cluster_group cluster = cg::this_cluster();
    const int64_t gi = static_cast<int64_t>(blockIdx.z);
    qkvzba += gi * 1544;
    conv_state += gi * stride_conv_group;
    conv_w += gi * 4096;
    a_log += gi * 4;
    dt_bias += gi * 4;
    ssm_state_vk += gi * stride_ssm_group;
    if (cached_conv_state != nullptr) {
        cached_conv_state += gi * stride_cached_conv_group;
    }
    if (cached_ssm_state_vk != nullptr) {
        cached_ssm_state_vk += gi * stride_cached_ssm_group;
    }
    gated_out += gi * 512;
    const int seq_idx = blockIdx.x;
    const int v_head = blockIdx.y >> 2;   // 0..3
    const int v_chunk = blockIdx.y & 3;   // 0..3 (cluster rank)
    const int k_head = v_head >> 1;       // 0..1
    const int tid = threadIdx.x;          // 0..255
    const int warp_id = tid >> 5;         // 0..7
    const int lane = tid & 31;            // 0..31

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    const int w_len = static_cast<int>(q_end - q_start);
    if (w_len <= 0 || w_len > kMaxGdnMtpTokens) {
        return;
    }

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    const int restore_slot =
        (restore_slot_ids != nullptr && cached_conv_state != nullptr && cached_ssm_state_vk != nullptr)
            ? restore_slot_ids[seq_idx]
            : -1;
    const bool has_restore = (restore_slot >= 0 && restore_slot < num_cached_slots);
    const bool write_qk_conv = (v_chunk == 0) && ((v_head & 1) == 0);

    __shared__ float s_q[kMaxGdnMtpTokens][128];
    __shared__ float s_k[kMaxGdnMtpTokens][128];
    __shared__ __nv_bfloat16 s_v[kMaxGdnMtpTokens][32];
    __shared__ __nv_bfloat16 s_out[kMaxGdnMtpTokens][32];
    __shared__ float s_partial_sq[kMaxGdnMtpTokens][8];
    __shared__ float s_decay[kMaxGdnMtpTokens];
    __shared__ float s_beta[kMaxGdnMtpTokens];
    __shared__ int32_t s_save[kMaxGdnMtpTokens];

    if (tid < w_len) {
        const int64_t row = q_start + tid;
        const __nv_bfloat16* row_ptr = qkvzba + row * stride_qkvzba_row;
        const float b_val = __bfloat162float(row_ptr[1536 + v_head]);
        const float a_val = __bfloat162float(row_ptr[1540 + v_head]);
        const float neg_a = -expf(a_log[v_head]);
        const float db = __bfloat162float(dt_bias[v_head]);
        s_beta[tid] = 1.0f / (1.0f + expf(-b_val));
        s_decay[tid] = expf(neg_a * softplus_f32(a_val + db));
        s_save[tid] = (save_slot_ids != nullptr) ? save_slot_ids[row] : -1;
    }
    __syncthreads();

    // Stage 1: Barrier-free causal Conv1d + SiLU over all w_len tokens for Q, K, and this CTA's 32 V channels.
    const int d = tid & 127;
    const int c_qk = (tid < 128) ? (k_head * 128 + d) : (256 + k_head * 128 + d);
    __nv_bfloat16* st_qk = conv_state + slot * stride_conv_slot + c_qk * 3;
    float qk_s0 = 0.0f, qk_s1 = 0.0f, qk_s2 = 0.0f;
    if (has_restore) {
        const __nv_bfloat16* cst =
            cached_conv_state + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c_qk * 3;
        qk_s0 = __bfloat162float(cst[0]);
        qk_s1 = __bfloat162float(cst[1]);
        qk_s2 = __bfloat162float(cst[2]);
    } else if (start_pos != 0) {
        qk_s0 = __bfloat162float(st_qk[0]);
        qk_s1 = __bfloat162float(st_qk[1]);
        qk_s2 = __bfloat162float(st_qk[2]);
    }
    const __nv_bfloat16* cw_qk = conv_w + c_qk * 4;
    const float wqk0 = __bfloat162float(cw_qk[0]);
    const float wqk1 = __bfloat162float(cw_qk[1]);
    const float wqk2 = __bfloat162float(cw_qk[2]);
    const float wqk3 = __bfloat162float(cw_qk[3]);

    for (int t = 0; t < w_len; ++t) {
        const int64_t row = q_start + t;
        const float x_qk = __bfloat162float(qkvzba[row * stride_qkvzba_row + c_qk]);
        const float y_qk = silu_f32(wqk0 * qk_s0 + wqk1 * qk_s1 + wqk2 * qk_s2 + wqk3 * x_qk);
        qk_s0 = qk_s1;
        qk_s1 = qk_s2;
        qk_s2 = x_qk;
        const float y_bf = __bfloat162float(__float2bfloat16_rn(y_qk));
        if (tid < 128) {
            s_q[t][d] = y_bf;
        } else {
            s_k[t][d] = y_bf;
        }
        if (write_qk_conv && cached_conv_state != nullptr) {
            const int32_t save_slot = s_save[t];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                __nv_bfloat16* cst =
                    cached_conv_state + static_cast<int64_t>(save_slot) * stride_cached_conv_slot + c_qk * 3;
                cst[0] = __float2bfloat16_rn(qk_s0);
                cst[1] = __float2bfloat16_rn(qk_s1);
                cst[2] = __float2bfloat16_rn(qk_s2);
            }
        }
    }
    // All 8 CTAs in the cluster share `k_head` and read `conv_state[slot, Q/K]`; synchronize
    // across the cluster before the designated writer updates `conv_state` in-place (prevents WAR).
    cluster.sync();
    if (write_qk_conv && slot != dummy_slot) {
        st_qk[0] = __float2bfloat16_rn(qk_s0);
        st_qk[1] = __float2bfloat16_rn(qk_s1);
        st_qk[2] = __float2bfloat16_rn(qk_s2);
    }

    // Threads 0..31 handle this CTA's 32 disjoint V channels.
    if (tid < 32) {
        const int c_v = 512 + v_head * 128 + v_chunk * 32 + tid;
        __nv_bfloat16* st_v = conv_state + slot * stride_conv_slot + c_v * 3;
        float v_s0 = 0.0f, v_s1 = 0.0f, v_s2 = 0.0f;
        if (has_restore) {
            const __nv_bfloat16* cst =
                cached_conv_state + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c_v * 3;
            v_s0 = __bfloat162float(cst[0]);
            v_s1 = __bfloat162float(cst[1]);
            v_s2 = __bfloat162float(cst[2]);
        } else if (start_pos != 0) {
            v_s0 = __bfloat162float(st_v[0]);
            v_s1 = __bfloat162float(st_v[1]);
            v_s2 = __bfloat162float(st_v[2]);
        }
        const __nv_bfloat16* cw_v = conv_w + c_v * 4;
        const float wv0 = __bfloat162float(cw_v[0]);
        const float wv1 = __bfloat162float(cw_v[1]);
        const float wv2 = __bfloat162float(cw_v[2]);
        const float wv3 = __bfloat162float(cw_v[3]);
        for (int t = 0; t < w_len; ++t) {
            const int64_t row = q_start + t;
            const float x_v = __bfloat162float(qkvzba[row * stride_qkvzba_row + c_v]);
            const float y_v = silu_f32(wv0 * v_s0 + wv1 * v_s1 + wv2 * v_s2 + wv3 * x_v);
            v_s0 = v_s1;
            v_s1 = v_s2;
            v_s2 = x_v;
            s_v[t][tid] = __float2bfloat16_rn(y_v);
            if (cached_conv_state != nullptr) {
                const int32_t save_slot = s_save[t];
                if (save_slot >= 0 && save_slot < num_cached_slots) {
                    __nv_bfloat16* cst =
                        cached_conv_state + static_cast<int64_t>(save_slot) * stride_cached_conv_slot + c_v * 3;
                    cst[0] = __float2bfloat16_rn(v_s0);
                    cst[1] = __float2bfloat16_rn(v_s1);
                    cst[2] = __float2bfloat16_rn(v_s2);
                }
            }
        }
        if (slot != dummy_slot) {
            st_v[0] = __float2bfloat16_rn(v_s0);
            st_v[1] = __float2bfloat16_rn(v_s1);
            st_v[2] = __float2bfloat16_rn(v_s2);
        }
    }
    __syncthreads();

    // Parallel warp-level L2-norm across all w_len tokens (warps 0..3 -> Q, warps 4..7 -> K).
    const bool is_q_warp = (warp_id < 4);
    const int norm_widx = warp_id & 3;
    for (int t = norm_widx; t < w_len; t += 4) {
        // Match gdn_qk_l2norm_rows_kernel's four 32-channel reduction trees.
        float* vec = is_q_warp ? s_q[t] : s_k[t];
        float values[4];
        float partial[4];
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            const float v = vec[part * 32 + lane];
            values[part] = v;
            partial[part] = warp_reduce_sum(v * v);
        }
        const float sq = partial[0] + partial[1] + partial[2] + partial[3];
        const float sc = rsqrtf(sq + 1.0e-6f) * (is_q_warp ? 0.08838834764831845f : 1.0f);
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            vec[part * 32 + lane] = values[part] * sc;
        }
    }
    __syncthreads();

    // Stage 2: Single-pass [V, K] recurrence for this CTA's 32 V-rows (8 warps x 4 V-rows).
    StateT* state_base = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;
    const StateT* restore_base = has_restore
        ? (cached_ssm_state_vk
           + static_cast<int64_t>(restore_slot) * stride_cached_ssm_slot
           + v_head * stride_cached_ssm_head)
        : nullptr;

    const int v_local_base = warp_id * 4;
    const int v_base = v_chunk * 32 + v_local_base;
    float4 st[4];
    if (restore_base != nullptr) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = load_state4_vk(restore_base, v_base + r, lane);
        }
    } else if (start_pos == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = load_state4_vk(state_base, v_base + r, lane);
        }
    }

    for (int t = 0; t < w_len; ++t) {
        const float4 q4 = reinterpret_cast<const float4*>(s_q[t])[lane];
        const float4 k4 = reinterpret_cast<const float4*>(s_k[t])[lane];
        const float decay = s_decay[t];
        const float beta = s_beta[t];

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r].x *= decay;
            st[r].y *= decay;
            st[r].z *= decay;
            st[r].w *= decay;
            const float kv_p = st[r].x * k4.x + st[r].y * k4.y + st[r].z * k4.z + st[r].w * k4.w;
            const float kv_mem = warp_reduce_sum(kv_p);
            const float v_val = __bfloat162float(s_v[t][v_local_base + r]);
            const float delta = (v_val - kv_mem) * beta;
            st[r].x += k4.x * delta;
            st[r].y += k4.y * delta;
            st[r].z += k4.z * delta;
            st[r].w += k4.w * delta;
            const float out_p = st[r].x * q4.x + st[r].y * q4.y + st[r].z * q4.z + st[r].w * q4.w;
            const float out_v = warp_reduce_sum(out_p);
            if (lane == 0) {
                s_out[t][v_local_base + r] = __float2bfloat16_rn(out_v);
            }
        }

        const int32_t save_slot = s_save[t];
        if (save_slot >= 0 && save_slot < num_cached_slots && cached_ssm_state_vk != nullptr) {
            StateT* cached_base =
                cached_ssm_state_vk
                + static_cast<int64_t>(save_slot) * stride_cached_ssm_slot
                + v_head * stride_cached_ssm_head;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                store_state4_vk(cached_base, v_base + r, lane, st[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (slot != dummy_slot) store_state4_vk(state_base, v_base + r, lane, st[r]);
    }
    __syncthreads();

    // Stage 3: Cluster-4 DSMEM partial sum-of-squares + fused Gated RMSNorm epilogue.
    for (int t = warp_id; t < w_len; t += 8) {
        // Match prefill's four consecutive channels per lane before the warp reduction.
        if (lane < 8) {
            const auto* v = &s_out[t][lane * 4];
            const float x0 = __bfloat162float(v[0]);
            const float x1 = __bfloat162float(v[1]);
            const float x2 = __bfloat162float(v[2]);
            const float x3 = __bfloat162float(v[3]);
            s_partial_sq[t][lane] = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
    }
    cluster.sync();

    const int head_col_base = v_head * 128 + v_chunk * 32;
    const int base_rank = (v_head & 1) * 4;
    const float w_val = norm_w[v_chunk * 32 + lane];
    for (int t = warp_id; t < w_len; t += 8) {
        const float sq = *cluster.map_shared_rank(&s_partial_sq[t][lane % 8], base_rank + lane / 8);
        const float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
        const int64_t row = q_start + t;
        const float xf = __bfloat162float(s_out[t][lane]);
        const float nf = __bfloat162float(__float2bfloat16_rn(xf * inv_rms));
        const float zf = __bfloat162float(
            qkvzba[row * stride_qkvzba_row + 1024 + head_col_base + lane]);
        const float out_f = (nf * w_val) * gate_act_f32(zf, gate_mode);
        gated_out[row * stride_out_row + head_col_base + lane] = __float2bfloat16_rn(out_f);
    }
    // Keep all peer CTAs alive until every CTA in the cluster finishes reading DSMEM.
    cluster.sync();
}

// ---------------------------------------------------------------------------
// Qwen3.8-Flash-Next (`qwen4_exp`) extensions: 512-expert align + 6-V-head GDN
// (`2 K-heads, 6 V-heads`, conv_dim=1280, v_dim=768, qkvzba_cols=2060)
// ---------------------------------------------------------------------------

__global__ void moe_align_block_size_512_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_pair_ids,
    int32_t* __restrict__ expert_ids_per_tile,
    int32_t* __restrict__ num_valid_tiles_out,
    int64_t num_pairs,
    int64_t max_padded_slots) {
    constexpr int kExperts = 512;
    constexpr int kNumWarps = kExperts / 32;
    __shared__ int s_counts[kExperts];
    __shared__ int s_warp_tiles[kNumWarps];
    __shared__ int s_tile_offsets[kExperts + 1];
    __shared__ int s_write_cursor[kExperts];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_counts[tid] = 0;
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += kExperts) {
        const int e = topk_ids[i];
        if (static_cast<unsigned>(e) < kExperts) {
            atomicAdd(&s_counts[e], 1);
        }
    }
    __syncthreads();

    const int tiles = (s_counts[tid] + kBlockM - 1) / kBlockM;
    int incl = tiles;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) s_warp_tiles[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kNumWarps ? s_warp_tiles[lane] : 0;
#pragma unroll
        for (int off = 1; off < kNumWarps; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += up;
        }
        if (lane < kNumWarps) s_warp_tiles[lane] = w;
    }
    __syncthreads();
    const int excl = incl - tiles + (warp > 0 ? s_warp_tiles[warp - 1] : 0);
    s_tile_offsets[tid] = excl;
    if (tid == kExperts - 1) {
        s_tile_offsets[kExperts] = excl + tiles;
        *num_valid_tiles_out = excl + tiles;
    }
    __syncthreads();

    const int total_tiles = s_tile_offsets[kExperts];
    const int64_t total_slots = static_cast<int64_t>(total_tiles) * kBlockM;
    const int64_t clear_limit = total_slots < max_padded_slots ? total_slots : max_padded_slots;
    for (int64_t idx = tid; idx < clear_limit; idx += kExperts) {
        sorted_pair_ids[idx] = -1;
    }

    const int tile_start = s_tile_offsets[tid];
    const int tile_end = s_tile_offsets[tid + 1];
    for (int t = tile_start; t < tile_end; ++t) {
        expert_ids_per_tile[t] = tid;
    }
    s_write_cursor[tid] = tile_start * kBlockM;
    __syncthreads();

    for (int64_t i = tid; i < num_pairs; i += kExperts) {
        const int e = topk_ids[i];
        if (static_cast<unsigned>(e) < kExperts) {
            const int dst = atomicAdd(&s_write_cursor[e], 1);
            if (dst < max_padded_slots) {
                sorted_pair_ids[dst] = static_cast<int32_t>(i);
            }
        }
    }
}

__global__ void gdn_decode_prologue_conv_qknorm_vk6_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    float* __restrict__ qk_norm_out,
    __nv_bfloat16* __restrict__ v_out,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int num_active_rows) {
    const int64_t row = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (row >= num_active_rows) {
        return;
    }

    __shared__ float s_sq[8];
    __shared__ float s_scales[2];

    const int64_t slot = req_slot_ids[row];
    const int pos = positions[row];
    const __nv_bfloat16* row_ptr = qkvzba + row * stride_qkvzba_row;
    __nv_bfloat16* conv_slot = conv_state + slot * stride_conv_slot;

    const int c_qk = (tid < 128) ? (kh * 128 + tid) : (256 + kh * 128 + (tid - 128));
    const float qk_val = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_qk, pos);

    const int c_v0 = 512 + kh * 384 + tid;
    const float v0 = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_v0, pos);
    v_out[row * 768 + kh * 384 + tid] = __float2bfloat16_rn(v0);
    if (tid < 128) {
        const int c_v2 = 512 + kh * 384 + 256 + tid;
        const float v2 = conv1d_silu_bf16_round(row_ptr, conv_slot, conv_w, c_v2, pos);
        v_out[row * 768 + kh * 384 + 256 + tid] = __float2bfloat16_rn(v2);
    }

    const float w_sq = warp_reduce_sum(qk_val * qk_val);
    if (lane == 0) {
        s_sq[warp_id] = w_sq;
    }
    __syncthreads();
    if (tid == 0) {
        s_scales[0] =
            rsqrtf(s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3] + 1.0e-6f) * 0.08838834764831845f;
        s_scales[1] = rsqrtf(s_sq[4] + s_sq[5] + s_sq[6] + s_sq[7] + 1.0e-6f);
    }
    __syncthreads();
    if (tid < 128) {
        qk_norm_out[row * 512 + kh * 128 + tid] = qk_val * s_scales[0];
    } else {
        qk_norm_out[row * 512 + 256 + kh * 128 + (tid - 128)] = qk_val * s_scales[1];
    }
}

template <typename StateT>
__global__ void gdn_decode_48tile_vk6_kernel(
    const float* __restrict__ qk_norm,
    const __nv_bfloat16* __restrict__ v_conv,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ raw_out,
    int64_t stride_qkvzba_row,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int num_active_rows) {
    const int64_t row = blockIdx.x;
    if (row >= num_active_rows) {
        return;
    }
    const int hv_tile = blockIdx.y;
    const int vh = hv_tile >> 3;
    const int v_blk = hv_tile & 7;
    const int kh = (vh < 3) ? 0 : 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t slot = req_slot_ids[row];
    const int pos = positions[row];
    const int v_base = v_blk * 16 + warp_id * 4;
    StateT* state_base = ssm_state_vk + slot * stride_ssm_slot + vh * stride_ssm_head;

    float4 st_regs[4];
    if (pos == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st_regs[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st_regs[r] = load_state4_vk(state_base, v_base + r, lane);
        }
    }

    const float4 q4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + kh * 128)[lane];
    const float4 k4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + 256 + kh * 128)[lane];
    const __nv_bfloat16* row_ptr = qkvzba + row * stride_qkvzba_row;
    const float beta = 1.0f / (1.0f + expf(-__bfloat162float(row_ptr[2048 + vh])));
    const float decay = expf(
        -expf(a_log[vh]) *
        softplus_f32(__bfloat162float(row_ptr[2054 + vh]) + __bfloat162float(dt_bias[vh])));
    const __nv_bfloat16* v_ptr = v_conv + row * 768 + vh * 128;
    __nv_bfloat16* out_ptr = raw_out + row * 768 + vh * 128;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int vr = v_base + r;
        float4 st4 = st_regs[r];
        st4.x *= decay;
        st4.y *= decay;
        st4.z *= decay;
        st4.w *= decay;
        const float kv_mem =
            warp_reduce_sum(st4.x * k4.x + st4.y * k4.y + st4.z * k4.z + st4.w * k4.w);
        const float delta = (__bfloat162float(v_ptr[vr]) - kv_mem) * beta;
        st4.x += k4.x * delta;
        st4.y += k4.y * delta;
        st4.z += k4.z * delta;
        st4.w += k4.w * delta;
        store_state4_vk(state_base, vr, lane, st4);
        const float out_v =
            warp_reduce_sum(st4.x * q4.x + st4.y * q4.y + st4.z * q4.z + st4.w * q4.w);
        if (lane == 0) {
            out_ptr[vr] = __float2bfloat16_rn(out_v);
        }
    }
}

__global__ void gdn_rmsnorm_gated_silu_vk6_cuda_kernel(
    const __nv_bfloat16* __restrict__ raw_out,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ gated_out,
    int64_t stride_qkvzba_row,
    int num_active_rows,
    float eps,
    int gate_mode) {
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int v_head = tid >> 5;
    const int lane = tid & 31;
    const int base_off = v_head * 128 + lane * 4;
    if (row >= num_active_rows) {
        *reinterpret_cast<uint2*>(gated_out + row * 768 + base_off) = make_uint2(0, 0);
        return;
    }
    const uint2 rx = *reinterpret_cast<const uint2*>(raw_out + row * 768 + base_off);
    const uint2 rz =
        *reinterpret_cast<const uint2*>(qkvzba + row * stride_qkvzba_row + 1280 + base_off);
    const float4 wf = *reinterpret_cast<const float4*>(norm_w + lane * 4);
    const float2 xf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.x));
    const float2 xf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rx.y));
    const float2 zf01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.x));
    const float2 zf23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rz.y));
    const float sq = xf01.x * xf01.x + xf01.y * xf01.y + xf23.x * xf23.x + xf23.y * xf23.y;
    const float inv_rms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);
    const float2 nf01 =
        __bfloat1622float2(__floats2bfloat162_rn(xf01.x * inv_rms, xf01.y * inv_rms));
    const float2 nf23 =
        __bfloat1622float2(__floats2bfloat162_rn(xf23.x * inv_rms, xf23.y * inv_rms));
    const __nv_bfloat162 out01 = __floats2bfloat162_rn(
        (nf01.x * wf.x) * gate_act_f32(zf01.x, gate_mode),
        (nf01.y * wf.y) * gate_act_f32(zf01.y, gate_mode));
    const __nv_bfloat162 out23 = __floats2bfloat162_rn(
        (nf23.x * wf.z) * gate_act_f32(zf23.x, gate_mode),
        (nf23.y * wf.w) * gate_act_f32(zf23.y, gate_mode));
    uint2 packed_out;
    packed_out.x = *reinterpret_cast<const uint32_t*>(&out01);
    packed_out.y = *reinterpret_cast<const uint32_t*>(&out23);
    *reinterpret_cast<uint2*>(gated_out + row * 768 + base_off) = packed_out;
}

__global__ void gdn_conv1d_prefill_varlen_vk6_cuda_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ qkv_conv_out,
    __nv_bfloat16* __restrict__ cached_conv_state,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_in_row,
    int64_t stride_state_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int c = blockIdx.y * 64 + threadIdx.x;
    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    if (q_start >= q_end) {
        return;
    }

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    __nv_bfloat16* st = conv_state + slot * stride_state_slot + c * 3;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    const int restore_slot =
        (restore_slot_ids != nullptr && cached_conv_state != nullptr)
            ? restore_slot_ids[seq_idx]
            : -1;
    if (restore_slot >= 0 && restore_slot < num_cached_slots) {
        const __nv_bfloat16* cst =
            cached_conv_state + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c * 3;
        s0 = __bfloat162float(cst[0]);
        s1 = __bfloat162float(cst[1]);
        s2 = __bfloat162float(cst[2]);
    } else if (start_pos != 0) {
        s0 = __bfloat162float(st[0]);
        s1 = __bfloat162float(st[1]);
        s2 = __bfloat162float(st[2]);
    }
    const __nv_bfloat16* cw = conv_w + c * 4;
    const float w0 = __bfloat162float(cw[0]);
    const float w1 = __bfloat162float(cw[1]);
    const float w2 = __bfloat162float(cw[2]);
    const float w3 = __bfloat162float(cw[3]);

    for (int64_t row = q_start; row < q_end; ++row) {
        const float x = __bfloat162float(qkvzba[row * stride_in_row + c]);
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float y = silu_f32(acc);
        qkv_conv_out[row * 1280 + c] = __float2bfloat16_rn(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (save_slot_ids != nullptr && cached_conv_state != nullptr) {
            const int32_t save_slot = save_slot_ids[row];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                __nv_bfloat16* cst =
                    cached_conv_state + static_cast<int64_t>(save_slot) * stride_cached_conv_slot + c * 3;
                cst[0] = __float2bfloat16_rn(s0);
                cst[1] = __float2bfloat16_rn(s1);
                cst[2] = __float2bfloat16_rn(s2);
            }
        }
    }
    st[0] = __float2bfloat16_rn(s0);
    st[1] = __float2bfloat16_rn(s1);
    st[2] = __float2bfloat16_rn(s2);
}

__global__ void gdn_qk_l2norm_rows_vk6_kernel(
    const __nv_bfloat16* __restrict__ qkv_conv,
    float* __restrict__ qk_norm,
    int total_rows) {
    const int64_t row = blockIdx.x;
    if (row >= total_rows) {
        return;
    }
    const int vec_id = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float s_w[4];
    __shared__ float s_scale;

    const float v = __bfloat162float(qkv_conv[row * 1280 + vec_id * 128 + tid]);
    const float w_sq = warp_reduce_sum(v * v);
    if ((tid & 31) == 0) {
        s_w[tid >> 5] = w_sq;
    }
    __syncthreads();
    if (tid == 0) {
        const float sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        const float extra = (vec_id < 2) ? 0.08838834764831845f : 1.0f;
        s_scale = rsqrtf(sq + 1.0e-6f) * extra;
    }
    __syncthreads();
    qk_norm[row * 512 + vec_id * 128 + tid] = v * s_scale;
}

template <typename StateT>
__global__ void gdn_prefill_recurrent_vk6_kernel(
    const float* __restrict__ qk_norm,
    const __nv_bfloat16* __restrict__ qkv_conv,
    const __nv_bfloat16* __restrict__ qkvzba,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    StateT* __restrict__ ssm_state_vk,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ raw_out,
    StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_qkvzba_row,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int hv_tile = blockIdx.y;
    const int v_head = hv_tile >> 3;
    const int v_blk = hv_tile & 7;
    const int k_head = (v_head < 3) ? 0 : 1;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    if (q_start >= q_end) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    const int v_base = v_blk * 16 + warp_id * 4;
    StateT* state_base = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;

    const int restore_slot =
        (restore_slot_ids != nullptr && cached_ssm_state_vk != nullptr)
            ? restore_slot_ids[seq_idx]
            : -1;
    float4 st[4];
    if (restore_slot >= 0 && restore_slot < num_cached_slots) {
        const StateT* cached_base =
            cached_ssm_state_vk
            + static_cast<int64_t>(restore_slot) * stride_cached_ssm_slot
            + v_head * stride_cached_ssm_head;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = load_state4_vk(cached_base, v_base + r, lane);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            st[r] = (start_pos == 0)
                ? make_float4(0.f, 0.f, 0.f, 0.f)
                : load_state4_vk(state_base, v_base + r, lane);
        }
    }

    const float neg_a = -expf(a_log[v_head]);
    const float db = __bfloat162float(dt_bias[v_head]);

    for (int64_t row = q_start; row < q_end; ++row) {
        const float4 q4 = reinterpret_cast<const float4*>(qk_norm + row * 512 + k_head * 128)[lane];
        const float4 k4 =
            reinterpret_cast<const float4*>(qk_norm + row * 512 + 256 + k_head * 128)[lane];
        const __nv_bfloat16* zb_row = qkvzba + row * stride_qkvzba_row;
        const float beta = 1.0f / (1.0f + expf(-__bfloat162float(zb_row[2048 + v_head])));
        const float decay = expf(neg_a * softplus_f32(__bfloat162float(zb_row[2054 + v_head]) + db));
        const __nv_bfloat16* v_row = qkv_conv + row * 1280 + 512 + v_head * 128;
        __nv_bfloat16* out_row = raw_out + row * 768 + v_head * 128;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int vr = v_base + r;
            st[r].x *= decay;
            st[r].y *= decay;
            st[r].z *= decay;
            st[r].w *= decay;
            const float kv_mem =
                warp_reduce_sum(st[r].x * k4.x + st[r].y * k4.y + st[r].z * k4.z + st[r].w * k4.w);
            const float delta = (__bfloat162float(v_row[vr]) - kv_mem) * beta;
            st[r].x += k4.x * delta;
            st[r].y += k4.y * delta;
            st[r].z += k4.z * delta;
            st[r].w += k4.w * delta;
            const float out_v =
                warp_reduce_sum(st[r].x * q4.x + st[r].y * q4.y + st[r].z * q4.z + st[r].w * q4.w);
            if (lane == 0) {
                out_row[vr] = __float2bfloat16_rn(out_v);
            }
        }

        if (save_slot_ids != nullptr && cached_ssm_state_vk != nullptr) {
            const int32_t save_slot = save_slot_ids[row];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                StateT* cached_base =
                    cached_ssm_state_vk
                    + static_cast<int64_t>(save_slot) * stride_cached_ssm_slot
                    + v_head * stride_cached_ssm_head;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    store_state4_vk(cached_base, v_base + r, lane, st[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        store_state4_vk(state_base, v_base + r, lane, st[r]);
    }
}

__global__ void gdn_prefill_conv_prep_vk6_cuda_kernel(
    const __nv_bfloat16* __restrict__ qkvzba,
    __nv_bfloat16* __restrict__ conv_state,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    __nv_bfloat16* __restrict__ cached_conv_state,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ save_slot_ids,
    int64_t stride_in_row,
    int64_t stride_state_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots,
    float q_scale,
    int output_g_exp,
    int inline_state_update) {
    constexpr int kBlockT = 64;
    const int seq_idx = blockIdx.x;
    const int t_chunk = blockIdx.y;
    const int head_idx = blockIdx.z;  // 0..1: Q, 2..3: K, 4..9: V
    const int tid = threadIdx.x;      // 0..127
    const int c = head_idx * 128 + tid;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    const int64_t t_start = q_start + static_cast<int64_t>(t_chunk) * kBlockT;
    if (t_start >= q_end) {
        return;
    }
    const int64_t t_end = (t_start + kBlockT < q_end) ? (t_start + kBlockT) : q_end;

    const int64_t slot = req_slot_ids[q_start];
    const int start_pos = positions[q_start];
    __nv_bfloat16* st = conv_state + slot * stride_state_slot + c * 3;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (t_chunk > 0) {
        s0 = __bfloat162float(qkvzba[(t_start - 3) * stride_in_row + c]);
        s1 = __bfloat162float(qkvzba[(t_start - 2) * stride_in_row + c]);
        s2 = __bfloat162float(qkvzba[(t_start - 1) * stride_in_row + c]);
    } else {
        const int restore_slot =
            (restore_slot_ids != nullptr && cached_conv_state != nullptr)
                ? restore_slot_ids[seq_idx]
                : -1;
        if (restore_slot >= 0 && restore_slot < num_cached_slots) {
            const __nv_bfloat16* cst =
                cached_conv_state
                + static_cast<int64_t>(restore_slot) * stride_cached_conv_slot + c * 3;
            s0 = __bfloat162float(cst[0]);
            s1 = __bfloat162float(cst[1]);
            s2 = __bfloat162float(cst[2]);
        } else if (start_pos != 0) {
            s0 = __bfloat162float(st[0]);
            s1 = __bfloat162float(st[1]);
            s2 = __bfloat162float(st[2]);
        }
    }

    const __nv_bfloat16* cw = conv_w + c * 4;
    const float w0 = __bfloat162float(cw[0]);
    const float w1 = __bfloat162float(cw[1]);
    const float w2 = __bfloat162float(cw[2]);
    const float w3 = __bfloat162float(cw[3]);

    __shared__ float s_w[4];
    __shared__ float s_scale;

    for (int64_t row = t_start; row < t_end; ++row) {
        const float x = __bfloat162float(qkvzba[row * stride_in_row + c]);
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        const float y = silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = x;

        if (save_slot_ids != nullptr && cached_conv_state != nullptr) {
            const int32_t save_slot = save_slot_ids[row];
            if (save_slot >= 0 && save_slot < num_cached_slots) {
                __nv_bfloat16* cst =
                    cached_conv_state
                    + static_cast<int64_t>(save_slot) * stride_cached_conv_slot + c * 3;
                cst[0] = __float2bfloat16_rn(s0);
                cst[1] = __float2bfloat16_rn(s1);
                cst[2] = __float2bfloat16_rn(s2);
            }
        }

        if (head_idx < 4) {
            const float w_sq = warp_reduce_sum(y * y);
            if ((tid & 31) == 0) {
                s_w[tid >> 5] = w_sq;
            }
            __syncthreads();
            if (tid == 0) {
                const float sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
                const float sc = (head_idx < 2) ? q_scale : 1.0f;
                s_scale = rsqrtf(sq + 1.0e-6f) * sc;
            }
            __syncthreads();
            const __nv_bfloat16 y_norm = __float2bfloat16_rn(y * s_scale);
            if (head_idx < 2) {
                q_out[(row * 2 + head_idx) * 128 + tid] = y_norm;
            } else {
                k_out[(row * 2 + (head_idx - 2)) * 128 + tid] = y_norm;
            }
        } else {
            const int vh = head_idx - 4;
            v_out[(row * 6 + vh) * 128 + tid] = __float2bfloat16_rn(y);
        }
    }

    if (head_idx >= 4 && tid < kBlockT) {
        const int vh = head_idx - 4;
        const int64_t r = t_start + tid;
        if (r < t_end) {
            const __nv_bfloat16* row_ptr = qkvzba + r * stride_in_row;
            const float b_val = __bfloat162float(row_ptr[2048 + vh]);
            const float a_val = __bfloat162float(row_ptr[2054 + vh]);
            const float neg_a = -expf(a_log[vh]);
            const float db = __bfloat162float(dt_bias[vh]);
            const float g_val = neg_a * softplus_f32(a_val + db);
            g_out[r * 6 + vh] = output_g_exp ? expf(g_val) : g_val;
            beta_out[r * 6 + vh] = 1.0f / (1.0f + expf(-b_val));
        }
    }

    if (inline_state_update && t_end == q_end) {
        st[0] = __float2bfloat16_rn(s0);
        st[1] = __float2bfloat16_rn(s1);
        st[2] = __float2bfloat16_rn(s2);
    }
}

template <typename StateT>
__global__ void gdn_ssm_state_gather_vk6_cuda_kernel(
    const StateT* __restrict__ ssm_state_vk,
    const StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ restore_slot_ids,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ req_slot_ids,
    StateT* __restrict__ packed_init,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots) {
    const int seq_idx = blockIdx.x;
    const int hv_blk = blockIdx.y;
    const int v_head = hv_blk >> 4;
    const int v_blk = hv_blk & 15;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_row = v_blk * 8 + warp_id;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    float4 val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (q_start < q_end) {
        const int restore_slot =
            (restore_slot_ids != nullptr && cached_ssm_state_vk != nullptr)
                ? restore_slot_ids[seq_idx]
                : -1;
        if (restore_slot >= 0 && restore_slot < num_cached_slots) {
            const StateT* src =
                cached_ssm_state_vk
                + static_cast<int64_t>(restore_slot) * stride_cached_ssm_slot
                + v_head * stride_cached_ssm_head;
            val = load_state4_vk(src, v_row, lane);
        } else if (positions[q_start] != 0) {
            const int64_t slot = req_slot_ids[q_start];
            const StateT* src = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;
            val = load_state4_vk(src, v_row, lane);
        }
    }
    StateT* dst = packed_init + (static_cast<int64_t>(seq_idx) * 6 + v_head) * (128 * 128);
    store_state4_vk(dst, v_row, lane, val);
}

template <typename StateT>
__global__ void gdn_ssm_state_scatter_vk6_cuda_kernel(
    const StateT* __restrict__ packed_final,
    StateT* __restrict__ ssm_state_vk,
    const StateT* __restrict__ state_checkpoints,
    const int32_t* __restrict__ ckpt_cu_starts,
    StateT* __restrict__ cached_ssm_state_vk,
    const int32_t* __restrict__ save_slot_ids,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ req_slot_ids,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int checkpoint_every_n) {
    const int seq_idx = blockIdx.x;
    const int hv_blk = blockIdx.y;
    const int v_head = hv_blk >> 4;
    const int v_blk = hv_blk & 15;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_row = v_blk * 8 + warp_id;

    const int64_t q_start = query_start_loc[seq_idx];
    const int64_t q_end = query_start_loc[seq_idx + 1];
    if (q_start >= q_end) {
        return;
    }

    const int64_t slot = req_slot_ids[q_start];
    const StateT* src = packed_final + (static_cast<int64_t>(seq_idx) * 6 + v_head) * (128 * 128);
    StateT* dst = ssm_state_vk + slot * stride_ssm_slot + v_head * stride_ssm_head;
    store_state4_vk(dst, v_row, lane, load_state4_vk(src, v_row, lane));

    if (state_checkpoints != nullptr && ckpt_cu_starts != nullptr &&
        cached_ssm_state_vk != nullptr && save_slot_ids != nullptr && checkpoint_every_n > 0) {
        const int ckpt_start = ckpt_cu_starts[seq_idx];
        const int ckpt_end = ckpt_cu_starts[seq_idx + 1];
        for (int c = ckpt_start; c < ckpt_end; ++c) {
            const int local_c = c - ckpt_start;
            const int64_t row = q_start + static_cast<int64_t>(local_c + 1) * checkpoint_every_n - 1;
            if (row < q_end) {
                const int32_t save_slot = save_slot_ids[row];
                if (save_slot >= 0 && save_slot < num_cached_slots) {
                    const StateT* csrc =
                        state_checkpoints + (static_cast<int64_t>(c) * 6 + v_head) * (128 * 128);
                    StateT* cdst =
                        cached_ssm_state_vk
                        + static_cast<int64_t>(save_slot) * stride_cached_ssm_slot
                        + v_head * stride_cached_ssm_head;
                    store_state4_vk(cdst, v_row, lane, load_state4_vk(csrc, v_row, lane));
                }
            }
        }
    }
}

}  // namespace

void launch_decode_select_tokens_cuda(
    int32_t* tokens,
    const int32_t* last_tokens,
    const int32_t* req_slot_ids,
    const int32_t* mode,
    int64_t num_rows,
    int64_t active_slots,
    std::uintptr_t stream_handle) {
    if (num_rows == 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned int blocks = static_cast<unsigned int>((num_rows + 127) / 128);
    decode_select_tokens_kernel<<<blocks, 128, 0, stream>>>(
        tokens, last_tokens, req_slot_ids, mode, num_rows, active_slots);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_decode_publish_tokens_cuda(
    int32_t* last_tokens,
    const int32_t* req_slot_ids,
    const int32_t* top2_tokens,
    int64_t num_rows,
    int64_t active_slots,
    std::uintptr_t stream_handle) {
    if (num_rows == 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const unsigned int blocks = static_cast<unsigned int>((num_rows + 127) / 128);
    decode_publish_tokens_kernel<<<blocks, 128, 0, stream>>>(
        last_tokens, req_slot_ids, top2_tokens, num_rows, active_slots);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_moe_align_block_size_cuda(
    const int32_t* topk_ids,
    int32_t* sorted_pair_ids,
    int32_t* expert_ids_per_tile,
    int32_t* num_valid_tiles,
    int64_t num_pairs,
    int64_t max_padded_slots,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    if (num_pairs == 64 && max_padded_slots >= 64 * kBlockM) {
        moe_align_64_pairs_kernel<<<1, 256, 0, stream>>>(
            topk_ids, sorted_pair_ids, expert_ids_per_tile, num_valid_tiles);
        XENGINE_CUDA_CHECK(cudaGetLastError());
        return;
    }
    moe_align_block_size_256_kernel<<<1, 256, 0, stream>>>(
        topk_ids,
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        num_pairs,
        max_padded_slots);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_local_top2_bf16_cuda(
    const void* logits_bf16,
    float* out_top2_vals,
    int32_t* out_top2_ids,
    int64_t num_rows,
    int64_t stride_row,
    int vocab_per_rank,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const bool aligned8 = (vocab_per_rank & 7) == 0 && (stride_row & 7) == 0
        && (reinterpret_cast<std::uintptr_t>(logits_bf16) & 15U) == 0U;
    if (aligned8 && num_rows > 0 && num_rows <= kTop2MaxScratchRows && vocab_per_rank >= 8192) {
        Top2Acc* scratch = get_top2_scratch_buf(stream);
        if (scratch != nullptr) {
            int splits = static_cast<int>(256 / num_rows);
            if (splits > kTop2MaxSplits) splits = kTop2MaxSplits;
            if (splits < 1) splits = 1;
            const dim3 grid(
                static_cast<unsigned int>(splits),
                static_cast<unsigned int>(num_rows));
            local_top2_bf16_split_vec_kernel<<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
                scratch,
                stride_row,
                vocab_per_rank,
                splits);
            local_top2_bf16_reduce_splits_kernel<<<static_cast<unsigned int>(num_rows), 64, 0, stream>>>(
                scratch,
                out_top2_vals,
                out_top2_ids,
                splits);
            XENGINE_CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    local_top2_bf16_kernel<<<static_cast<unsigned int>(num_rows), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits_bf16),
        out_top2_vals,
        out_top2_ids,
        stride_row,
        vocab_per_rank);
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
        vocab_per_rank);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_decode_cluster2_vk_grouped_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* gated_out_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_group,
    int64_t stride_conv_slot,
    int64_t stride_ssm_group,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_out_row,
    int n_groups,
    int num_rows,
    int num_active_rows,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_rows <= 0 || n_groups <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(2 * 2, static_cast<unsigned int>(num_rows), static_cast<unsigned int>(n_groups));
    if (state_is_bf16) {
        gdn_decode_fused_cluster2_512_vk_kernel<__nv_bfloat16><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            norm_w_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
            stride_qkvzba_row,
            stride_conv_group,
            stride_conv_slot,
            stride_ssm_group,
            stride_ssm_slot,
            stride_ssm_head,
            stride_out_row,
            num_active_rows,
            eps,
            gate_mode);
    } else {
        gdn_decode_fused_cluster2_512_vk_kernel<float><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            norm_w_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
            stride_qkvzba_row,
            stride_conv_group,
            stride_conv_slot,
            stride_ssm_group,
            stride_ssm_slot,
            stride_ssm_head,
            stride_out_row,
            num_active_rows,
            eps,
            gate_mode);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_decode_cluster2_vk_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* gated_out_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int num_rows,
    int num_active_rows,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    launch_gdn_decode_cluster2_vk_grouped_cuda(
        qkvzba_ptr,
        conv_state_ptr,
        conv_w_ptr,
        a_log_ptr,
        dt_bias_ptr,
        ssm_state_vk_ptr,
        norm_w_ptr,
        positions_ptr,
        req_slot_ids_ptr,
        gated_out_ptr,
        stride_qkvzba_row,
        0,
        stride_conv_slot,
        0,
        stride_ssm_slot,
        stride_ssm_head,
        512,
        1,
        num_rows,
        num_active_rows,
        eps,
        gate_mode,
        state_is_bf16,
        stream_handle);
}

void launch_gdn_decode_split_vk_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    float* qk_norm_scratch_ptr,
    void* v_conv_scratch_ptr,
    void* raw_out_ptr,
    void* gated_out_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int num_rows,
    int num_active_rows,
    float eps,
    int mode,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_rows <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 g_pro(static_cast<unsigned int>(num_rows), 2, 1);
    gdn_decode_prologue_conv_qknorm_kernel<<<g_pro, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
        positions_ptr,
        req_slot_ids_ptr,
        qk_norm_scratch_ptr,
        reinterpret_cast<__nv_bfloat16*>(v_conv_scratch_ptr),
        stride_qkvzba_row,
        stride_conv_slot,
        num_active_rows);
    if (mode == 0) {
        dim3 g_vh(static_cast<unsigned int>(num_rows), 4, 1);
        if (state_is_bf16) {
            gdn_decode_vhead512_epilogue_vk_kernel<__nv_bfloat16><<<g_vh, 512, 0, stream>>>(
                qk_norm_scratch_ptr,
                reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
                reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
                a_log_ptr,
                reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
                reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
                norm_w_ptr,
                positions_ptr,
                req_slot_ids_ptr,
                reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
                stride_qkvzba_row,
                stride_ssm_slot,
                stride_ssm_head,
                num_active_rows,
                eps,
                gate_mode);
        } else {
            gdn_decode_vhead512_epilogue_vk_kernel<float><<<g_vh, 512, 0, stream>>>(
                qk_norm_scratch_ptr,
                reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
                reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
                a_log_ptr,
                reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
                reinterpret_cast<float*>(ssm_state_vk_ptr),
                norm_w_ptr,
                positions_ptr,
                req_slot_ids_ptr,
                reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
                stride_qkvzba_row,
                stride_ssm_slot,
                stride_ssm_head,
                num_active_rows,
                eps,
                gate_mode);
        }
    } else {
        dim3 g_32(static_cast<unsigned int>(num_rows), 32, 1);
        if (state_is_bf16) {
            gdn_decode_32tile_vk_kernel<__nv_bfloat16><<<g_32, 128, 0, stream>>>(
                qk_norm_scratch_ptr,
                reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
                reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
                a_log_ptr,
                reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
                reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
                positions_ptr,
                req_slot_ids_ptr,
                reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
                stride_qkvzba_row,
                stride_ssm_slot,
                stride_ssm_head,
                num_active_rows);
        } else {
            gdn_decode_32tile_vk_kernel<float><<<g_32, 128, 0, stream>>>(
                qk_norm_scratch_ptr,
                reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
                reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
                a_log_ptr,
                reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
                reinterpret_cast<float*>(ssm_state_vk_ptr),
                positions_ptr,
                req_slot_ids_ptr,
                reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
                stride_qkvzba_row,
                stride_ssm_slot,
                stride_ssm_head,
                num_active_rows);
        }
        gdn_rmsnorm_gated_silu_decode_cuda_kernel<<<static_cast<unsigned int>(num_rows), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(raw_out_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            norm_w_ptr,
            reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
            stride_qkvzba_row,
            num_active_rows,
            eps,
            gate_mode);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_prefill_vk_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    float* qk_norm_scratch_ptr,
    void* v_conv_scratch_ptr,
    void* raw_out_ptr,
    void* gated_out_ptr,
    void* cached_conv_state_ptr,
    void* cached_ssm_state_vk_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* save_slot_ids_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_conv_slot,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int num_seqs,
    int total_rows,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (total_rows <= 0 || num_seqs <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

    dim3 grid_conv(static_cast<unsigned int>(num_seqs), 16, 1);
    gdn_conv1d_prefill_varlen_cuda_kernel<<<grid_conv, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
        query_start_loc_ptr,
        positions_ptr,
        req_slot_ids_ptr,
        reinterpret_cast<__nv_bfloat16*>(v_conv_scratch_ptr),
        reinterpret_cast<__nv_bfloat16*>(cached_conv_state_ptr),
        restore_slot_ids_ptr,
        save_slot_ids_ptr,
        stride_qkvzba_row,
        stride_conv_slot,
        stride_cached_conv_slot,
        num_cached_slots);

    dim3 grid_norm(static_cast<unsigned int>(total_rows), 4, 1);
    gdn_qk_l2norm_rows_kernel<<<grid_norm, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
        qk_norm_scratch_ptr,
        total_rows);

    dim3 grid_rec(static_cast<unsigned int>(num_seqs), 32, 1);
    if (state_is_bf16) {
        gdn_prefill_recurrent_vk_kernel<__nv_bfloat16><<<grid_rec, 128, 0, stream>>>(
            qk_norm_scratch_ptr,
            reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            save_slot_ids_ptr,
            stride_qkvzba_row,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    } else {
        gdn_prefill_recurrent_vk_kernel<float><<<grid_rec, 128, 0, stream>>>(
            qk_norm_scratch_ptr,
            reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
            reinterpret_cast<float*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            save_slot_ids_ptr,
            stride_qkvzba_row,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    }

    gdn_rmsnorm_gated_silu_cuda_kernel<<<static_cast<unsigned int>(total_rows), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        norm_w_ptr,
        reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
        stride_qkvzba_row,
        total_rows,
        eps,
        gate_mode);

    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_prefill_conv_prep_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* q_out_ptr,
    void* k_out_ptr,
    void* v_out_ptr,
    float* g_out_ptr,
    float* beta_out_ptr,
    void* cached_conv_state_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* save_slot_ids_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots,
    int num_seqs,
    int max_seq_len,
    float q_scale,
    int output_g_exp,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0 || max_seq_len <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int max_t_chunks = (max_seq_len + 63) / 64;
    const int inline_state_update = (max_t_chunks == 1) ? 1 : 0;

    dim3 grid_prep(
        static_cast<unsigned int>(num_seqs),
        static_cast<unsigned int>(max_t_chunks),
        8);
    gdn_prefill_conv_prep_cuda_kernel<<<grid_prep, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
        a_log_ptr,
        reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
        query_start_loc_ptr,
        positions_ptr,
        req_slot_ids_ptr,
        reinterpret_cast<__nv_bfloat16*>(q_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(k_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(v_out_ptr),
        g_out_ptr,
        beta_out_ptr,
        reinterpret_cast<__nv_bfloat16*>(cached_conv_state_ptr),
        restore_slot_ids_ptr,
        save_slot_ids_ptr,
        stride_qkvzba_row,
        stride_conv_slot,
        stride_cached_conv_slot,
        num_cached_slots,
        q_scale,
        output_g_exp,
        inline_state_update);

    if (!inline_state_update) {
        dim3 grid_upd(static_cast<unsigned int>(num_seqs), 8, 1);
        gdn_conv1d_state_update_varlen_cuda_kernel<<<grid_upd, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const __nv_bfloat16*>(cached_conv_state_ptr),
            restore_slot_ids_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            stride_qkvzba_row,
            stride_conv_slot,
            stride_cached_conv_slot,
            num_cached_slots);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_state_gather_cuda(
    const void* ssm_state_vk_ptr,
    const void* cached_ssm_state_vk_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* packed_init_ptr,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int num_seqs,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned int>(num_seqs), 64, 1);
    if (state_is_bf16) {
        gdn_ssm_state_gather_cuda_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ssm_state_vk_ptr),
            reinterpret_cast<const __nv_bfloat16*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(packed_init_ptr),
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    } else {
        gdn_ssm_state_gather_cuda_kernel<float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(ssm_state_vk_ptr),
            reinterpret_cast<const float*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<float*>(packed_init_ptr),
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_state_scatter_cuda(
    const void* packed_final_ptr,
    void* ssm_state_vk_ptr,
    const void* state_checkpoints_ptr,
    const int32_t* ckpt_cu_starts_ptr,
    void* cached_ssm_state_vk_ptr,
    const int32_t* save_slot_ids_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* req_slot_ids_ptr,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int checkpoint_every_n,
    int num_seqs,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned int>(num_seqs), 64, 1);
    if (state_is_bf16) {
        gdn_ssm_state_scatter_cuda_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(packed_final_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            reinterpret_cast<const __nv_bfloat16*>(state_checkpoints_ptr),
            ckpt_cu_starts_ptr,
            reinterpret_cast<__nv_bfloat16*>(cached_ssm_state_vk_ptr),
            save_slot_ids_ptr,
            query_start_loc_ptr,
            req_slot_ids_ptr,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots,
            checkpoint_every_n);
    } else {
        gdn_ssm_state_scatter_cuda_kernel<float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const float*>(packed_final_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            reinterpret_cast<const float*>(state_checkpoints_ptr),
            ckpt_cu_starts_ptr,
            reinterpret_cast<float*>(cached_ssm_state_vk_ptr),
            save_slot_ids_ptr,
            query_start_loc_ptr,
            req_slot_ids_ptr,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots,
            checkpoint_every_n);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_rmsnorm_gated_cuda(
    const void* raw_out_ptr,
    const void* qkvzba_ptr,
    const float* norm_w_ptr,
    void* gated_out_ptr,
    int64_t stride_qkvzba_row,
    int total_rows,
    float eps,
    int gate_mode,
    std::uintptr_t stream_handle) {
    if (total_rows <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    gdn_rmsnorm_gated_silu_cuda_kernel<<<static_cast<unsigned int>(total_rows), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        norm_w_ptr,
        reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
        stride_qkvzba_row,
        total_rows,
        eps,
        gate_mode);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_verify_mtp_vk_grouped_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* gated_out_ptr,
    void* cached_conv_state_ptr,
    void* cached_ssm_state_vk_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* save_slot_ids_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_group,
    int64_t stride_conv_slot,
    int64_t stride_ssm_group,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_conv_group,
    int64_t stride_cached_conv_slot,
    int64_t stride_cached_ssm_group,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int64_t stride_out_row,
    int dummy_slot,
    int n_groups,
    int num_cached_slots,
    int num_seqs,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0 || n_groups <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 grid(static_cast<unsigned int>(num_seqs), 16, static_cast<unsigned int>(n_groups));
    if (state_is_bf16) {
        gdn_verify_mtp_vk_cuda_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            norm_w_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(cached_conv_state_ptr),
            reinterpret_cast<__nv_bfloat16*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            save_slot_ids_ptr,
            stride_qkvzba_row,
            stride_conv_group,
            stride_conv_slot,
            stride_ssm_group,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_conv_group,
            stride_cached_conv_slot,
            stride_cached_ssm_group,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            stride_out_row,
            num_cached_slots,
            eps,
            gate_mode, dummy_slot);
    } else {
        gdn_verify_mtp_vk_cuda_kernel<float><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            norm_w_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(cached_conv_state_ptr),
            reinterpret_cast<float*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            save_slot_ids_ptr,
            stride_qkvzba_row,
            stride_conv_group,
            stride_conv_slot,
            stride_ssm_group,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_conv_group,
            stride_cached_conv_slot,
            stride_cached_ssm_group,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            stride_out_row,
            num_cached_slots,
            eps,
            gate_mode, dummy_slot);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_verify_mtp_vk_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* gated_out_ptr,
    void* cached_conv_state_ptr,
    void* cached_ssm_state_vk_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* save_slot_ids_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_conv_slot,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int num_seqs,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    launch_gdn_verify_mtp_vk_grouped_cuda(
        qkvzba_ptr,
        conv_state_ptr,
        conv_w_ptr,
        a_log_ptr,
        dt_bias_ptr,
        ssm_state_vk_ptr,
        norm_w_ptr,
        query_start_loc_ptr,
        positions_ptr,
        req_slot_ids_ptr,
        gated_out_ptr,
        cached_conv_state_ptr,
        cached_ssm_state_vk_ptr,
        restore_slot_ids_ptr,
        save_slot_ids_ptr,
        stride_qkvzba_row,
        0,
        stride_conv_slot,
        0,
        stride_ssm_slot,
        stride_ssm_head,
        0,
        stride_cached_conv_slot,
        0,
        stride_cached_ssm_slot,
        stride_cached_ssm_head,
        512,
        -1,
        1,
        num_cached_slots,
        num_seqs,
        eps,
        gate_mode,
        state_is_bf16,
        stream_handle);
}


void launch_moe_align_block_size_512_cuda(
    const int32_t* topk_ids,
    int32_t* sorted_pair_ids,
    int32_t* expert_ids_per_tile,
    int32_t* num_valid_tiles,
    int64_t num_pairs,
    int64_t max_padded_slots,
    std::uintptr_t stream_handle) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    moe_align_block_size_512_kernel<<<1, 512, 0, stream>>>(
        topk_ids,
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        num_pairs,
        max_padded_slots);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_decode_split_vk6_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    float* qk_norm_scratch_ptr,
    void* v_conv_scratch_ptr,
    void* raw_out_ptr,
    void* gated_out_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int num_rows,
    int num_active_rows,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_rows <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 g_pro(static_cast<unsigned int>(num_rows), 2, 1);
    gdn_decode_prologue_conv_qknorm_vk6_kernel<<<g_pro, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
        positions_ptr,
        req_slot_ids_ptr,
        qk_norm_scratch_ptr,
        reinterpret_cast<__nv_bfloat16*>(v_conv_scratch_ptr),
        stride_qkvzba_row,
        stride_conv_slot,
        num_active_rows);
    dim3 g_48(static_cast<unsigned int>(num_rows), 48, 1);
    if (state_is_bf16) {
        gdn_decode_48tile_vk6_kernel<__nv_bfloat16><<<g_48, 128, 0, stream>>>(
            qk_norm_scratch_ptr,
            reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
            stride_qkvzba_row,
            stride_ssm_slot,
            stride_ssm_head,
            num_active_rows);
    } else {
        gdn_decode_48tile_vk6_kernel<float><<<g_48, 128, 0, stream>>>(
            qk_norm_scratch_ptr,
            reinterpret_cast<const __nv_bfloat16*>(v_conv_scratch_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
            stride_qkvzba_row,
            stride_ssm_slot,
            stride_ssm_head,
            num_active_rows);
    }
    gdn_rmsnorm_gated_silu_vk6_cuda_kernel<<<static_cast<unsigned int>(num_rows), 192, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        norm_w_ptr,
        reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
        stride_qkvzba_row,
        num_active_rows,
        eps,
        gate_mode);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_prefill_vk6_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    void* ssm_state_vk_ptr,
    const float* norm_w_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* qkv_conv_scratch_ptr,
    float* qk_norm_scratch_ptr,
    void* raw_out_ptr,
    void* gated_out_ptr,
    void* cached_conv_state_ptr,
    void* cached_ssm_state_vk_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* save_slot_ids_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_conv_slot,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int total_rows,
    int num_seqs,
    float eps,
    int gate_mode,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (total_rows <= 0 || num_seqs <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 g_conv(static_cast<unsigned int>(num_seqs), 20, 1);
    gdn_conv1d_prefill_varlen_vk6_cuda_kernel<<<g_conv, 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
        query_start_loc_ptr,
        positions_ptr,
        req_slot_ids_ptr,
        reinterpret_cast<__nv_bfloat16*>(qkv_conv_scratch_ptr),
        reinterpret_cast<__nv_bfloat16*>(cached_conv_state_ptr),
        restore_slot_ids_ptr,
        save_slot_ids_ptr,
        stride_qkvzba_row,
        stride_conv_slot,
        stride_cached_conv_slot,
        num_cached_slots);
    dim3 g_qk(static_cast<unsigned int>(total_rows), 4, 1);
    gdn_qk_l2norm_rows_vk6_kernel<<<g_qk, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkv_conv_scratch_ptr),
        qk_norm_scratch_ptr,
        total_rows);
    dim3 g_rec(static_cast<unsigned int>(num_seqs), 48, 1);
    if (state_is_bf16) {
        gdn_prefill_recurrent_vk6_kernel<__nv_bfloat16><<<g_rec, 128, 0, stream>>>(
            qk_norm_scratch_ptr,
            reinterpret_cast<const __nv_bfloat16*>(qkv_conv_scratch_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
            reinterpret_cast<__nv_bfloat16*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            save_slot_ids_ptr,
            stride_qkvzba_row,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    } else {
        gdn_prefill_recurrent_vk6_kernel<float><<<g_rec, 128, 0, stream>>>(
            qk_norm_scratch_ptr,
            reinterpret_cast<const __nv_bfloat16*>(qkv_conv_scratch_ptr),
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            a_log_ptr,
            reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(raw_out_ptr),
            reinterpret_cast<float*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            save_slot_ids_ptr,
            stride_qkvzba_row,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    }
    gdn_rmsnorm_gated_silu_vk6_cuda_kernel<<<static_cast<unsigned int>(total_rows), 192, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        norm_w_ptr,
        reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
        stride_qkvzba_row,
        total_rows,
        eps,
        gate_mode);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_prefill_conv_prep_vk6_cuda(
    const void* qkvzba_ptr,
    void* conv_state_ptr,
    const void* conv_w_ptr,
    const float* a_log_ptr,
    const void* dt_bias_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* q_out_ptr,
    void* k_out_ptr,
    void* v_out_ptr,
    float* g_out_ptr,
    float* beta_out_ptr,
    void* cached_conv_state_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* save_slot_ids_ptr,
    int64_t stride_qkvzba_row,
    int64_t stride_conv_slot,
    int64_t stride_cached_conv_slot,
    int num_cached_slots,
    int num_seqs,
    int max_seq_len,
    float q_scale,
    int output_g_exp,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0 || max_seq_len <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const int n_chunks = (max_seq_len + 63) / 64;
    const int inline_update = (n_chunks == 1) ? 1 : 0;
    dim3 g_prep(static_cast<unsigned int>(num_seqs), static_cast<unsigned int>(n_chunks), 10);
    gdn_prefill_conv_prep_vk6_cuda_kernel<<<g_prep, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
        reinterpret_cast<const __nv_bfloat16*>(conv_w_ptr),
        a_log_ptr,
        reinterpret_cast<const __nv_bfloat16*>(dt_bias_ptr),
        query_start_loc_ptr,
        positions_ptr,
        req_slot_ids_ptr,
        reinterpret_cast<__nv_bfloat16*>(q_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(k_out_ptr),
        reinterpret_cast<__nv_bfloat16*>(v_out_ptr),
        g_out_ptr,
        beta_out_ptr,
        reinterpret_cast<__nv_bfloat16*>(cached_conv_state_ptr),
        restore_slot_ids_ptr,
        save_slot_ids_ptr,
        stride_qkvzba_row,
        stride_conv_slot,
        stride_cached_conv_slot,
        num_cached_slots,
        q_scale,
        output_g_exp,
        inline_update);
    if (!inline_update) {
        dim3 g_upd(static_cast<unsigned int>(num_seqs), 10, 1);
        gdn_conv1d_state_update_varlen_cuda_kernel<<<g_upd, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
            reinterpret_cast<__nv_bfloat16*>(conv_state_ptr),
            reinterpret_cast<const __nv_bfloat16*>(cached_conv_state_ptr),
            restore_slot_ids_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            stride_qkvzba_row,
            stride_conv_slot,
            stride_cached_conv_slot,
            num_cached_slots);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_state_gather_vk6_cuda(
    const void* ssm_state_vk_ptr,
    const void* cached_ssm_state_vk_ptr,
    const int32_t* restore_slot_ids_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* positions_ptr,
    const int32_t* req_slot_ids_ptr,
    void* packed_init_ptr,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int num_seqs,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 g(static_cast<unsigned int>(num_seqs), 96, 1);
    if (state_is_bf16) {
        gdn_ssm_state_gather_vk6_cuda_kernel<__nv_bfloat16><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ssm_state_vk_ptr),
            reinterpret_cast<const __nv_bfloat16*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<__nv_bfloat16*>(packed_init_ptr),
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    } else {
        gdn_ssm_state_gather_vk6_cuda_kernel<float><<<g, 256, 0, stream>>>(
            reinterpret_cast<const float*>(ssm_state_vk_ptr),
            reinterpret_cast<const float*>(cached_ssm_state_vk_ptr),
            restore_slot_ids_ptr,
            query_start_loc_ptr,
            positions_ptr,
            req_slot_ids_ptr,
            reinterpret_cast<float*>(packed_init_ptr),
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_ssm_state_scatter_vk6_cuda(
    const void* packed_final_ptr,
    void* ssm_state_vk_ptr,
    const void* state_checkpoints_ptr,
    const int32_t* ckpt_cu_starts_ptr,
    void* cached_ssm_state_vk_ptr,
    const int32_t* save_slot_ids_ptr,
    const int32_t* query_start_loc_ptr,
    const int32_t* req_slot_ids_ptr,
    int64_t stride_ssm_slot,
    int64_t stride_ssm_head,
    int64_t stride_cached_ssm_slot,
    int64_t stride_cached_ssm_head,
    int num_cached_slots,
    int num_seqs,
    int checkpoint_every_n,
    int state_is_bf16,
    std::uintptr_t stream_handle) {
    if (num_seqs <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    dim3 g(static_cast<unsigned int>(num_seqs), 96, 1);
    if (state_is_bf16) {
        gdn_ssm_state_scatter_vk6_cuda_kernel<__nv_bfloat16><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(packed_final_ptr),
            reinterpret_cast<__nv_bfloat16*>(ssm_state_vk_ptr),
            reinterpret_cast<const __nv_bfloat16*>(state_checkpoints_ptr),
            ckpt_cu_starts_ptr,
            reinterpret_cast<__nv_bfloat16*>(cached_ssm_state_vk_ptr),
            save_slot_ids_ptr,
            query_start_loc_ptr,
            req_slot_ids_ptr,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots,
            checkpoint_every_n);
    } else {
        gdn_ssm_state_scatter_vk6_cuda_kernel<float><<<g, 256, 0, stream>>>(
            reinterpret_cast<const float*>(packed_final_ptr),
            reinterpret_cast<float*>(ssm_state_vk_ptr),
            reinterpret_cast<const float*>(state_checkpoints_ptr),
            ckpt_cu_starts_ptr,
            reinterpret_cast<float*>(cached_ssm_state_vk_ptr),
            save_slot_ids_ptr,
            query_start_loc_ptr,
            req_slot_ids_ptr,
            stride_ssm_slot,
            stride_ssm_head,
            stride_cached_ssm_slot,
            stride_cached_ssm_head,
            num_cached_slots,
            checkpoint_every_n);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_gdn_rmsnorm_gated_vk6_cuda(
    const void* raw_out_ptr,
    const void* qkvzba_ptr,
    const float* norm_w_ptr,
    void* gated_out_ptr,
    int64_t stride_qkvzba_row,
    int total_rows,
    float eps,
    int gate_mode,
    std::uintptr_t stream_handle) {
    if (total_rows <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    gdn_rmsnorm_gated_silu_vk6_cuda_kernel<<<static_cast<unsigned int>(total_rows), 192, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(raw_out_ptr),
        reinterpret_cast<const __nv_bfloat16*>(qkvzba_ptr),
        norm_w_ptr,
        reinterpret_cast<__nv_bfloat16*>(gated_out_ptr),
        stride_qkvzba_row,
        total_rows,
        eps,
        gate_mode);
    XENGINE_CUDA_CHECK(cudaGetLastError());
}


// ---------------------------------------------------------------------------
// Fused SM120 CUDA Qwen4 4-Stream Hyper-Connection GEMV Kernels (`H=2560, LR=320`)
// Replaces 4-5 kernel launches (cuBLAS + splitKreduce + Triton) per HC mix with 2 fused launches.
// ---------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float dot8_bf16_u4(uint4 a_u4, uint4 b_u4) {
    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a_u4);
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 af = __bfloat1622float2(ap[j]);
        float2 bf = __bfloat1622float2(bp[j]);
        acc = fmaf(af.x, bf.x, acc);
        acc = fmaf(af.y, bf.y, acc);
    }
    return acc;
}

template <int MAX_M>
__global__ __launch_bounds__(256, 2) void qwen4_hc_down_silu_split_gemv_kernel(
    const uint4* __restrict__ h_norm,      // [M, 1280] uint4 (K = 10240 BF16)
    const uint4* __restrict__ w_down_inj,  // [N, 1280] uint4 (N = 320 or 324)
    __nv_bfloat16* __restrict__ low_out,   // [M, 320]
    __nv_bfloat16* __restrict__ inj_out,   // [M, 4] (optional)
    int64_t stride_hn_u4,
    int64_t stride_w_u4,
    int64_t stride_low,
    int64_t stride_inj,
    int M,
    int has_inject) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint4* w_row = w_down_inj + static_cast<int64_t>(n) * stride_w_u4;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc[m] = 0.0f;
    }

    // K_VECS = 1280 = 5 * 256 (exact, zero boundary checks)
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int col = tid + t * 256;
        const uint4 wv = w_row[col];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                acc[m] += dot8_bf16_u4(wv, h_norm[static_cast<int64_t>(m) * stride_hn_u4 + col]);
            }
        }
    }

    __shared__ float s_w[8][MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float ws = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                s_w[warp_id][m] = ws;
            }
        }
    }
    __syncthreads();

    if (tid < M) {
        float dot = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid]
                  + s_w[4][tid] + s_w[5][tid] + s_w[6][tid] + s_w[7][tid];
        if (n < 320) {
            const float scaled = __bfloat162float(__float2bfloat16_rn(dot * 0.25f));
            const float low = scaled / (1.0f + expf(-scaled));
            low_out[static_cast<int64_t>(tid) * stride_low + n] = __float2bfloat16_rn(low);
        } else if (has_inject && n < 324) {
            inj_out[static_cast<int64_t>(tid) * stride_inj + (n - 320)] = __float2bfloat16_rn(dot);
        }
    }
}

template <int MAX_M>
__global__ __launch_bounds__(256, 2) void qwen4_hc_up_gate_mean_gemv_kernel(
    const uint4* __restrict__ low_u4,        // [M, 40] uint4 (LR = 320 BF16)
    const uint4* __restrict__ w_up_u4,       // [10240, 40] uint4
    const __nv_bfloat16* __restrict__ h_norm,// [M, 10240]
    __nv_bfloat16* __restrict__ mixed_out,   // [M, 2560]
    int64_t stride_low_u4,
    int64_t stride_w_u4,
    int64_t stride_hn,
    int64_t stride_out,
    int M) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col = blockIdx.x * 8 + warp_id;  // 0..2559

    __shared__ uint4 s_low[MAX_M][40];
    const int total_low_u4 = M * 40;
    for (int i = tid; i < total_low_u4; i += 256) {
        const int m = i / 40;
        const int c = i - m * 40;
        s_low[m][c] = low_u4[static_cast<int64_t>(m) * stride_low_u4 + c];
    }
    __syncthreads();

    float acc_out[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc_out[m] = 0.0f;
    }

    #pragma unroll
    for (int br = 0; br < 4; ++br) {
        const int r_w = br * 2560 + col;
        const uint4* w_row = w_up_u4 + static_cast<int64_t>(r_w) * stride_w_u4;
        const uint4 w0 = w_row[lane];
        uint4 w1;
        if (lane < 8) {
            w1 = w_row[32 + lane];
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float u = dot8_bf16_u4(w0, s_low[m][lane]);
                if (lane < 8) {
                    u += dot8_bf16_u4(w1, s_low[m][32 + lane]);
                }
                u = warp_reduce_sum(u);
                if (lane == 0) {
                    const float gate = __bfloat162float(__float2bfloat16_rn(1.0f / (1.0f + expf(-u))));
                    const float h = __bfloat162float(h_norm[static_cast<int64_t>(m) * stride_hn + r_w]);
                    const float prod = __bfloat162float(__float2bfloat16_rn(gate * h));
                    acc_out[m] += prod;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                mixed_out[static_cast<int64_t>(m) * stride_out + col] =
                    __float2bfloat16_rn(acc_out[m] * 0.25f);
            }
        }
    }
}

}  // namespace

void launch_qwen4_hc_down_silu_split_gemv_cuda(
    const void* h_norm_ptr,
    const void* w_down_inj_ptr,
    void* low_out_ptr,
    void* inj_out_ptr,
    int64_t stride_hn,
    int64_t stride_w,
    int64_t stride_low,
    int64_t stride_inj,
    int M,
    int N,
    int has_inject,
    std::uintptr_t stream_handle) {
    if (M <= 0 || N <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const uint4* hn = reinterpret_cast<const uint4*>(h_norm_ptr);
    const uint4* w = reinterpret_cast<const uint4*>(w_down_inj_ptr);
    __nv_bfloat16* lo = reinterpret_cast<__nv_bfloat16*>(low_out_ptr);
    __nv_bfloat16* io = reinterpret_cast<__nv_bfloat16*>(inj_out_ptr);
    const int64_t s_hn = stride_hn / 8;
    const int64_t s_w = stride_w / 8;
    if (M == 1) {
        qwen4_hc_down_silu_split_gemv_kernel<1><<<static_cast<unsigned int>(N), 256, 0, stream>>>(
            hn, w, lo, io, s_hn, s_w, stride_low, stride_inj, M, has_inject);
    } else if (M <= 2) {
        qwen4_hc_down_silu_split_gemv_kernel<2><<<static_cast<unsigned int>(N), 256, 0, stream>>>(
            hn, w, lo, io, s_hn, s_w, stride_low, stride_inj, M, has_inject);
    } else if (M <= 4) {
        qwen4_hc_down_silu_split_gemv_kernel<4><<<static_cast<unsigned int>(N), 256, 0, stream>>>(
            hn, w, lo, io, s_hn, s_w, stride_low, stride_inj, M, has_inject);
    } else {
        qwen4_hc_down_silu_split_gemv_kernel<8><<<static_cast<unsigned int>(N), 256, 0, stream>>>(
            hn, w, lo, io, s_hn, s_w, stride_low, stride_inj, M, has_inject);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}

void launch_qwen4_hc_up_gate_mean_gemv_cuda(
    const void* low_ptr,
    const void* w_up_ptr,
    const void* h_norm_ptr,
    void* mixed_out_ptr,
    int64_t stride_low,
    int64_t stride_w,
    int64_t stride_hn,
    int64_t stride_out,
    int M,
    std::uintptr_t stream_handle) {
    if (M <= 0) {
        return;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
    const uint4* lo = reinterpret_cast<const uint4*>(low_ptr);
    const uint4* wu = reinterpret_cast<const uint4*>(w_up_ptr);
    const __nv_bfloat16* hn = reinterpret_cast<const __nv_bfloat16*>(h_norm_ptr);
    __nv_bfloat16* mo = reinterpret_cast<__nv_bfloat16*>(mixed_out_ptr);
    const int64_t s_lo = stride_low / 8;
    const int64_t s_w = stride_w / 8;
    if (M == 1) {
        qwen4_hc_up_gate_mean_gemv_kernel<1><<<320, 256, 0, stream>>>(
            lo, wu, hn, mo, s_lo, s_w, stride_hn, stride_out, M);
    } else if (M <= 2) {
        qwen4_hc_up_gate_mean_gemv_kernel<2><<<320, 256, 0, stream>>>(
            lo, wu, hn, mo, s_lo, s_w, stride_hn, stride_out, M);
    } else if (M <= 4) {
        qwen4_hc_up_gate_mean_gemv_kernel<4><<<320, 256, 0, stream>>>(
            lo, wu, hn, mo, s_lo, s_w, stride_hn, stride_out, M);
    } else {
        qwen4_hc_up_gate_mean_gemv_kernel<8><<<320, 256, 0, stream>>>(
            lo, wu, hn, mo, s_lo, s_w, stride_hn, stride_out, M);
    }
    XENGINE_CUDA_CHECK(cudaGetLastError());
}
