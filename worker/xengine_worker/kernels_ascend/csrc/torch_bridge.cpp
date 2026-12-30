// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Pure C-ABI host bridge for xengine Ascend 910C custom Ascend C (__aicore__) kernels.
// Using an extern "C" ABI eliminates C++ stdlib/PyTorch ABI coupling (works across
// GCC 7.3+ / bisheng and PyTorch 2.6-2.9+) while passing torch.npu.current_stream().npu_stream
// directly into ACLRT_LAUNCH_KERNEL for full NPUGraph capture compatibility.

#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include "acl/acl.h"

#include "aclrtlaunch_dsv41_sparse_mla_fwd.h"
#include "aclrtlaunch_dsv41_sparse_mla_splitk.h"
#include "aclrtlaunch_dsv41_sparse_mla_splitk_reduce.h"
#include "aclrtlaunch_dsv41_mhc_post_add.h"
#include "aclrtlaunch_dsv41_mhc_pre_rmsnorm.h"
#include "aclrtlaunch_dsv41_mhc_post_pre_rmsnorm.h"
#include "aclrtlaunch_dsv41_rope_inplace.h"
#include "aclrtlaunch_dsv41_mla_sink_inv_rope.h"
#include "aclrtlaunch_dsv41_mhc_sinkhorn.h"
#include "aclrtlaunch_dsv41_mhc_sinkhorn_bf16_rstd.h"
#include "aclrtlaunch_dsv41_mxfp4_gather_dequant.h"
#include "aclrtlaunch_dsv41_qkv_norm_rope_scatter.h"
#include "aclrtlaunch_dsv41_kv_norm_rope_scatter.h"
#include "aclrtlaunch_dsv41_comp_cr2_pool_norm_rope_scatter.h"
#include "aclrtlaunch_dsv41_mhc_gemv_bf16_f32.h"
#include "aclrtlaunch_dsv41_router_topk_bf16.h"
#include "aclrtlaunch_dsv41_cube_w8a8_gmm.h"
#include "aclrtlaunch_dsv41_cube_moe_quant_pack_meta.h"
#include "aclrtlaunch_dsv41_cube_moe_route_scan.h"
#include "aclrtlaunch_dsv41_cube_moe_route_assign.h"
#include "aclrtlaunch_dsv41_cube_moe_route_scatter.h"
#include "aclrtlaunch_dsv41_cube_moe_gather_a_zz.h"
#include "aclrtlaunch_dsv41_cube_moe_swiglu_quant_a2_zz.h"
#include "aclrtlaunch_dsv41_cube_moe_dequant_reduce.h"
#include "aclrtlaunch_dsv41_hccs_p2p_allgather.h"
#include "aclrtlaunch_dsv41_hccs_p2p_reducescatter_bf16.h"
#include "aclrtlaunch_dsv41_hccs_p2p_allreduce_bf16.h"
#include "aclrtlaunch_dsv41_hccs_p2p_allgather_mc.h"
#include "aclrtlaunch_dsv41_hccs_p2p_reducescatter_bf16_mc.h"
#include "aclrtlaunch_dsv41_hccs_p2p_allgather_qx_sx.h"
#include "aclrtlaunch_dsv41_mix_w8a8_moe.h"
#include "aclrtlaunch_dsv41_mix_w4a8_moe.h"
#include "aclrtlaunch_dsv41_swa_mla_kv_gather.h"
#include "aclrtlaunch_dsv41_bf16_top2_pack.h"
#include "aclrtlaunch_dsv41_mhc_gemv_sinkhorn.h"
#include "aclrtlaunch_dsv41_mhc_gemv_part.h"
#include "aclrtlaunch_dsv41_mhc_gemv_sinkhorn_finalize.h"
#include "aclrtlaunch_dsv41_mla_sink_inv_rope_quant.h"
#include "aclrtlaunch_dsv41_inv_rope_quant.h"
#include "aclrtlaunch_dsv41_swiglu_quant_router_topk.h"
#include "aclrtlaunch_dsv41_bf16_add_top1_pack.h"
#include "aclrtlaunch_dsv41_attn_sink_softmax_bf16.h"
#include "aclrtlaunch_dsv41_mix_seq_shared_mla.h"
#include "aclrtlaunch_dsv41_mix_sparse_prefill_mla.h"
#include "aclrtlaunch_dsv41_indexer_relu_wsum_bf16.h"
#include "aclrtlaunch_dsv41_indexer_topk_slots_f32.h"
#include "aclrtlaunch_dsv41_tp_top1_reduce.h"
#include "aclrtlaunch_dsv41_tp_top2_reduce.h"
#include "aclrtlaunch_dsv41_engram_lookup_dequant.h"
#include "aclrtlaunch_dsv41_engram_gated_residual.h"
#include "aclrtlaunch_qwen4_grouped_gemma_rmsnorm.h"
#include "aclrtlaunch_qwen4_grouped_gemma_rmsnorm_prefill.h"
#include "aclrtlaunch_qwen4_ungrouped_gemma_rmsnorm.h"
#include "aclrtlaunch_qwen4_hc_down_act.h"
#include "aclrtlaunch_qwen4_hc_down_act_prefill.h"
#include "aclrtlaunch_qwen4_hc_up_mix_mean.h"
#include "aclrtlaunch_qwen4_hc_up_mix_mean_prefill.h"
#include "aclrtlaunch_qwen4_hc_combine_and_rmsnorm.h"
#include "aclrtlaunch_qwen4_hc_combine_and_rmsnorm_prefill.h"
#include "aclrtlaunch_qwen4_ple_hist_advance.h"
#include "aclrtlaunch_qwen4_ple_hist_advance_prefill_fwd.h"
#include "aclrtlaunch_qwen4_ple_hist_advance_prefill_state.h"
#include "aclrtlaunch_qwen4_ple_ngram_gather.h"
#include "aclrtlaunch_qwen4_ple_signed_sqrt_gate_norm.h"
#include "aclrtlaunch_qwen4_ple_dilated_conv1d_add.h"
#include "aclrtlaunch_qwen4_ple_dilated_conv1d_add_prefill_fwd.h"
#include "aclrtlaunch_qwen4_ple_dilated_conv1d_add_prefill_state.h"
#include "aclrtlaunch_qwen4_gdn_conv1d.h"
#include "aclrtlaunch_qwen4_gdn_conv1d_prefill_fwd.h"
#include "aclrtlaunch_qwen4_gdn_conv1d_prefill_state.h"
#include "aclrtlaunch_qwen4_gdn_delta_recurrence_gated_norm.h"
#include "aclrtlaunch_qwen4_gdn_delta_recurrence_splitv_gated_norm.h"
#include "aclrtlaunch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm.h"
#include "aclrtlaunch_qwen4_gdn_prefill_prep.h"
#include "aclrtlaunch_qwen4_gdn_wy_pack.h"
#include "aclrtlaunch_qwen4_gdn_wy_pack_from_conv.h"
#include "aclrtlaunch_qwen4_gdn_wy_neg_add_diag.h"
#include "aclrtlaunch_qwen4_gdn_wy128_prep_schur.h"
#include "aclrtlaunch_qwen4_gdn_wy128_schur_wu_cube.h"
#include "aclrtlaunch_qwen4_gdn_wy128_mb_blk_reduce_cube.h"
#include "aclrtlaunch_qwen4_gdn_wy128_blk_scan_cube.h"
#include "aclrtlaunch_qwen4_gdn_wy128_prop_vny_cube.h"
#include "aclrtlaunch_qwen4_gdn_wy_pack_2x2_tril.h"
#include "aclrtlaunch_qwen4_gdn_wy_unpack_add.h"
#include "aclrtlaunch_qwen4_gdn_wy_unpack_add_rmsnorm_gated.h"
#include "aclrtlaunch_qwen4_gdn_rmsnorm_gated.h"
#include "aclrtlaunch_qwen4_qsa_qkv_norm_rope_scatter.h"
#include "aclrtlaunch_qwen4_qsa_qkv_norm_rope_scatter_prefill.h"
#include "aclrtlaunch_qwen4_qsa_idx_k_compress.h"
#include "aclrtlaunch_qwen4_qsa_idx_k_compress_prefill_fwd.h"
#include "aclrtlaunch_qwen4_qsa_idx_k_compress_prefill_tail.h"
#include "aclrtlaunch_qwen4_qsa_idx_score.h"
#include "aclrtlaunch_qwen4_qsa_tile_mean_idx_q.h"
#include "aclrtlaunch_qwen4_qsa_cube_idx_score_epilogue.h"
#include "aclrtlaunch_qwen4_qsa_sort_int32_rows.h"
#include "aclrtlaunch_qwen4_qsa_gather_sparse_kv.h"
#include "aclrtlaunch_qwen4_qsa_paged_gqa_fwd.h"
#include "aclrtlaunch_qwen4_qsa_paged_gqa_splitk.h"
#include "aclrtlaunch_qwen4_qsa_paged_gqa_splitk_reduce.h"
#include "aclrtlaunch_qwen4_qsa_sigmoid_gate_mul.h"
#include "aclrtlaunch_qwen4_router_softmax_topk8_shared.h"
#include "aclrtlaunch_qwen4_router_softmax_topk8_shared_prefill.h"
#include "aclrtlaunch_qwen4_batch_rollback_states.h"
#include "aclrtlaunch_qwen4_mtp_fuse_streams.h"
#include "aclrtlaunch_qwen4_mtp_idx_k_tail_copy.h"
#include "aclrtlaunch_qwen4_stage_verify_rollback_mtp.h"
#include "aclrtlaunch_qwen4_unpack_step_inputs.h"
#include "aclrtlaunch_qwen4_stage_prefill_mtp.h"
#include "aclrtlaunch_qwen4_pack_step_outputs.h"
#include "aclrtlaunch_qwen4_moe_unpermute_add_shared.h"
#include "aclrtlaunch_qwen4_qsa_gather_contig_kv.h"
#include "aclrtlaunch_qwen4_mix_w8a8_moe.h"
#include "aclrtlaunch_qwen4_mix_w8a8_moe_prefill.h"
#include "aclrtlaunch_qwen4_p2p_ar_hc_combine_rmsnorm.h"
#include "aclrtlaunch_qwen4_p2p_rs_hc_combine_rmsnorm_mc.h"
#include "aclrtlaunch_dsv41_rmsnorm_bf16.h"
#include "aclrtlaunch_dsv41_swiglu_limited_bf16.h"
#include "aclrtlaunch_dsv41_dynamic_quant_i8.h"
#include "aclrtlaunch_dsv41_cube_bf16_gemm.h"
#include "aclrtlaunch_dsv41_mix_w8a8_gemm.h"

namespace {

// Match c10_npu::NPUStream Itanium/aarch64 ABI (uint64_t c10::Stream + user-declared destructor
// causing indirect return via x8 on aarch64).
struct XengineNpuStreamAbi {
    uint64_t stream_;
    ~XengineNpuStreamAbi() {}
};

struct XengineTorchNpuTaskQ {
    using RunOpApiV2Fn = void (*)(const std::string&, const std::function<int()>&, bool);
    using GetCurStreamFn = XengineNpuStreamAbi (*)(int8_t);
    using StreamNoWaitFn = void* (*)(const XengineNpuStreamAbi*, bool);

    RunOpApiV2Fn run_v2 = nullptr;
    GetCurStreamFn get_cur = nullptr;
    StreamNoWaitFn stream_nowait = nullptr;
    std::atomic<bool> ready{false};
    std::mutex init_mu;

    bool ensure_ready() {
        if (ready.load(std::memory_order_acquire)) {
            return true;
        }
        std::lock_guard<std::mutex> lk(init_mu);
        if (ready.load(std::memory_order_relaxed)) {
            return true;
        }
        void* handle = dlopen("libtorch_npu.so", RTLD_NOLOAD | RTLD_LAZY);
        if (!handle) {
            handle = RTLD_DEFAULT;
        }
        auto r2 = reinterpret_cast<RunOpApiV2Fn>(dlsym(
            handle,
            "_ZN6at_npu6native9OpCommand10RunOpApiV2ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt8functionIFivEEb"));
        auto gc = reinterpret_cast<GetCurStreamFn>(
            dlsym(handle, "_ZN7c10_npu19getCurrentNPUStreamEa"));
        auto sn = reinterpret_cast<StreamNoWaitFn>(
            dlsym(handle, "_ZNK7c10_npu9NPUStream6streamEb"));
        if (r2 != nullptr && gc != nullptr && sn != nullptr) {
            run_v2 = r2;
            get_cur = gc;
            stream_nowait = sn;
            ready.store(true, std::memory_order_release);
            return true;
        }
        return false;
    }
};

static inline XengineTorchNpuTaskQ& xengine_torch_npu_taskq() {
    static XengineTorchNpuTaskQ kTq;
    return kTq;
}

template <typename Fn>
static inline void xengine_dispatch_async_impl(const std::string& op_name, Fn&& fn) {
    auto& tq = xengine_torch_npu_taskq();
    if (tq.ensure_ready()) {
        XengineNpuStreamAbi ns = tq.get_cur(-1);
        aclrtStream s = reinterpret_cast<aclrtStream>(tq.stream_nowait(&ns, false));
        tq.run_v2(
            op_name,
            [fn = std::forward<Fn>(fn), s]() -> int {
                fn(s);
                return 0;
            },
            false);
        return;
    }
    fn(nullptr);
}

}  // namespace

#define XENGINE_DISPATCH_STREAM(stream_ptr, op_name_lit, lambda_body)          \
    do {                                                                        \
        if ((stream_ptr) != nullptr) {                                          \
            (lambda_body)(reinterpret_cast<aclrtStream>(stream_ptr));           \
        } else {                                                                \
            static const std::string _xe_op_name(op_name_lit);                  \
            xengine_dispatch_async_impl(_xe_op_name, (lambda_body));            \
        }                                                                       \
    } while (0)

extern "C" {

static int32_t g_max_aiv_cores = 40;

int32_t xengine_has_torch_npu_async_taskq(void)
{
    return xengine_torch_npu_taskq().ensure_ready() ? 1 : 0;
}

void xengine_set_max_aiv_cores(int32_t num_cores)
{
    if (num_cores > 0 && num_cores <= 256) {
        g_max_aiv_cores = num_cores;
    }
}

static inline uint32_t xengine_clamp_block_dim(int64_t total)
{
    int64_t cap = static_cast<int64_t>(g_max_aiv_cores);
    return static_cast<uint32_t>(total < cap ? total : cap);
}

void xengine_launch_sparse_mla_fwd(
    void* q,
    void* kv_arena,
    void* attn_sink,
    void* topk_idxs,
    void* out,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_topk,
    float sm_scale,
    void* stream)
{
    if (num_rows <= 0 || Hq <= 0 || max_topk <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_sparse_mla_fwd)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        q,
        kv_arena,
        attn_sink,
        topk_idxs,
        out,
        num_rows,
        Hq,
        max_topk,
        sm_scale);
}

void xengine_launch_sparse_mla_splitk(
    void* q,
    void* kv_arena,
    void* attn_sink,
    void* topk_idxs,
    void* part_o,
    void* part_m,
    void* part_l,
    void* out,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_topk,
    int32_t num_splits,
    float sm_scale,
    void* stream)
{
    if (num_rows <= 0 || Hq <= 0 || max_topk <= 0 || num_splits <= 0) {
        return;
    }
    aclrtStream s = reinterpret_cast<aclrtStream>(stream);
    ACLRT_LAUNCH_KERNEL(dsv41_sparse_mla_splitk)(
        static_cast<uint32_t>(num_rows * num_splits),
        s,
        q,
        kv_arena,
        topk_idxs,
        part_o,
        part_m,
        part_l,
        num_rows,
        Hq,
        max_topk,
        num_splits,
        sm_scale);
    ACLRT_LAUNCH_KERNEL(dsv41_sparse_mla_splitk_reduce)(
        static_cast<uint32_t>(num_rows * Hq),
        s,
        part_o,
        part_m,
        part_l,
        attn_sink,
        out,
        num_rows,
        Hq,
        num_splits);
}

void xengine_launch_mhc_post_add(
    void* sub_out,
    void* h_in,
    void* post_mix,
    void* comb_mix,
    void* h_out,
    int32_t num_rows,
    int32_t hidden_size,
    void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) {
        return;
    }
    int32_t chunks = (hidden_size + 1279) / 1280;
    int32_t total = num_rows * chunks;
    uint32_t block_dim = xengine_clamp_block_dim(total);
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_post_add)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        sub_out,
        h_in,
        post_mix,
        comb_mix,
        h_out,
        num_rows,
        hidden_size);
}

void xengine_launch_mhc_pre_rmsnorm(
    void* h_in,
    void* pre_mix,
    void* norm_weight,
    void* out,
    void* rstd_out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_pre_rmsnorm)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        h_in,
        pre_mix,
        norm_weight,
        out,
        rstd_out,
        num_rows,
        hidden_size,
        eps);
}

void xengine_launch_mhc_post_pre_rmsnorm_v2(
    void* sub_out,
    void* sub2_out,
    void* h_in,
    void* post_mix,
    void* comb_mix,
    void* pre_mix,
    void* norm_weight,
    void* h_out,
    void* norm_out,
    void* rstd_out,
    void* ws,
    void* qx_out,
    void* sx_out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) {
        return;
    }
    int32_t splits = 1;
    if (ws != nullptr && hidden_size >= 512) {
        const int32_t cands[3] = {8, 4, 2};
        for (int32_t i = 0; i < 3; ++i) {
            int32_t sp = cands[i];
            int32_t d_part = hidden_size / sp;
            if ((hidden_size % sp) == 0 && (d_part % 64) == 0 && d_part <= 2560
                && (d_part <= 1280 || (d_part % 1280) == 0)
                && num_rows * sp <= g_max_aiv_cores) {
                splits = sp;
                break;
            }
        }
    }
    uint32_t block_dim = (splits > 1)
        ? static_cast<uint32_t>(num_rows * splits)
        : xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_post_pre_rmsnorm)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        sub_out,
        sub2_out,
        h_in,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        h_out,
        norm_out,
        rstd_out,
        ws,
        qx_out,
        sx_out,
        num_rows,
        hidden_size,
        splits,
        eps);
}

void xengine_launch_mhc_post_pre_rmsnorm(
    void* sub_out,
    void* h_in,
    void* post_mix,
    void* comb_mix,
    void* pre_mix,
    void* norm_weight,
    void* h_out,
    void* norm_out,
    void* rstd_out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    void* stream)
{
    xengine_launch_mhc_post_pre_rmsnorm_v2(
        sub_out,
        nullptr,
        h_in,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        h_out,
        norm_out,
        rstd_out,
        nullptr,
        nullptr,
        nullptr,
        num_rows,
        hidden_size,
        eps,
        stream);
}

void xengine_launch_rope_inplace(
    void* x,
    void* cos_sin,
    void* positions,
    int32_t num_rows,
    int32_t H,
    int32_t D,
    int32_t inverse,
    void* stream)
{
    if (num_rows <= 0 || H <= 0 || D < 64) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * H);
    ACLRT_LAUNCH_KERNEL(dsv41_rope_inplace)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x,
        cos_sin,
        positions,
        num_rows,
        H,
        D,
        inverse);
}

void xengine_launch_mla_sink_inv_rope(
    void* ao,
    void* lse,
    void* sink,
    void* has_any,
    void* cos_sin,
    void* positions,
    void* out,
    int32_t num_rows,
    int32_t H,
    int32_t W,
    void* stream)
{
    if (num_rows <= 0 || H <= 0 || W <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * H);
    ACLRT_LAUNCH_KERNEL(dsv41_mla_sink_inv_rope)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        ao,
        lse,
        sink,
        has_any,
        cos_sin,
        positions,
        out,
        num_rows,
        H,
        W);
}

void xengine_launch_mla_sink_inv_rope_quant(
    void* ao,
    void* lse,
    void* sink,
    void* has_any,
    void* cos_sin,
    void* positions,
    void* out_i8,
    void* out_sc,
    int32_t num_rows,
    int32_t H,
    int32_t W,
    int32_t heads_per_group,
    int32_t out_row_stride,
    void* stream)
{
    if (num_rows <= 0 || H <= 0 || W <= 0 || heads_per_group <= 0 || heads_per_group > 8
        || (H % heads_per_group) != 0) {
        return;
    }
    int32_t n_groups = H / heads_per_group;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_groups);
    ACLRT_LAUNCH_KERNEL(dsv41_mla_sink_inv_rope_quant)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        ao,
        lse,
        sink,
        has_any,
        cos_sin,
        positions,
        out_i8,
        out_sc,
        num_rows,
        H,
        W,
        heads_per_group,
        out_row_stride);
}

void xengine_launch_inv_rope_quant(
    void* x,
    void* cos_sin,
    void* positions,
    void* out_i8,
    void* out_sc,
    int32_t num_rows,
    int32_t H,
    int32_t heads_per_group,
    int32_t out_row_stride,
    void* stream)
{
    if (num_rows <= 0 || H <= 0 || heads_per_group <= 0 || heads_per_group > 8
        || (H % heads_per_group) != 0) {
        return;
    }
    int32_t n_groups = H / heads_per_group;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_groups);
    ACLRT_LAUNCH_KERNEL(dsv41_inv_rope_quant)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x,
        cos_sin,
        positions,
        out_i8,
        out_sc,
        num_rows,
        H,
        heads_per_group,
        out_row_stride);
}

void xengine_launch_mhc_sinkhorn(
    void* proj,
    void* scale,
    void* base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    int32_t num_rows,
    int32_t sinkhorn_iters,
    float hc_eps,
    void* stream)
{
    if (num_rows <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_sinkhorn)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        proj,
        scale,
        base,
        pre_out,
        post_out,
        comb_out,
        num_rows,
        sinkhorn_iters,
        hc_eps);
}

void xengine_launch_mhc_sinkhorn_bf16_rstd(
    void* proj_bf16,
    void* rstd,
    void* scale,
    void* base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    int32_t num_rows,
    int32_t sinkhorn_iters,
    float hc_eps,
    void* stream)
{
    if (num_rows <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_sinkhorn_bf16_rstd)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        proj_bf16,
        rstd,
        scale,
        base,
        pre_out,
        post_out,
        comb_out,
        num_rows,
        sinkhorn_iters,
        hc_eps);
}

void xengine_launch_mxfp4_gather_dequant(
    void* packed,
    void* scale,
    void* expert_ids,
    void* out,
    int32_t num_sel,
    int32_t rows_per_exp,
    int32_t K,
    void* stream)
{
    if (num_sel <= 0 || rows_per_exp <= 0 || K <= 0) {
        return;
    }
    int64_t total_rows = static_cast<int64_t>(num_sel) * rows_per_exp;
    uint32_t block_dim = xengine_clamp_block_dim(total_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_mxfp4_gather_dequant)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        packed,
        scale,
        expert_ids,
        out,
        num_sel,
        rows_per_exp,
        K);
}

void xengine_launch_qkv_norm_rope_scatter_v2(
    void* qkv_in,
    void* q_norm_w,
    void* kv_norm_w,
    void* cos_sin,
    void* positions,
    void* swa_slots,
    void* qr_out,
    void* kv_arena,
    void* qr_i8,
    void* qr_sc,
    int32_t num_rows,
    int32_t q_dim,
    int32_t kv_dim,
    int64_t layer_swa_base,
    float eps,
    void* stream)
{
    if (num_rows <= 0 || q_dim <= 0 || kv_dim < 64) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_qkv_norm_rope_scatter)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        qkv_in,
        q_norm_w,
        kv_norm_w,
        cos_sin,
        positions,
        swa_slots,
        qr_out,
        kv_arena,
        qr_i8,
        qr_sc,
        num_rows,
        q_dim,
        kv_dim,
        layer_swa_base,
        eps);
}

void xengine_launch_qkv_norm_rope_scatter(
    void* qkv_in,
    void* q_norm_w,
    void* kv_norm_w,
    void* cos_sin,
    void* positions,
    void* swa_slots,
    void* qr_out,
    void* kv_arena,
    int32_t num_rows,
    int32_t q_dim,
    int32_t kv_dim,
    int64_t layer_swa_base,
    float eps,
    void* stream)
{
    xengine_launch_qkv_norm_rope_scatter_v2(
        qkv_in,
        q_norm_w,
        kv_norm_w,
        cos_sin,
        positions,
        swa_slots,
        qr_out,
        kv_arena,
        nullptr,
        nullptr,
        num_rows,
        q_dim,
        kv_dim,
        layer_swa_base,
        eps,
        stream);
}

void xengine_launch_kv_norm_rope_scatter(
    void* x,
    void* norm_w,
    void* cos_sin,
    void* positions,
    void* slots,
    void* arena,
    int32_t num_rows,
    int32_t D,
    int64_t arena_base,
    float eps,
    void* stream)
{
    if (num_rows <= 0 || D < 64) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_kv_norm_rope_scatter)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x,
        norm_w,
        cos_sin,
        positions,
        slots,
        arena,
        num_rows,
        D,
        arena_base,
        eps);
}

void xengine_launch_comp_cr2_pool_norm_rope_scatter(
    void* c_both,
    void* state,
    void* norm_w,
    void* cos_sin,
    void* group_pos,
    void* mla_slots,
    void* c_slots,
    void* ring_idx,
    void* even_cs,
    void* rel_pos,
    void* latent_unrot_out,
    void* kv_arena,
    int32_t num_rows,
    int32_t sc_dim,
    int64_t mla_arena_base,
    float eps,
    void* stream)
{
    if (num_rows <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_comp_cr2_pool_norm_rope_scatter)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        c_both,
        state,
        norm_w,
        cos_sin,
        group_pos,
        mla_slots,
        c_slots,
        ring_idx,
        even_cs,
        rel_pos,
        latent_unrot_out,
        kv_arena,
        num_rows,
        sc_dim,
        mla_arena_base,
        eps);
}

void xengine_launch_mhc_gemv_bf16_f32(
    void* x,
    void* w,
    void* rstd,
    void* out,
    int32_t M,
    int32_t K,
    int32_t N,
    void* stream)
{
    if (M <= 0 || K <= 0 || N <= 0) {
        return;
    }
    int32_t num_m_tiles = (M + 3) / 4;
    uint32_t block_dim = xengine_clamp_block_dim(num_m_tiles * N);
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_gemv_bf16_f32)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x,
        w,
        rstd,
        out,
        M,
        K,
        N);
}

void xengine_launch_router_topk_bf16(
    void* logits,
    void* bias,
    void* topk_w,
    void* topk_ids,
    int32_t num_rows,
    int32_t E,
    int32_t top_k,
    float route_scale,
    void* stream)
{
    if (num_rows <= 0 || E <= 0 || top_k <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    ACLRT_LAUNCH_KERNEL(dsv41_router_topk_bf16)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        logits,
        bias,
        topk_w,
        topk_ids,
        num_rows,
        E,
        top_k,
        route_scale);
}

void xengine_launch_cube_w8a8_gmm(
    void* a_zz,
    void* b_nz,
    void* slot_eid,
    void* num_active,
    void* c_i32,
    int32_t N,
    int32_t K,
    void* stream)
{
    if (N <= 0 || K <= 0) {
        return;
    }
    // 20 AICore Cube cores on Ascend 910C (g_max_aiv_cores / 2).
    uint32_t block_dim = static_cast<uint32_t>(g_max_aiv_cores >= 2 ? (g_max_aiv_cores / 2) : 20);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_w8a8_gmm)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        a_zz,
        b_nz,
        slot_eid,
        num_active,
        c_i32,
        N,
        K);
}

void xengine_launch_cube_moe_quant_pack_meta(
    void* x_bf16,
    void* topk_ids,
    void* topk_w,
    void* x_packed_i8,
    int32_t M,
    int32_t H,
    int32_t top_k,
    void* stream)
{
    if (M <= 0 || H <= 0 || top_k <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(M);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_quant_pack_meta)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x_bf16,
        topk_ids,
        topk_w,
        x_packed_i8,
        M,
        H,
        top_k);
}

void xengine_launch_cube_moe_route_plan(
    void* x_ag_packed_i8,
    void* slot_eid,
    void* slot_count,
    void* slot_tok_idx,
    void* slot_x_sc,
    void* tok_slot_map,
    void* num_active,
    void* route_ws,
    int32_t T_all,
    int32_t H,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    void* stream)
{
    if (T_all <= 0 || H <= 0 || E_loc <= 0 || top_k <= 0 || max_slots <= 0) {
        return;
    }
    aclrtStream s = reinterpret_cast<aclrtStream>(stream);
    uint32_t bd = xengine_clamp_block_dim(E_loc);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_route_scan)(
        bd,
        s,
        x_ag_packed_i8,
        tok_slot_map,
        route_ws,
        T_all,
        H,
        e_lo,
        E_loc,
        top_k);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_route_assign)(
        1,
        s,
        route_ws,
        slot_eid,
        slot_count,
        num_active,
        E_loc,
        max_slots);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_route_scatter)(
        bd,
        s,
        route_ws,
        slot_tok_idx,
        slot_x_sc,
        tok_slot_map,
        E_loc);
}

void xengine_launch_cube_moe_gather_a_zz(
    void* x_ag_i8,
    void* slot_count,
    void* slot_tok_idx,
    void* num_active,
    void* a_zz,
    int32_t H,
    void* stream)
{
    if (H <= 0) {
        return;
    }
    uint32_t block_dim = static_cast<uint32_t>(g_max_aiv_cores);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_gather_a_zz)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x_ag_i8,
        slot_count,
        slot_tok_idx,
        num_active,
        a_zz,
        H);
}

void xengine_launch_cube_moe_swiglu_quant_a2_zz(
    void* c13_i32,
    void* w13_sc,
    void* slot_eid,
    void* slot_count,
    void* slot_x_sc,
    void* num_active,
    void* a2_zz,
    void* a2_sc,
    int32_t I,
    float swiglu_limit,
    void* stream)
{
    if (I <= 0) {
        return;
    }
    uint32_t block_dim = static_cast<uint32_t>(g_max_aiv_cores);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_swiglu_quant_a2_zz)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        c13_i32,
        w13_sc,
        slot_eid,
        slot_count,
        slot_x_sc,
        num_active,
        a2_zz,
        a2_sc,
        I,
        swiglu_limit);
}

void xengine_launch_cube_moe_dequant_reduce(
    void* c2_i32,
    void* w2_sc,
    void* a2_sc,
    void* slot_eid,
    void* tok_slot_map,
    void* meta_ag,
    void* y_all,
    int32_t T_all,
    int32_t H,
    int32_t top_k,
    void* stream)
{
    if (T_all <= 0 || H <= 0 || top_k <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(T_all);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_moe_dequant_reduce)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        c2_i32,
        w2_sc,
        a2_sc,
        slot_eid,
        tok_slot_map,
        meta_ag,
        y_all,
        T_all,
        H,
        top_k);
}

void xengine_launch_hccs_p2p_allgather(
    void* local_in,
    void* out,
    void* peer_ptrs,
    void* epoch,
    int32_t rank,
    int32_t world_size,
    int32_t chunk_bytes,
    void* stream)
{
    if (world_size <= 1 || chunk_bytes <= 0) {
        return;
    }
    XENGINE_DISPATCH_STREAM(stream, "xe_p2p_ag", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_hccs_p2p_allgather)(
            static_cast<uint32_t>(world_size),
            _xe_s,
            local_in,
            out,
            peer_ptrs,
            epoch,
            rank,
            world_size,
            chunk_bytes);
    });
}

void xengine_launch_hccs_p2p_reducescatter_bf16(
    void* local_in,
    void* out,
    void* peer_ptrs,
    void* epoch,
    int32_t rank,
    int32_t world_size,
    int32_t slice_elems,
    void* stream)
{
    if (world_size <= 1 || slice_elems <= 0) {
        return;
    }
    XENGINE_DISPATCH_STREAM(stream, "xe_p2p_rs", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_hccs_p2p_reducescatter_bf16)(
            static_cast<uint32_t>(world_size),
            _xe_s,
            local_in,
            out,
            peer_ptrs,
            epoch,
            rank,
            world_size,
            slice_elems);
    });
}

void xengine_launch_hccs_p2p_allreduce_bf16(
    void* local_in,
    void* out,
    void* peer_ptrs,
    void* epoch,
    int32_t rank,
    int32_t world_size,
    int32_t num_elems,
    void* stream)
{
    if (world_size <= 1 || num_elems <= 0) {
        return;
    }
    XENGINE_DISPATCH_STREAM(stream, "xe_p2p_ar", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_hccs_p2p_allreduce_bf16)(
            static_cast<uint32_t>(world_size),
            _xe_s,
            local_in,
            out,
            peer_ptrs,
            epoch,
            rank,
            world_size,
            num_elems);
    });
}

static inline int32_t xengine_p2p_mc_k_sub(int32_t world_size)
{
    int32_t max_blk = g_max_aiv_cores < 64 ? g_max_aiv_cores : 64;
    if (world_size <= 1 || world_size > max_blk) {
        return 1;
    }
    int32_t k = max_blk / world_size;
    if (k < 1) {
        k = 1;
    }
    return k;
}

void xengine_launch_hccs_p2p_allgather_mc(
    void* local_in,
    void* out,
    void* peer_ptrs,
    void* epoch,
    int32_t rank,
    int32_t world_size,
    int32_t chunk_bytes,
    void* stream)
{
    if (world_size <= 1 || chunk_bytes <= 0) {
        return;
    }
    int32_t k_sub = xengine_p2p_mc_k_sub(world_size);
    XENGINE_DISPATCH_STREAM(stream, "xe_p2p_agmc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_hccs_p2p_allgather_mc)(
            static_cast<uint32_t>(world_size * k_sub),
            _xe_s,
            local_in,
            out,
            peer_ptrs,
            epoch,
            rank,
            world_size,
            k_sub,
            chunk_bytes);
    });
}

void xengine_launch_hccs_p2p_reducescatter_bf16_mc(
    void* local_in,
    void* out,
    void* peer_ptrs,
    void* epoch,
    int32_t rank,
    int32_t world_size,
    int32_t slice_elems,
    void* stream)
{
    if (world_size <= 1 || slice_elems <= 0) {
        return;
    }
    int32_t k_sub = xengine_p2p_mc_k_sub(world_size);
    XENGINE_DISPATCH_STREAM(stream, "xe_p2p_rsmc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_hccs_p2p_reducescatter_bf16_mc)(
            static_cast<uint32_t>(world_size * k_sub),
            _xe_s,
            local_in,
            out,
            peer_ptrs,
            epoch,
            rank,
            world_size,
            k_sub,
            slice_elems);
    });
}

void xengine_launch_hccs_p2p_allgather_qx_sx(
    void* qx_in,
    void* sx_in,
    void* qx_out,
    void* sx_out,
    void* peer_ptrs,
    void* epoch,
    int32_t rank,
    int32_t world_size,
    int32_t mhc_rows,
    int32_t qx_chunk_bytes,
    int32_t use_mc_layout,
    void* stream)
{
    if (world_size <= 1 || mhc_rows <= 0 || mhc_rows > 512 || world_size * mhc_rows > 2048
        || qx_chunk_bytes <= 0 || (qx_chunk_bytes & 31) != 0) {
        return;
    }
    int32_t k_sub = (use_mc_layout != 0) ? xengine_p2p_mc_k_sub(world_size) : 1;
    XENGINE_DISPATCH_STREAM(stream, "xe_p2p_agqs", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_hccs_p2p_allgather_qx_sx)(
            static_cast<uint32_t>(world_size * k_sub),
            _xe_s,
            qx_in,
            sx_in,
            qx_out,
            sx_out,
            peer_ptrs,
            epoch,
            rank,
            world_size,
            k_sub,
            mhc_rows,
            qx_chunk_bytes,
            use_mc_layout);
    });
}

void xengine_launch_mix_w8a8_moe(
    void* x_slice,
    void* topk_ids,
    void* topk_w,
    void* w13_nz,
    void* w13_sc,
    void* w2_nz,
    void* w2_sc,
    void* peer_ptrs,
    void* epoch,
    void* x_pack,
    void* x_ag,
    void* slot_eid,
    void* slot_cnt,
    void* slot_tok,
    void* slot_xsc,
    void* tok_map,
    void* num_act,
    void* route_ws,
    void* a13_zz,
    void* c13_i32,
    void* a2_zz,
    void* a2_sc,
    void* c2_i32,
    void* y_all,
    void* moe_out,
    int32_t M,
    int32_t H,
    int32_t I,
    int32_t rank,
    int32_t world_size,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    float swiglu_limit,
    void* stream)
{
    if (M <= 0 || H <= 0 || I <= 0 || world_size <= 1) {
        return;
    }
    uint32_t cube_blocks = static_cast<uint32_t>(g_max_aiv_cores / 2);
    if (cube_blocks == 0) {
        cube_blocks = 20;
    }
    ACLRT_LAUNCH_KERNEL(dsv41_mix_w8a8_moe)(
        cube_blocks,
        reinterpret_cast<aclrtStream>(stream),
        x_slice,
        topk_ids,
        topk_w,
        w13_nz,
        w13_sc,
        w2_nz,
        w2_sc,
        peer_ptrs,
        epoch,
        x_pack,
        x_ag,
        slot_eid,
        slot_cnt,
        slot_tok,
        slot_xsc,
        tok_map,
        num_act,
        route_ws,
        a13_zz,
        c13_i32,
        a2_zz,
        a2_sc,
        c2_i32,
        y_all,
        moe_out,
        M,
        H,
        I,
        rank,
        world_size,
        e_lo,
        E_loc,
        top_k,
        max_slots,
        swiglu_limit);
}

void xengine_launch_mix_w4a8_moe_v2(
    void* x_slice,
    void* topk_ids,
    void* topk_w,
    void* w13_nz,
    void* w13_sc,
    void* w2_nz,
    void* w2_sc,
    void* peer_ptrs,
    void* epoch,
    void* x_pack,
    void* x_ag,
    void* slot_eid,
    void* slot_cnt,
    void* slot_tok,
    void* slot_xsc,
    void* tok_map,
    void* num_act,
    void* route_ws,
    void* a13_zz,
    void* c13_i32,
    void* a2_zz,
    void* a2_sc,
    void* c2_i32,
    void* y_all,
    void* moe_out,
    int32_t M,
    int32_t H,
    int32_t I,
    int32_t rank,
    int32_t world_size,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t scale_planes,
    float swiglu_limit,
    void* stream)
{
    if (M <= 0 || H <= 0 || I <= 0 || world_size <= 1) {
        return;
    }
    uint32_t cube_blocks = static_cast<uint32_t>(g_max_aiv_cores / 2);
    if (cube_blocks == 0) {
        cube_blocks = 20;
    }
    ACLRT_LAUNCH_KERNEL(dsv41_mix_w4a8_moe)(
        cube_blocks,
        reinterpret_cast<aclrtStream>(stream),
        x_slice,
        topk_ids,
        topk_w,
        w13_nz,
        w13_sc,
        w2_nz,
        w2_sc,
        peer_ptrs,
        epoch,
        x_pack,
        x_ag,
        slot_eid,
        slot_cnt,
        slot_tok,
        slot_xsc,
        tok_map,
        num_act,
        route_ws,
        a13_zz,
        c13_i32,
        a2_zz,
        a2_sc,
        c2_i32,
        y_all,
        moe_out,
        M,
        H,
        I,
        rank,
        world_size,
        e_lo,
        E_loc,
        top_k,
        max_slots,
        scale_planes,
        swiglu_limit);
}

int32_t xengine_mix_w4a8_moe_max_e_loc()
{
    return 64;
}

void xengine_launch_swa_mla_kv_gather(
    void* kv_arena,
    void* swa_rel_i32,
    void* mla_slots_i32,
    void* out,
    int32_t B,
    int32_t W_ext,
    int32_t C_mla,
    int32_t copy_mla,
    int64_t layer_swa_base,
    void* stream)
{
    if (B <= 0 || W_ext <= 0) {
        return;
    }
    int64_t max_work = static_cast<int64_t>(B) * ((copy_mla != 0 && C_mla > W_ext) ? C_mla : W_ext);
    int64_t tiles = (max_work + 7) / 8;
    uint32_t block_dim = xengine_clamp_block_dim(tiles > 0 ? tiles : 1);
    ACLRT_LAUNCH_KERNEL(dsv41_swa_mla_kv_gather)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        kv_arena,
        swa_rel_i32,
        mla_slots_i32,
        out,
        B,
        W_ext,
        C_mla,
        copy_mla,
        layer_swa_base);
}

void xengine_launch_bf16_top2_pack(
    void* logits,
    void* out_pack,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t vocab_offset,
    void* stream)
{
    if (num_rows <= 0 || vocab_size < 16 || (vocab_size & 15) != 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_top2_pk", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_bf16_top2_pack)(
            block_dim,
            _xe_s,
            logits,
            out_pack,
            num_rows,
            vocab_size,
            vocab_offset);
    });
}

void xengine_launch_mhc_gemv_sinkhorn(
    void* x,
    void* w,
    void* rstd,
    void* scale,
    void* base,
    void* pre_out,
    void* post_out,
    void* comb_out,
    void* ws,
    int32_t M,
    int32_t K,
    int32_t sinkhorn_iters,
    float hc_eps,
    void* stream)
{
    if (M <= 0 || K <= 0 || (K % 1024) != 0) {
        return;
    }
    int32_t splits = 1;
    // Lock-free 2-stage Split-N (`dsv41_mhc_gemv_part` + `dsv41_mhc_gemv_sinkhorn_finalize`)
    // has ZERO cross-block spin-wait (deadlock-free with MIX-24 `aclnnQuantMatmulV5` on 48-AIV
    // chips). Cap high splits (3..12) at half the chip's AIV cores (`20` on 40-AIV, `24` on
    // 48-AIV) and cap `splits=2` at `g_max_aiv_cores - 8` (`32` on 40-AIV, `40` on 48-AIV) so
    // `_aux_stream` ALWAYS leaves >= 8 AIVs free for main-stream kernels (`M<=16` uses
    // `splits=2` <=32 AIVs, while `M=17..24` uses `splits=1` avoiding 40/40 AIV starvation).
    int32_t half_aiv = g_max_aiv_cores / 2;
    if (half_aiv > 24) {
        half_aiv = 24;
    }
    if (half_aiv < 1) {
        half_aiv = 1;
    }
    int32_t max_s2_blocks = (g_max_aiv_cores > 8) ? (g_max_aiv_cores - 8) : half_aiv;
    if (ws != nullptr && M <= max_s2_blocks) {
        const int32_t cands[5] = {12, 6, 4, 3, 2};
        for (int32_t i = 0; i < 5; ++i) {
            int32_t lim = (cands[i] == 2) ? max_s2_blocks : half_aiv;
            if (M * cands[i] <= lim) {
                splits = cands[i];
                break;
            }
        }
    }
    if (splits > 1) {
        ACLRT_LAUNCH_KERNEL(dsv41_mhc_gemv_part)(
            static_cast<uint32_t>(M * splits),
            reinterpret_cast<aclrtStream>(stream),
            x,
            w,
            ws,
            M,
            K,
            splits);
        ACLRT_LAUNCH_KERNEL(dsv41_mhc_gemv_sinkhorn_finalize)(
            xengine_clamp_block_dim(M),
            reinterpret_cast<aclrtStream>(stream),
            ws,
            rstd,
            scale,
            base,
            pre_out,
            post_out,
            comb_out,
            M,
            splits,
            sinkhorn_iters,
            hc_eps);
        return;
    }
    ACLRT_LAUNCH_KERNEL(dsv41_mhc_gemv_sinkhorn)(
        xengine_clamp_block_dim(M),
        reinterpret_cast<aclrtStream>(stream),
        x,
        w,
        rstd,
        scale,
        base,
        pre_out,
        post_out,
        comb_out,
        nullptr,
        M,
        K,
        1,
        sinkhorn_iters,
        hc_eps);
}

void xengine_launch_swiglu_quant_router_topk(
    void* gu,
    void* logits,
    void* bias,
    void* qa_out,
    void* sa_out,
    void* topk_w,
    void* topk_ids,
    int32_t M,
    int32_t I,
    int32_t gu_stride,
    int32_t logits_stride,
    int32_t logits_col_off,
    int32_t E,
    int32_t top_k,
    int32_t valid_rows,
    float swiglu_limit,
    float route_scale,
    void* stream)
{
    if (M <= 0 || I <= 0) {
        return;
    }
    const bool has_router = (logits != nullptr && bias != nullptr && E > 0 && top_k > 0);
    int32_t total = has_router ? (2 * M) : M;
    uint32_t block_dim = xengine_clamp_block_dim(total);
    ACLRT_LAUNCH_KERNEL(dsv41_swiglu_quant_router_topk)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        gu,
        logits,
        bias,
        qa_out,
        sa_out,
        topk_w,
        topk_ids,
        M,
        I,
        gu_stride,
        logits_stride,
        logits_col_off,
        E,
        top_k,
        valid_rows,
        swiglu_limit,
        route_scale);
}

void xengine_launch_bf16_add_top1_pack(
    void* a,
    void* b,
    void* out_pack,
    int32_t num_rows,
    int32_t vocab_size,
    int32_t b_row_stride,
    int32_t b_col_off,
    int32_t vocab_offset,
    void* stream)
{
    if (num_rows <= 0 || vocab_size < 16 || (vocab_size & 15) != 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_top1_pk", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_bf16_add_top1_pack)(
            block_dim,
            _xe_s,
            a,
            b,
            out_pack,
            num_rows,
            vocab_size,
            b_row_stride,
            b_col_off,
            vocab_offset);
    });
}

void xengine_launch_attn_sink_softmax_bf16(
    void* scores,
    void* valid,
    void* sink,
    void* probs,
    int32_t BW,
    int32_t H,
    int32_t K_seq,
    float sm_scale,
    void* stream)
{
    if (BW <= 0 || H <= 0 || H > 16 || K_seq <= 0 || K_seq > 640) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(BW) * H);
    ACLRT_LAUNCH_KERNEL(dsv41_attn_sink_softmax_bf16)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        scores,
        valid,
        sink,
        probs,
        BW,
        H,
        K_seq,
        sm_scale);
}

void xengine_launch_tp_top1_reduce(
    void* pack_all,
    void* out_tokens,
    int32_t world_size,
    int32_t rows,
    int32_t rows_pad,
    void* stream)
{
    if (world_size <= 0 || world_size > 16 || rows <= 0 || rows_pad < rows) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim((rows + 7) / 8);
    XENGINE_DISPATCH_STREAM(stream, "xe_top1_rd", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_tp_top1_reduce)(
            block_dim,
            _xe_s,
            pack_all,
            out_tokens,
            world_size,
            rows,
            rows_pad);
    });
}

void xengine_launch_tp_top2_reduce(
    void* pack_all,
    void* out_tokens,
    void* out_logprobs,
    void* out_packed,
    int32_t world_size,
    int32_t rows,
    int32_t rows_pad,
    void* stream)
{
    if (world_size <= 0 || world_size > 16 || rows <= 0 || rows_pad < rows) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim((rows + 3) / 4);
    XENGINE_DISPATCH_STREAM(stream, "xe_top2_rd", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(dsv41_tp_top2_reduce)(
            block_dim,
            _xe_s,
            pack_all,
            out_tokens,
            out_logprobs,
            out_packed,
            world_size,
            rows,
            rows_pad);
    });
}

void xengine_launch_engram_lookup_dequant(
    void* token_ids,
    void* prev_window,
    void* row_seq_ids,
    void* row_rel_pos,
    void* token_map,
    void* multipliers,
    void* primes,
    void* offsets,
    void* weight_u8,
    void* scale_u8,
    void* code_lut_f32,
    void* scale_lut_f32,
    void* out,
    int32_t rows,
    int32_t num_seqs,
    int32_t vocab_map_len,
    int64_t vocab_start_idx,
    int64_t vocab_end_idx,
    int64_t local_vocab,
    int64_t pad_compressed_id,
    void* stream)
{
    if (rows <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(rows * 24);
    ACLRT_LAUNCH_KERNEL(dsv41_engram_lookup_dequant)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        token_ids,
        prev_window,
        row_seq_ids,
        row_rel_pos,
        token_map,
        multipliers,
        primes,
        offsets,
        weight_u8,
        scale_u8,
        code_lut_f32,
        scale_lut_f32,
        out,
        rows,
        num_seqs,
        vocab_map_len,
        vocab_start_idx,
        vocab_end_idx,
        local_vocab,
        pad_compressed_id);
}

void xengine_launch_engram_gated_residual(
    void* h_stream,
    void* h_orig,
    void* kv_proj,
    void* qk_prod_f32,
    int32_t rows,
    int32_t H,
    float norm_eps,
    void* stream)
{
    if (rows <= 0 || H <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(rows * 4);
    ACLRT_LAUNCH_KERNEL(dsv41_engram_gated_residual)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        h_stream,
        h_orig,
        kv_proj,
        qk_prod_f32,
        rows,
        H,
        norm_eps);
}

void xengine_launch_mix_seq_shared_mla_v2(
    void* q,
    void* kv_arena,
    void* swa_rel,
    void* mla_slots,
    void* valid,
    void* sink,
    void* cos_sin,
    void* positions,
    void* out,
    void* workspace,
    int32_t B,
    int32_t W,
    int32_t H,
    int32_t W_ext,
    int32_t C_mla,
    int64_t layer_swa_base,
    float sm_scale,
    int32_t apply_q_rope,
    void* stream)
{
    int32_t K_seq = W_ext + C_mla;
    if (B <= 0 || W <= 0 || H <= 0 || H > 16 || K_seq <= 0 || K_seq > 640 || workspace == nullptr) {
        return;
    }
    uint32_t cube_blocks = static_cast<uint32_t>(g_max_aiv_cores / 2);
    if (cube_blocks == 0) {
        cube_blocks = 20;
    }
    ACLRT_LAUNCH_KERNEL(dsv41_mix_seq_shared_mla)(
        cube_blocks,
        reinterpret_cast<aclrtStream>(stream),
        q,
        kv_arena,
        swa_rel,
        mla_slots,
        valid,
        sink,
        cos_sin,
        positions,
        out,
        workspace,
        B,
        W,
        H,
        W_ext,
        C_mla,
        layer_swa_base,
        sm_scale,
        apply_q_rope);
}

void xengine_launch_mix_seq_shared_mla(
    void* q,
    void* kv_arena,
    void* swa_rel,
    void* mla_slots,
    void* valid,
    void* sink,
    void* cos_sin,
    void* positions,
    void* out,
    void* workspace,
    int32_t B,
    int32_t W,
    int32_t H,
    int32_t W_ext,
    int32_t C_mla,
    int64_t layer_swa_base,
    float sm_scale,
    void* stream)
{
    xengine_launch_mix_seq_shared_mla_v2(
        q, kv_arena, swa_rel, mla_slots, valid, sink, cos_sin, positions, out, workspace,
        B, W, H, W_ext, C_mla, layer_swa_base, sm_scale, 0, stream);
}

void xengine_launch_mix_sparse_prefill_mla_v2(
    void* q,
    void* kv_arena,
    void* topk_idxs,
    void* sink,
    void* cos_sin,
    void* positions,
    void* out,
    void* workspace,
    void* swa_base,
    int32_t S,
    int32_t H,
    int32_t K_topk,
    int32_t swa_len,
    int32_t mla_stride,
    int64_t layer_swa_base,
    float sm_scale,
    int32_t apply_q_rope,
    void* stream)
{
    if (S <= 0 || H <= 0 || H > 64 || K_topk <= 0 || K_topk > 640 || workspace == nullptr) {
        return;
    }
    uint32_t cube_blocks = static_cast<uint32_t>(g_max_aiv_cores / 2);
    if (cube_blocks == 0) {
        cube_blocks = 20;
    }
    ACLRT_LAUNCH_KERNEL(dsv41_mix_sparse_prefill_mla)(
        cube_blocks,
        reinterpret_cast<aclrtStream>(stream),
        q,
        kv_arena,
        topk_idxs,
        sink,
        cos_sin,
        positions,
        out,
        workspace,
        swa_base,
        S,
        H,
        K_topk,
        swa_len,
        mla_stride,
        layer_swa_base,
        sm_scale,
        apply_q_rope);
}

void xengine_launch_mix_sparse_prefill_mla(
    void* q,
    void* kv_arena,
    void* topk_idxs,
    void* sink,
    void* cos_sin,
    void* positions,
    void* out,
    void* workspace,
    int32_t S,
    int32_t H,
    int32_t K_topk,
    float sm_scale,
    void* stream)
{
    xengine_launch_mix_sparse_prefill_mla_v2(
        q, kv_arena, topk_idxs, sink, cos_sin, positions, out, workspace, nullptr,
        S, H, K_topk, 0, K_topk, 0, sm_scale, 0, stream);
}

// ============================================================================
// Qwen4-35B-A3B (`qwen4_moe`) Ascend C C-ABI Launchers
// ============================================================================

void xengine_launch_qwen4_grouped_gemma_rmsnorm(
    void* x, void* w, void* out, int32_t num_rows, int32_t hidden_size, float eps, void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * 4);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_grms", [=](aclrtStream _xe_s) {
        if (num_rows >= 64 && hidden_size <= 2560 && (hidden_size & 15) == 0) {
            ACLRT_LAUNCH_KERNEL(qwen4_grouped_gemma_rmsnorm_prefill)(
                block_dim, _xe_s, x, w, out, num_rows, hidden_size, eps);
            return;
        }
        ACLRT_LAUNCH_KERNEL(qwen4_grouped_gemma_rmsnorm)(
            block_dim, _xe_s, x, w, out, num_rows, hidden_size, eps);
    });
}

void xengine_launch_qwen4_ungrouped_gemma_rmsnorm(
    void* x, void* w, void* out, int32_t num_rows, int32_t D, float eps, void* stream)
{
    if (num_rows <= 0 || D <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_urms", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_ungrouped_gemma_rmsnorm)(
            block_dim, _xe_s, x, w, out, num_rows, D, eps);
    });
}

void xengine_launch_qwen4_hc_down_act(
    void* down_inj, void* low_out, void* inj_out, int32_t num_rows, int32_t stride, int32_t hc_low, void* stream)
{
    if (num_rows <= 0 || hc_low <= 0) return;
    if (num_rows >= 32 && hc_low <= 320 && (hc_low & 15) == 0 && stride >= hc_low) {
        int64_t total_chunks = (static_cast<int64_t>(num_rows) + 7) / 8;
        uint32_t block_dim = xengine_clamp_block_dim(total_chunks);
        XENGINE_DISPATCH_STREAM(stream, "xe_q4_hcdn_pf", [=](aclrtStream _xe_s) {
            ACLRT_LAUNCH_KERNEL(qwen4_hc_down_act_prefill)(
                block_dim, _xe_s, down_inj, low_out, inj_out, num_rows, stride, hc_low);
        });
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_hcdn", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_hc_down_act)(
            block_dim, _xe_s, down_inj, low_out, inj_out, num_rows, stride, hc_low);
    });
}

void xengine_launch_qwen4_hc_up_mix_mean(
    void* up, void* h_norm, void* mixed_out, int32_t num_rows, int32_t hidden_size, void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) return;
    if (num_rows >= 16 && hidden_size <= 2560 && (hidden_size & 31) == 0) {
        uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * 2);
        XENGINE_DISPATCH_STREAM(stream, "xe_q4_hcup_pf", [=](aclrtStream _xe_s) {
            ACLRT_LAUNCH_KERNEL(qwen4_hc_up_mix_mean_prefill)(
                block_dim, _xe_s, up, h_norm, mixed_out, num_rows, hidden_size);
        });
        return;
    }
    int64_t n_chunks = hidden_size / 256;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_hcup", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_hc_up_mix_mean)(
            block_dim, _xe_s, up, h_norm, mixed_out, num_rows, hidden_size);
    });
}

void xengine_launch_qwen4_hc_combine_and_rmsnorm(
    void* hyper,
    void* sub_out,
    void* inj,
    void* next_w,
    void* next_h_norm,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) return;
    if (num_rows >= 24 && hidden_size <= 2560 && (hidden_size & 63) == 0) {
        uint32_t block_dim = xengine_clamp_block_dim(num_rows);
        XENGINE_DISPATCH_STREAM(stream, "xe_q4_hcmb_pf", [=](aclrtStream _xe_s) {
            ACLRT_LAUNCH_KERNEL(qwen4_hc_combine_and_rmsnorm_prefill)(
                block_dim, _xe_s,
                hyper, sub_out, inj, next_w, next_h_norm, num_rows, hidden_size, eps);
        });
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * 4);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_hcmb", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_hc_combine_and_rmsnorm)(
            block_dim, _xe_s,
            hyper, sub_out, inj, next_w, next_h_norm, num_rows, hidden_size, eps);
    });
}

void xengine_launch_qwen4_ple_ngram_lookup(
    void* tokens,
    void* positions,
    void* qsl,
    void* req_slots,
    void* tok_hist,
    void* save_tok_hist,
    void* tok_triples,
    void* layer_mult,
    void* vocab_sizes,
    void* offsets,
    void* ngram_shard,
    void* out_emb,
    int32_t num_seqs,
    int32_t num_rows,
    int64_t row_start,
    int64_t row_end,
    int64_t eos_id,
    int32_t is_decode,
    int32_t has_save,
    int32_t hidden_size,
    void* stream)
{
    if (num_seqs <= 0 || num_rows <= 0 || hidden_size <= 0) return;
    uint32_t bd_tiles = xengine_clamp_block_dim((num_rows + 31) / 32);
    uint32_t bd_seqs = xengine_clamp_block_dim(num_seqs);
    uint32_t bd_rows = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_ple_ng", [=](aclrtStream _xe_s) {
        if (!is_decode && !has_save && num_rows >= 32 && num_seqs <= 512) {
            ACLRT_LAUNCH_KERNEL(qwen4_ple_hist_advance_prefill_fwd)(
                bd_tiles, _xe_s,
                tokens, positions, qsl, req_slots, tok_hist, tok_triples,
                num_seqs, num_rows, eos_id);
            ACLRT_LAUNCH_KERNEL(qwen4_ple_hist_advance_prefill_state)(
                bd_seqs, _xe_s,
                tokens, positions, qsl, req_slots, tok_hist,
                num_seqs, eos_id);
        } else {
            ACLRT_LAUNCH_KERNEL(qwen4_ple_hist_advance)(
                bd_seqs, _xe_s,
                tokens, positions, qsl, req_slots, tok_hist, save_tok_hist, tok_triples,
                num_seqs, eos_id, is_decode, has_save);
        }
        ACLRT_LAUNCH_KERNEL(qwen4_ple_ngram_gather)(
            bd_rows, _xe_s,
            tok_triples, layer_mult, vocab_sizes, offsets, ngram_shard, out_emb,
            num_rows, row_start, row_end, hidden_size);
    });
}

void xengine_launch_qwen4_ple_signed_sqrt_gate_norm(
    void* key_raw,
    void* val,
    void* hyper,
    void* norm_key_w,
    void* norm_query_w,
    void* norm_conv_w,
    void* gv_out,
    void* gvn_out,
    int32_t num_rows,
    int32_t hidden_size,
    float eps,
    void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) return;
    int64_t total_tasks = (num_rows >= 32 && hidden_size <= 2048)
        ? static_cast<int64_t>(num_rows)
        : (static_cast<int64_t>(num_rows) * 4);
    uint32_t block_dim = xengine_clamp_block_dim(total_tasks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_ple_gn", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_ple_signed_sqrt_gate_norm)(
            block_dim, _xe_s,
            key_raw, val, hyper, norm_key_w, norm_query_w, norm_conv_w,
            gv_out, gvn_out, num_rows, hidden_size, eps);
    });
}

void xengine_launch_qwen4_ple_dilated_conv1d_add(
    void* gv,
    void* gvn,
    void* conv_w,
    void* conv_state,
    void* save_state,
    void* hyper,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_seqs,
    int32_t hc_hidden,
    int32_t is_decode,
    int32_t has_save,
    void* stream)
{
    if (num_seqs <= 0 || hc_hidden <= 0) return;
    int64_t n_chunks = hc_hidden / 1024;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_seqs) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_ple_cv", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_ple_dilated_conv1d_add)(
            block_dim, _xe_s,
            gv, gvn, conv_w, conv_state, save_state, hyper, qsl, req_slots, positions,
            num_seqs, hc_hidden, is_decode, has_save);
    });
}

void xengine_launch_qwen4_ple_dilated_conv1d_add_prefill(
    void* gv,
    void* gvn,
    void* conv_w,
    void* conv_state,
    void* hyper,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t hc_hidden,
    void* stream)
{
    if (num_seqs <= 0 || num_rows <= 0 || hc_hidden <= 0) return;
    int64_t n_chunks = hc_hidden / 1024;
    uint32_t bd_tiles = xengine_clamp_block_dim(static_cast<int64_t>((num_rows + 3) / 4) * n_chunks);
    uint32_t bd_state = xengine_clamp_block_dim(static_cast<int64_t>(num_seqs) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_ple_cvp", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_ple_dilated_conv1d_add_prefill_fwd)(
            bd_tiles, _xe_s,
            gv, gvn, conv_w, conv_state, hyper, qsl, req_slots, positions,
            num_seqs, num_rows, hc_hidden);
        ACLRT_LAUNCH_KERNEL(qwen4_ple_dilated_conv1d_add_prefill_state)(
            bd_state, _xe_s,
            gvn, conv_state, qsl, req_slots, positions, num_seqs, hc_hidden);
    });
}

void xengine_launch_qwen4_gdn_conv1d(
    void* qkvzba,
    void* conv_w,
    void* conv_states,
    void* save_states,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_seqs,
    int32_t conv_dim,
    int32_t proj_dim,
    int32_t is_decode,
    int32_t has_save,
    void* stream)
{
    if (num_seqs <= 0 || conv_dim <= 0) return;
    int32_t n_chunks = conv_dim / 256;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_seqs) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_cv", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d)(
            block_dim, _xe_s,
            qkvzba, conv_w, conv_states, save_states, out, qsl, req_slots, positions,
            num_seqs, conv_dim, proj_dim, is_decode, has_save);
    });
}

void xengine_launch_qwen4_gdn_conv1d_prefill_apc(
    void* qkvzba,
    void* conv_w,
    void* conv_states,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    void* apc_conv_states,
    void* apc_src_rows,
    void* apc_dst_ids,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t num_apc_ckpts,
    int32_t conv_dim,
    int32_t proj_dim,
    void* stream)
{
    if (num_seqs <= 0 || num_rows <= 0 || conv_dim <= 0) return;
    int32_t chunk = ((conv_dim % 1280) == 0)
        ? 1280
        : (((conv_dim % 640) == 0) ? 640 : (((conv_dim % 512) == 0) ? 512 : 256));
    int32_t n_chunks = conv_dim / chunk;
    int32_t apc_n = (num_apc_ckpts > 0 && apc_conv_states != nullptr && apc_src_rows != nullptr &&
                     apc_dst_ids != nullptr)
        ? num_apc_ckpts
        : 0;
    uint32_t bd_tiles =
        xengine_clamp_block_dim(static_cast<int64_t>((num_rows + 7) / 8) * n_chunks);
    uint32_t bd_state =
        xengine_clamp_block_dim(static_cast<int64_t>(num_seqs + apc_n) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_cvpa", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d_prefill_fwd)(
            bd_tiles, _xe_s,
            qkvzba, conv_w, conv_states, out, qsl, req_slots, positions,
            num_seqs, num_rows, conv_dim, proj_dim);
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d_prefill_state)(
            bd_state, _xe_s,
            qkvzba, conv_states, qsl, req_slots, positions,
            apc_conv_states, apc_src_rows, apc_dst_ids,
            num_seqs, apc_n, conv_dim, proj_dim);
    });
}

void xengine_launch_qwen4_gdn_conv1d_prefill(
    void* qkvzba,
    void* conv_w,
    void* conv_states,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t conv_dim,
    int32_t proj_dim,
    void* stream)
{
    if (num_seqs <= 0 || num_rows <= 0 || conv_dim <= 0) return;
    int32_t chunk = ((conv_dim % 1280) == 0)
        ? 1280
        : (((conv_dim % 640) == 0) ? 640 : (((conv_dim % 512) == 0) ? 512 : 256));
    int32_t n_chunks = conv_dim / chunk;
    uint32_t bd_tiles =
        xengine_clamp_block_dim(static_cast<int64_t>((num_rows + 7) / 8) * n_chunks);
    uint32_t bd_state = xengine_clamp_block_dim(static_cast<int64_t>(num_seqs) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_cvp", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d_prefill_fwd)(
            bd_tiles, _xe_s,
            qkvzba, conv_w, conv_states, out, qsl, req_slots, positions,
            num_seqs, num_rows, conv_dim, proj_dim);
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_conv1d_prefill_state)(
            bd_state, _xe_s,
            qkvzba, conv_states, qsl, req_slots, positions,
            nullptr, nullptr, nullptr,
            num_seqs, 0, conv_dim, proj_dim);
    });
}

void xengine_launch_qwen4_gdn_delta_recurrence_gated_norm(
    void* qkv_conv,
    void* qkvzba,
    void* ssm_states,
    void* save_ssm_states,
    void* a_log,
    void* dt_bias,
    void* norm_w,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save,
    void* stream)
{
    if (num_seqs <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_seqs) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_rc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_gated_norm)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, ssm_states, save_ssm_states, nullptr, a_log, dt_bias, norm_w, out,
            qsl, req_slots, positions, num_seqs, n_k, n_v, conv_dim, proj_dim, eps,
            gate_is_sigmoid, is_decode, has_save);
    });
}

void xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm(
    void* qkv_conv,
    void* qkvzba,
    void* ssm_states,
    void* save_ssm_states,
    void* save_ssm_deltas,
    void* a_log,
    void* dt_bias,
    void* norm_w,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save,
    void* stream)
{
    if (num_seqs <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_seqs) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_rcd", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_gated_norm)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, ssm_states, save_ssm_states, save_ssm_deltas,
            a_log, dt_bias, norm_w, out,
            qsl, req_slots, positions, num_seqs, n_k, n_v, conv_dim, proj_dim, eps,
            gate_is_sigmoid, is_decode, has_save);
    });
}

void xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm(
    void* qkv_conv,
    void* qkvzba,
    void* ssm_states,
    void* save_ssm_states,
    void* a_log,
    void* dt_bias,
    void* norm_w,
    void* y_raw,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_rows,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save,
    int32_t v_splits,
    void* stream)
{
    if (num_seqs <= 0 || n_v <= 0 || num_rows <= 0) return;
    int64_t p1 = static_cast<int64_t>(num_seqs) * n_v * v_splits;
    int64_t p2 = static_cast<int64_t>(num_rows) * n_v;
    uint32_t aiv_needed = xengine_clamp_block_dim(p1 > p2 ? p1 : p2);
    uint32_t block_dim = (aiv_needed + 1U) / 2U;
    if (block_dim == 0U) block_dim = 1U;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_sv", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_splitv_gated_norm)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, ssm_states, save_ssm_states, nullptr, a_log, dt_bias, norm_w,
            y_raw, out, qsl, req_slots, positions, num_seqs, n_k, n_v, conv_dim,
            proj_dim, eps, gate_is_sigmoid, is_decode, has_save, v_splits);
    });
}

void xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm(
    void* qkv_conv,
    void* qkvzba,
    void* ssm_states,
    void* save_ssm_states,
    void* save_ssm_deltas,
    void* a_log,
    void* dt_bias,
    void* norm_w,
    void* y_raw,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_rows,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save,
    int32_t v_splits,
    void* stream)
{
    if (num_seqs <= 0 || n_v <= 0 || num_rows <= 0) return;
    int64_t p1 = static_cast<int64_t>(num_seqs) * n_v * v_splits;
    int64_t p2 = static_cast<int64_t>(num_rows) * n_v;
    uint32_t aiv_needed = xengine_clamp_block_dim(p1 > p2 ? p1 : p2);
    uint32_t block_dim = (aiv_needed + 1U) / 2U;
    if (block_dim == 0U) block_dim = 1U;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_svd", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_splitv_gated_norm)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, ssm_states, save_ssm_states, save_ssm_deltas,
            a_log, dt_bias, norm_w,
            y_raw, out, qsl, req_slots, positions, num_seqs, n_k, n_v, conv_dim,
            proj_dim, eps, gate_is_sigmoid, is_decode, has_save, v_splits);
    });
}

void xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm(
    void* qkv_conv,
    void* qkvzba,
    void* ssm_states,
    void* save_ssm_states,
    void* apc_ssm_states,
    void* apc_save_row,
    void* apc_save_dst,
    void* a_log,
    void* dt_bias,
    void* norm_w,
    void* y_raw,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_rows,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save,
    int32_t v_splits,
    void* stream)
{
    if (num_seqs <= 0 || n_v <= 0 || num_rows <= 0) return;
    int64_t p1 = static_cast<int64_t>(num_seqs) * n_v * v_splits;
    int64_t p2 = static_cast<int64_t>(num_rows) * n_v;
    uint32_t aiv_needed = xengine_clamp_block_dim(p1 > p2 ? p1 : p2);
    uint32_t block_dim = (aiv_needed + 1U) / 2U;
    if (block_dim == 0U) block_dim = 1U;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_sva", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_splitv_apc_gated_norm)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, ssm_states, save_ssm_states, nullptr,
            apc_ssm_states, apc_save_row, apc_save_dst,
            a_log, dt_bias, norm_w,
            y_raw, out, qsl, req_slots, positions, num_seqs, n_k, n_v, conv_dim,
            proj_dim, eps, gate_is_sigmoid, is_decode, has_save, v_splits);
    });
}

void xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm(
    void* qkv_conv,
    void* qkvzba,
    void* ssm_states,
    void* save_ssm_states,
    void* save_ssm_deltas,
    void* apc_ssm_states,
    void* apc_save_row,
    void* apc_save_dst,
    void* a_log,
    void* dt_bias,
    void* norm_w,
    void* y_raw,
    void* out,
    void* qsl,
    void* req_slots,
    void* positions,
    int32_t num_rows,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    int32_t is_decode,
    int32_t has_save,
    int32_t v_splits,
    void* stream)
{
    if (num_seqs <= 0 || n_v <= 0 || num_rows <= 0) return;
    int64_t p1 = static_cast<int64_t>(num_seqs) * n_v * v_splits;
    int64_t p2 = static_cast<int64_t>(num_rows) * n_v;
    uint32_t aiv_needed = xengine_clamp_block_dim(p1 > p2 ? p1 : p2);
    uint32_t block_dim = (aiv_needed + 1U) / 2U;
    if (block_dim == 0U) block_dim = 1U;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_svad", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_delta_recurrence_splitv_apc_gated_norm)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, ssm_states, save_ssm_states, save_ssm_deltas,
            apc_ssm_states, apc_save_row, apc_save_dst,
            a_log, dt_bias, norm_w,
            y_raw, out, qsl, req_slots, positions, num_seqs, n_k, n_v, conv_dim,
            proj_dim, eps, gate_is_sigmoid, is_decode, has_save, v_splits);
    });
}

void xengine_launch_qwen4_gdn_prefill_prep(
    void* qkv_conv,
    void* qkvzba,
    void* a_log,
    void* dt_bias,
    void* q_out,
    void* k_out,
    void* v_out,
    void* beta_out,
    void* g_out,
    int32_t num_rows,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    void* stream)
{
    if (num_rows <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_pr", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_prefill_prep)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, a_log, dt_bias, q_out, k_out, v_out, beta_out, g_out,
            num_rows, n_k, n_v, conv_dim, proj_dim);
    });
}

void xengine_launch_qwen4_gdn_wy_pack(
    void* q_in,
    void* k_in,
    void* v_in,
    void* beta_in,
    void* g_in,
    void* q_nk_out,
    void* k_nk_out,
    void* k_beta_out,
    void* v_beta_out,
    void* k_decay_out,
    void* q_decay_out,
    void* g_cum_out,
    void* beta_out,
    void* g_last_exp_out,
    int32_t n_chunks,
    int32_t n_k,
    int32_t n_v,
    float scale,
    void* stream)
{
    if (n_chunks <= 0 || n_k <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(n_chunks) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_pk", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_pack)(
            block_dim, _xe_s,
            q_in, k_in, v_in, beta_in, g_in,
            q_nk_out, k_nk_out, k_beta_out, v_beta_out, k_decay_out, q_decay_out,
            g_cum_out, beta_out, g_last_exp_out,
            n_chunks, n_k, n_v, scale);
    });
}

void xengine_launch_qwen4_gdn_wy_pack_from_conv(
    void* qkv_conv,
    void* qkvzba,
    void* a_log,
    void* dt_bias,
    void* q_nk_out,
    void* k_nk_out,
    void* k_beta_out,
    void* v_beta_out,
    void* k_decay_out,
    void* q_decay_out,
    void* g_cum_out,
    void* beta_out,
    void* g_last_exp_out,
    void* g_diag16_out,
    void* chunk_meta,
    int32_t valid_tokens,
    int32_t n_chunks,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float scale,
    int32_t nk_mat_stride,
    void* stream)
{
    if (n_chunks <= 0 || n_k <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(n_chunks) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_pkc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_pack_from_conv)(
            block_dim, _xe_s,
            qkv_conv, qkvzba, a_log, dt_bias,
            q_nk_out, k_nk_out, k_beta_out, v_beta_out, k_decay_out, q_decay_out,
            g_cum_out, beta_out, g_last_exp_out, g_diag16_out, chunk_meta,
            valid_tokens, n_chunks, n_k, n_v, conv_dim, proj_dim, scale,
            nk_mat_stride);
    });
}

void xengine_launch_qwen4_gdn_wy_neg_add_diag(
    void* m,
    void* g_last_exp,
    int32_t num_mats,
    void* stream)
{
    if (num_mats <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_mats) * 4);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_nad", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_neg_add_diag)(
            block_dim, _xe_s,
            m, g_last_exp, nullptr, num_mats, 1);
    });
}

void xengine_launch_qwen4_gdn_wy_neg_add_diag_masked(
    void* m,
    void* g_last_exp,
    void* keep_mask,
    int32_t num_mats,
    int32_t n_v,
    void* stream)
{
    if (num_mats <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_mats) * 4);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_nadm", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_neg_add_diag)(
            block_dim, _xe_s,
            m, g_last_exp, keep_mask, num_mats, n_v);
    });
}

void xengine_launch_qwen4_gdn_wy128_prep_schur(
    void* kk_in,
    void* qk_in,
    void* g_cum_in,
    void* beta_in,
    void* qk_causal_out,
    void* t16_even_out,
    void* t16_odd_out,
    void* neg_b16_out,
    void* neg_b32_out,
    void* neg_b64_out,
    int32_t n_chunks,
    int32_t n_k,
    int32_t n_v,
    float scale,
    int32_t nk_mat_stride,
    void* stream)
{
    if (n_chunks <= 0 || n_k <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(n_chunks) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_sch", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy128_prep_schur)(
            block_dim, _xe_s,
            kk_in, qk_in, g_cum_in, beta_in,
            qk_causal_out, t16_even_out, t16_odd_out, neg_b16_out, neg_b32_out, neg_b64_out,
            n_chunks, n_k, n_v, scale, nk_mat_stride);
    });
}

void xengine_launch_qwen4_gdn_wy128_schur_wu_cube(
    void* zero128,
    void* t16_even,
    void* t16_odd,
    void* neg_b16,
    void* neg_b32,
    void* neg_b64,
    void* k_beta,
    void* v_beta,
    void* w_out,
    void* u_out,
    int32_t num_mats,
    void* stream)
{
    if (num_mats <= 0) return;
    int64_t max_aic = static_cast<int64_t>(g_max_aiv_cores / 2);
    if (max_aic <= 0) max_aic = 20;
    uint32_t block_dim = static_cast<uint32_t>(num_mats < max_aic ? num_mats : max_aic);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_cwu", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy128_schur_wu_cube)(
            block_dim, _xe_s,
            zero128, t16_even, t16_odd, neg_b16, neg_b32, neg_b64,
            k_beta, v_beta, w_out, u_out,
            num_mats);
    });
}

void xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube(
    void* zero128,
    void* eye64,
    void* g_diag16,
    void* w_neg,
    void* u,
    void* k_decay,
    void* s_in,
    void* s_all,
    void* p_loc,
    int32_t n_chunks,
    int32_t n_v,
    int32_t blk_sz,
    void* stream)
{
    if (n_chunks <= 0 || n_v <= 0 || blk_sz <= 0) return;
    int64_t total = static_cast<int64_t>(n_chunks / blk_sz) * n_v;
    if (total <= 0) return;
    int64_t max_aic = static_cast<int64_t>(g_max_aiv_cores / 2);
    if (max_aic <= 0) max_aic = 20;
    uint32_t block_dim = static_cast<uint32_t>(total < max_aic ? total : max_aic);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_mbr", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy128_mb_blk_reduce_cube)(
            block_dim, _xe_s,
            zero128, eye64, g_diag16, w_neg, u, k_decay, s_in, s_all, p_loc,
            n_chunks, n_v, blk_sz);
    });
}

void xengine_launch_qwen4_gdn_wy128_blk_scan_cube(
    void* eye64,
    void* p_loc,
    void* s_all,
    void* s_in,
    int32_t n_chunks,
    int32_t n_v,
    int32_t blk_sz,
    void* stream)
{
    if (n_chunks <= 0 || n_v <= 0 || blk_sz <= 0) return;
    if ((n_chunks / blk_sz) <= 1) return;
    int64_t max_aic = static_cast<int64_t>(g_max_aiv_cores / 2);
    if (max_aic <= 0) max_aic = 20;
    uint32_t block_dim = static_cast<uint32_t>(n_v < max_aic ? n_v : max_aic);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_bsc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy128_blk_scan_cube)(
            block_dim, _xe_s,
            eye64, p_loc, s_all, s_in,
            n_chunks, n_v, blk_sz);
    });
}

void xengine_launch_qwen4_gdn_wy128_prop_vny_cube(
    void* eye64,
    void* w_neg,
    void* u,
    void* q_decay,
    void* qkc,
    void* p_loc,
    void* s_all,
    void* y_out,
    int32_t n_chunks,
    int32_t n_v,
    int32_t blk_sz,
    void* stream)
{
    if (n_chunks <= 0 || n_v <= 0 || blk_sz <= 0) return;
    int64_t total = static_cast<int64_t>(n_chunks / blk_sz) * n_v;
    if (total <= 0) return;
    int64_t max_aic = static_cast<int64_t>(g_max_aiv_cores / 2);
    if (max_aic <= 0) max_aic = 20;
    uint32_t block_dim = static_cast<uint32_t>(total < max_aic ? total : max_aic);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_vny", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy128_prop_vny_cube)(
            block_dim, _xe_s,
            eye64, w_neg, u, q_decay, qkc, p_loc, s_all, y_out,
            n_chunks, n_v, blk_sz);
    });
}

void xengine_launch_qwen4_gdn_wy_pack_2x2_tril(
    void* l0,
    void* l1,
    void* off,
    void* dst_even,
    void* dst_odd,
    int32_t num_mats,
    int32_t S,
    void* stream)
{
    if (num_mats <= 0 || S <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_mats);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_2x2", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_pack_2x2_tril)(
            block_dim, _xe_s,
            l0, l1, off, dst_even, dst_odd, num_mats, S);
    });
}

void xengine_launch_qwen4_gdn_wy_unpack_add(
    void* y1,
    void* y2,
    void* y_out,
    int32_t n_chunks,
    int32_t n_v,
    void* stream)
{
    if (n_chunks <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(n_chunks) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_unp", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_unpack_add)(
            block_dim, _xe_s,
            y1, y2, y_out, n_chunks, n_v);
    });
}

void xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated(
    void* y1,
    void* y2,
    void* qkvzba,
    void* norm_w,
    void* out,
    void* chunk_meta,
    int32_t valid_tokens,
    int32_t n_chunks,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    void* stream)
{
    if (valid_tokens <= 0 || n_chunks <= 0 || n_v <= 0) return;
    int32_t active_chunks = (chunk_meta != nullptr) ? n_chunks : ((valid_tokens + 127) / 128);
    if (active_chunks > n_chunks) active_chunks = n_chunks;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(active_chunks) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_wy_urn", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_wy_unpack_add_rmsnorm_gated)(
            block_dim, _xe_s,
            y1, y2, qkvzba, norm_w, out, chunk_meta,
            valid_tokens, n_chunks, n_v, conv_dim, proj_dim, eps, gate_is_sigmoid);
    });
}

void xengine_launch_qwen4_gdn_rmsnorm_gated(
    void* y,
    void* qkvzba,
    void* norm_w,
    void* out,
    int32_t num_rows,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    float eps,
    int32_t gate_is_sigmoid,
    void* stream)
{
    if (num_rows <= 0 || n_v <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_v);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gdn_rn", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_gdn_rmsnorm_gated)(
            block_dim, _xe_s,
            y, qkvzba, norm_w, out, num_rows, n_v, conv_dim, proj_dim, eps, gate_is_sigmoid);
    });
}

void xengine_launch_qwen4_qsa_prologue(
    void* qkv_idx,
    void* q_norm_w,
    void* k_norm_w,
    void* idx_q_norm_w,
    void* idx_k_norm_w,
    void* cos_sin,
    void* positions,
    void* slot_mapping,
    void* qsl,
    void* req_slots,
    void* q_out,
    void* gate_out,
    void* idx_q_out,
    void* k_cache,
    void* v_cache,
    void* idx_k_tails,
    void* save_idx_k_tails,
    void* idx_k_comp_cache,
    int32_t num_seqs,
    int32_t num_rows,
    int32_t n_q,
    int32_t n_kv,
    int64_t kv_head_stride,
    int32_t qkv_idx_dim,
    float eps,
    int32_t is_decode,
    int32_t has_save,
    void* stream)
{
    if (num_rows <= 0 || num_seqs <= 0) return;
    uint32_t bd_rows = xengine_clamp_block_dim(num_rows);
    uint32_t bd_qsa_pf = xengine_clamp_block_dim((num_rows + 3) / 4);
    uint32_t bd_tiles = xengine_clamp_block_dim((num_rows + 15) / 16);
    uint32_t bd_seqs = xengine_clamp_block_dim(num_seqs);
    int32_t idx_k_col_off = n_q * 512 + n_kv * 512 + 512;
    bool use_qsa_pf = (num_rows >= 32 && n_q >= 1 && n_q <= 4 && n_kv >= 1 && n_kv <= 2 &&
                       qkv_idx_dim > 0 && qkv_idx_dim <= 3072 && (qkv_idx_dim % 16) == 0);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_qsa_pr", [=](aclrtStream _xe_s) {
        if (use_qsa_pf) {
            ACLRT_LAUNCH_KERNEL(qwen4_qsa_qkv_norm_rope_scatter_prefill)(
                bd_qsa_pf, _xe_s,
                qkv_idx, q_norm_w, k_norm_w, idx_q_norm_w, cos_sin, positions, slot_mapping,
                q_out, gate_out, idx_q_out, k_cache, v_cache, num_rows, n_q, n_kv, kv_head_stride,
                qkv_idx_dim, eps);
        } else {
            ACLRT_LAUNCH_KERNEL(qwen4_qsa_qkv_norm_rope_scatter)(
                bd_rows, _xe_s,
                qkv_idx, q_norm_w, k_norm_w, idx_q_norm_w, cos_sin, positions, slot_mapping,
                q_out, gate_out, idx_q_out, k_cache, v_cache, num_rows, n_q, n_kv, kv_head_stride,
                qkv_idx_dim, eps);
        }
        if (!is_decode && !has_save && num_rows >= 32 && num_seqs <= 512) {
            ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_k_compress_prefill_fwd)(
                bd_tiles, _xe_s,
                qkv_idx, idx_k_norm_w, cos_sin, positions, slot_mapping, qsl, req_slots,
                idx_k_tails, idx_k_comp_cache,
                num_seqs, num_rows, qkv_idx_dim, idx_k_col_off, eps);
            ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_k_compress_prefill_tail)(
                bd_seqs, _xe_s,
                qkv_idx, positions, slot_mapping, qsl, req_slots, idx_k_tails,
                num_seqs, qkv_idx_dim, idx_k_col_off);
        } else {
            ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_k_compress)(
                bd_seqs, _xe_s,
                qkv_idx, idx_k_norm_w, cos_sin, positions, slot_mapping, qsl, req_slots,
                idx_k_tails, save_idx_k_tails, idx_k_comp_cache,
                num_seqs, qkv_idx_dim, idx_k_col_off, eps, is_decode, has_save);
        }
    });
}

void xengine_launch_qwen4_qsa_idx_score(
    void* idx_q,
    void* idx_k_comp,
    void* block_table,
    void* positions,
    void* tok_to_seq,
    void* min_pos,
    void* scores_out,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_blks,
    int32_t has_min_pos,
    void* stream)
{
    if (num_rows <= 0 || max_blks <= 0) return;
    int32_t n_tiles = (max_blks + 63) / 64;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_tiles);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_idx_sc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_idx_score)(
            block_dim, _xe_s,
            idx_q, idx_k_comp, block_table, positions, tok_to_seq, min_pos, scores_out,
            num_rows, max_pages, max_blks, has_min_pos);
    });
}

void xengine_launch_qwen4_qsa_tile_mean_idx_q(
    void* idx_q,
    void* tile_begs,
    void* tile_lens,
    void* out,
    int32_t num_tiles,
    void* stream)
{
    if (num_tiles <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_tiles);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_idx_tm", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_tile_mean_idx_q)(
            block_dim, _xe_s,
            idx_q, tile_begs, tile_lens, out, num_tiles);
    });
}

void xengine_launch_qwen4_qsa_cube_idx_score_epilogue(
    void* dots,
    void* max_pos,
    void* min_pos,
    void* scores_out,
    int32_t num_rows,
    int32_t num_blks,
    int32_t has_min_pos,
    void* stream)
{
    if (num_rows <= 0 || num_blks <= 0) return;
    int32_t tile_b = 1024;
    while (tile_b > 64) {
        int64_t n_col = (static_cast<int64_t>(num_blks) + tile_b - 1) / tile_b;
        if (static_cast<int64_t>(num_rows) * n_col >= 40) break;
        tile_b >>= 1;
    }
    int64_t n_col_tiles = (static_cast<int64_t>(num_blks) + tile_b - 1) / tile_b;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_col_tiles);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_idx_epi", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_cube_idx_score_epilogue)(
            block_dim, _xe_s,
            dots, max_pos, min_pos, scores_out,
            num_rows, num_blks, tile_b, has_min_pos);
    });
}

void xengine_launch_qwen4_qsa_sort_int32_rows(
    void* inp,
    void* out,
    int32_t num_rows,
    int32_t k_len,
    void* stream)
{
    if (num_rows <= 0 || k_len <= 0 || k_len > 1024) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_qsa_st", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_sort_int32_rows)(
            block_dim, _xe_s,
            inp, out, num_rows, k_len);
    });
}

void xengine_launch_qwen4_qsa_gather_sparse_kv(
    void* k_cache,
    void* v_cache,
    void* block_table,
    void* positions,
    void* tok_to_seq,
    void* sparse_blks,
    void* k_out,
    void* v_out,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t out_kv_stride,
    void* stream)
{
    if (num_rows <= 0 || max_sparse_blks <= 0) return;
    int32_t n_chunks = (max_sparse_blks + 31) / 32;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * n_chunks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_qsa_gt", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_gather_sparse_kv)(
            block_dim, _xe_s,
            k_cache, v_cache, block_table, positions, tok_to_seq, sparse_blks, k_out, v_out,
            num_rows, max_pages, max_sparse_blks, out_kv_stride);
    });
}

void xengine_launch_qwen4_qsa_paged_gqa_fwd(
    void* q,
    void* gate,
    void* k_cache,
    void* v_cache,
    void* block_table,
    void* positions,
    void* tok_to_seq,
    void* sparse_blks,
    void* out,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    float sm_scale,
    void* stream)
{
    if (num_rows <= 0 || Hq <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gqa_fw", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_fwd)(
            block_dim, _xe_s,
            q, gate, k_cache, v_cache, block_table, positions, tok_to_seq, sparse_blks, out,
            num_rows, Hq, max_pages, max_sparse_blks, sm_scale);
    });
}

void xengine_launch_qwen4_qsa_paged_gqa_splitk(
    void* q,
    void* gate,
    void* k_cache,
    void* v_cache,
    void* block_table,
    void* positions,
    void* tok_to_seq,
    void* sparse_blks,
    void* part_o,
    void* part_m,
    void* part_l,
    void* out,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t num_splits,
    float sm_scale,
    void* stream)
{
    if (num_rows <= 0 || Hq <= 0 || num_splits <= 0) return;
    uint32_t bd_red = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * Hq);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gqa_sk", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_splitk)(
            static_cast<uint32_t>(num_rows * num_splits), _xe_s,
            q, k_cache, v_cache, block_table, positions, tok_to_seq, sparse_blks,
            part_o, part_m, part_l,
            num_rows, Hq, max_pages, max_sparse_blks, num_splits, sm_scale);
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_paged_gqa_splitk_reduce)(
            bd_red, _xe_s,
            part_o, part_m, part_l, gate, out, num_rows, Hq, num_splits);
    });
}

void xengine_launch_qwen4_qsa_sigmoid_gate_mul(
    void* attn_out, void* gate, void* out, int32_t total_elems, void* stream)
{
    if (total_elems <= 0) return;
    int32_t n_tiles = (total_elems + 2047) / 2048;
    uint32_t block_dim = xengine_clamp_block_dim(n_tiles);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_sig_gm", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_sigmoid_gate_mul)(
            block_dim, _xe_s, attn_out, gate, out, total_elems);
    });
}

void xengine_launch_qwen4_router_softmax_topk8_shared(
    void* router_shared,
    void* topk_w,
    void* topk_ids,
    void* shared_gate,
    void* shared_act,
    int32_t num_rows,
    int32_t num_experts,
    int32_t top_k,
    int32_t sh_inter,
    int32_t row_stride,
    void* stream)
{
    if (num_rows <= 0) return;
    if (((num_experts == 256 && num_rows >= 768) || (num_experts == 512 && num_rows > 512))
        && top_k > 0 && top_k <= 16 && sh_inter > 0 && sh_inter <= 640
        && row_stride >= num_experts + 1 + 2 * sh_inter && row_stride <= 1024) {
        int32_t max_blocks = (num_rows + 1) / 2;
        uint32_t block_dim = xengine_clamp_block_dim(max_blocks);
        XENGINE_DISPATCH_STREAM(stream, "xe_q4_rtr_pf", [=](aclrtStream _xe_s) {
            ACLRT_LAUNCH_KERNEL(qwen4_router_softmax_topk8_shared_prefill)(
                block_dim, _xe_s,
                router_shared, topk_w, topk_ids, shared_gate, shared_act,
                num_rows, num_experts, top_k, sh_inter, row_stride);
        });
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(num_rows);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_rtr", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_router_softmax_topk8_shared)(
            block_dim, _xe_s,
            router_shared, topk_w, topk_ids, shared_gate, shared_act,
            num_rows, num_experts, top_k, sh_inter, row_stride);
    });
}

void xengine_launch_qwen4_batch_rollback_states(
    void* ssm_states,
    void* save_ssm,
    void* conv_states,
    void* save_conv,
    void* idx_k_tails,
    void* save_idx_k,
    void* ple_conv,
    void* save_ple_conv,
    void* ple_hist,
    void* save_ple_hist,
    void* dst_slots,
    void* src_slots,
    int32_t num_rb,
    int32_t n_gdn_layers,
    int32_t n_qsa_layers,
    int32_t max_slots_state,
    int32_t max_slots_save,
    int32_t n_v,
    int32_t conv_dim,
    int32_t hc_hidden,
    void* stream)
{
    if (num_rb <= 0) return;
    int64_t total = static_cast<int64_t>(num_rb) * (n_gdn_layers + 1);
    uint32_t block_dim = xengine_clamp_block_dim(total);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_rb", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_batch_rollback_states)(
            block_dim, _xe_s,
            ssm_states, save_ssm, nullptr, conv_states, save_conv, idx_k_tails, save_idx_k,
            ple_conv, save_ple_conv, ple_hist, save_ple_hist, dst_slots, src_slots,
            num_rb, n_gdn_layers, n_qsa_layers, max_slots_state, max_slots_save, max_slots_save,
            n_v, conv_dim, hc_hidden);
    });
}

void xengine_launch_qwen4_batch_rollback_states_delta(
    void* ssm_states,
    void* save_ssm,
    void* save_ssm_deltas,
    void* conv_states,
    void* save_conv,
    void* idx_k_tails,
    void* save_idx_k,
    void* ple_conv,
    void* save_ple_conv,
    void* ple_hist,
    void* save_ple_hist,
    void* dst_slots,
    void* src_slots,
    int32_t num_rb,
    int32_t n_gdn_layers,
    int32_t n_qsa_layers,
    int32_t max_slots_state,
    int32_t max_slots_save,
    int32_t max_slots_save_ssm,
    int32_t n_v,
    int32_t conv_dim,
    int32_t hc_hidden,
    void* stream)
{
    if (num_rb <= 0) return;
    int64_t total = static_cast<int64_t>(num_rb) * (static_cast<int64_t>(n_gdn_layers) * (n_v + 1) + 1);
    uint32_t block_dim = xengine_clamp_block_dim(total);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_rbd", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_batch_rollback_states)(
            block_dim, _xe_s,
            ssm_states, save_ssm, save_ssm_deltas, conv_states, save_conv, idx_k_tails, save_idx_k,
            ple_conv, save_ple_conv, ple_hist, save_ple_hist, dst_slots, src_slots,
            num_rb, n_gdn_layers, n_qsa_layers, max_slots_state, max_slots_save, max_slots_save_ssm,
            n_v, conv_dim, hc_hidden);
    });
}

void xengine_launch_qwen4_moe_unpermute_add_shared(
    void* dn,
    void* row_idx,
    void* topk_w,
    void* shared_partial,
    void* shared_gate,
    void* out,
    int32_t num_tokens,
    int32_t rows_pad,
    int32_t dn_rows,
    int32_t top_k,
    int32_t hidden,
    void* stream)
{
    if (num_tokens <= 0 || rows_pad < num_tokens || hidden <= 0 || (hidden % 16) != 0 ||
        top_k <= 0 || top_k > 64) {
        return;
    }
    int32_t tile_cols = hidden;
    while (tile_cols > 2048 && (tile_cols % 2) == 0 && ((tile_cols / 2) % 16) == 0) {
        tile_cols >>= 1;
    }
    if (tile_cols > 2048) {
        tile_cols = ((hidden % 1024) == 0)
            ? 1024
            : (((hidden % 512) == 0) ? 512 : (((hidden % 256) == 0) ? 256 : 64));
    }
    int64_t max_aiv = static_cast<int64_t>(g_max_aiv_cores > 0 ? g_max_aiv_cores : 48);
    while (tile_cols >= 512 && (tile_cols % 2) == 0 && ((tile_cols / 2) % 16) == 0 &&
           static_cast<int64_t>(rows_pad) * (hidden / (tile_cols / 2)) <= max_aiv) {
        tile_cols >>= 1;
    }
    int64_t total_tasks = static_cast<int64_t>(rows_pad) * (hidden / tile_cols);
    uint32_t block_dim = xengine_clamp_block_dim(total_tasks);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_moe_unp", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_moe_unpermute_add_shared)(
            block_dim,
            _xe_s,
            dn,
            row_idx,
            topk_w,
            shared_partial,
            shared_gate,
            out,
            num_tokens,
            rows_pad,
            dn_rows,
            top_k,
            hidden,
            tile_cols);
    });
}

void xengine_launch_qwen4_qsa_gather_contig_kv(
    void* k_cache,
    void* v_cache,
    void* block_table,
    void* positions,
    void* k_out,
    void* v_out,
    void* mask_out,
    int32_t num_seqs,
    int32_t bt_stride,
    int32_t max_contig_pages,
    int32_t num_kv_pages,
    int32_t row_stride,
    void* stream)
{
    if (num_seqs <= 0 || bt_stride <= 0 || max_contig_pages <= 0 || num_kv_pages <= 0 ||
        row_stride <= 0) {
        return;
    }
    uint32_t block_dim = static_cast<uint32_t>(g_max_aiv_cores > 0 ? g_max_aiv_cores : 48);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_gath_ckv", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_qsa_gather_contig_kv)(
            block_dim,
            _xe_s,
            k_cache,
            v_cache,
            block_table,
            positions,
            k_out,
            v_out,
            mask_out,
            num_seqs,
            bt_stride,
            max_contig_pages,
            num_kv_pages,
            row_stride);
    });
}

void xengine_launch_qwen4_mtp_fuse_streams(
    void* fc_emb, void* fc_hid, void* out, int32_t num_rows, int32_t hidden_size, void* stream)
{
    if (num_rows <= 0 || hidden_size <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(num_rows) * 4);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_mtp_fs", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_mtp_fuse_streams)(
            block_dim, _xe_s, fc_emb, fc_hid, out, num_rows, hidden_size);
    });
}

void xengine_launch_qwen4_mtp_idx_k_tail_copy(
    void* tails, void* saved, void* req_slots, int32_t num_seqs, int32_t restore_mode, void* stream)
{
    if (num_seqs <= 0) return;
    uint32_t block_dim = xengine_clamp_block_dim(num_seqs);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_mtp_tc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_mtp_idx_k_tail_copy)(
            block_dim, _xe_s,
            tails, saved, req_slots, num_seqs, restore_mode);
    });
}

void xengine_launch_qwen4_stage_verify_rollback_mtp(
    void* out_tokens,
    void* token_ids,
    void* positions,
    void* req_slots,
    void* qsl,
    void* runner_bt,
    void* rb_dst,
    void* rb_src,
    void* mtp_tokens,
    void* mtp_positions,
    void* mtp_req_slots,
    void* mtp_slot_mapping,
    void* mtp_row_seq_ids,
    void* mtp_accept_src_rows,
    void* mtp_qsl,
    void* mtp_bt,
    void* mtp_batch_last_rows,
    void* mtp_tail_req_slots,
    void* mtp_tail_positions,
    void* mtp_tail_slot_mapping,
    int32_t num_seqs,
    int32_t mtp_bucket,
    int32_t total_verify_rows,
    int32_t k_draft,
    int32_t bt_stride,
    int32_t active_pages,
    int32_t page_block_tokens,
    int32_t dummy_slot,
    int32_t dummy_kv_page,
    int32_t tail_stride,
    void* stream)
{
    if (num_seqs <= 0 || mtp_bucket < num_seqs) return;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_stg_vm", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_stage_verify_rollback_mtp)(
            1u,
            _xe_s,
            out_tokens,
            token_ids,
            positions,
            req_slots,
            qsl,
            runner_bt,
            rb_dst,
            rb_src,
            mtp_tokens,
            mtp_positions,
            mtp_req_slots,
            mtp_slot_mapping,
            mtp_row_seq_ids,
            mtp_accept_src_rows,
            mtp_qsl,
            mtp_bt,
            mtp_batch_last_rows,
            mtp_tail_req_slots,
            mtp_tail_positions,
            mtp_tail_slot_mapping,
            num_seqs,
            mtp_bucket,
            total_verify_rows,
            k_draft,
            bt_stride,
            active_pages,
            page_block_tokens,
            dummy_slot,
            dummy_kv_page,
            tail_stride);
    });
}

void xengine_launch_qwen4_unpack_step_inputs(
    void* host_packed_i32,
    void* packed_i32,
    void* token_ids,
    void* positions,
    void* req_slots,
    void* slots_i64,
    void* qsl,
    void* tok_to_seq,
    void* block_table,
    void* slot_mapping,
    void* sample_rows,
    int32_t host_pack_bytes,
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
    int32_t flags,
    void* stream)
{
    if (total_tokens <= 0 || num_seqs <= 0) return;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_unp_in", [=](aclrtStream _xe_s) {
        if (host_packed_i32 != nullptr && host_pack_bytes > 0) {
            size_t nbytes = static_cast<size_t>(host_pack_bytes);
            aclrtMemcpyAsync(packed_i32, nbytes, host_packed_i32, nbytes, ACL_MEMCPY_HOST_TO_DEVICE, _xe_s);
        }
        ACLRT_LAUNCH_KERNEL(qwen4_unpack_step_inputs)(
            1u,
            _xe_s,
            packed_i32,
            token_ids,
            positions,
            req_slots,
            slots_i64,
            qsl,
            tok_to_seq,
            block_table,
            slot_mapping,
            sample_rows,
            total_tokens,
            copy_rows,
            num_seqs,
            copy_seqs,
            active_pages,
            bt_stride,
            bt_pack_stride,
            page_block_tokens,
            dummy_slot,
            dummy_kv_page,
            off_pos,
            off_rs,
            off_qsl,
            off_sr,
            off_bt,
            num_sample_pack,
            sample_pad_len,
            flags);
    });
}

void xengine_launch_qwen4_stage_prefill_mtp(
    void* out_tokens,
    void* runner_tokens,
    void* runner_positions,
    void* runner_req_slots,
    void* runner_slot_mapping,
    void* runner_tok_to_seq,
    void* runner_qsl,
    void* runner_bt,
    void* slot_last_tok,
    void* mtp_tokens,
    void* mtp_positions,
    void* mtp_req_slots,
    void* mtp_slot_mapping,
    void* mtp_row_seq_ids,
    void* mtp_qsl,
    void* mtp_bt,
    void* mtp_batch_last_rows,
    void* mtp_tail_req_slots,
    void* mtp_tail_positions,
    void* mtp_tail_slot_mapping,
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
    int32_t tail_stride,
    void* stream)
{
    if (num_seqs <= 0 || p_seq_b < num_seqs || total_tokens <= 0) return;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_stg_pm", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_stage_prefill_mtp)(
            1u,
            _xe_s,
            out_tokens,
            runner_tokens,
            runner_positions,
            runner_req_slots,
            runner_slot_mapping,
            runner_tok_to_seq,
            runner_qsl,
            runner_bt,
            slot_last_tok,
            mtp_tokens,
            mtp_positions,
            mtp_req_slots,
            mtp_slot_mapping,
            mtp_row_seq_ids,
            mtp_qsl,
            mtp_bt,
            mtp_batch_last_rows,
            mtp_tail_req_slots,
            mtp_tail_positions,
            mtp_tail_slot_mapping,
            num_seqs,
            p_seq_b,
            total_tokens,
            p_rows_b,
            k_draft,
            bt_stride,
            active_pages,
            page_block_tokens,
            dummy_slot,
            dummy_kv_page,
            tail_stride);
    });
}

void xengine_launch_qwen4_pack_step_outputs(
    void* out_tokens,
    void* out_logprobs,
    void* draft_tokens,
    void* packed_out,
    void* host_packed_out,
    int32_t num_out,
    int32_t num_seqs,
    int32_t k_draft,
    int32_t draft_stride,
    void* stream)
{
    if (num_out <= 0 || num_seqs <= 0 || k_draft <= 0) return;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_pk_out", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_pack_step_outputs)(
            1u,
            _xe_s,
            out_tokens,
            out_logprobs,
            draft_tokens,
            packed_out,
            num_out,
            num_seqs,
            k_draft,
            draft_stride);
        if (host_packed_out != nullptr) {
            size_t nbytes = static_cast<size_t>(2 * num_out + k_draft * num_seqs) * sizeof(int32_t);
            aclrtMemcpyAsync(host_packed_out, nbytes, packed_out, nbytes, ACL_MEMCPY_DEVICE_TO_HOST, _xe_s);
        }
    });
}

void xengine_launch_qwen4_mix_w8a8_moe(
    void* x,
    void* topk_ids,
    void* topk_w,
    void* shared_partial,
    void* shared_gate,
    void* w13_nz,
    void* w13_sc,
    void* w2_nz,
    void* w2_sc,
    void* peer_ptrs,
    void* epoch,
    void* x_i8,
    void* x_sc,
    void* slot_eid,
    void* slot_cnt,
    void* slot_tok,
    void* slot_xsc,
    void* tok_map,
    void* num_act,
    void* route_ws,
    void* a13_zz,
    void* c13_i32,
    void* a2_zz,
    void* a2_sc,
    void* c2_i32,
    void* y_local,
    void* moe_out,
    void* hyper,
    void* inj,
    void* next_w,
    void* next_h_norm,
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
    float eps,
    void* stream)
{
    if (T <= 0 || H <= 0 || I <= 0) return;
    uint32_t cube_blocks = static_cast<uint32_t>(g_max_aiv_cores / 2);
    if (cube_blocks == 0) cube_blocks = 20;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_moe", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_mix_w8a8_moe)(
            cube_blocks,
            _xe_s,
            x,
            topk_ids,
            topk_w,
            shared_partial,
            shared_gate,
            w13_nz,
            w13_sc,
            w2_nz,
            w2_sc,
            peer_ptrs,
            epoch,
            x_i8,
            x_sc,
            slot_eid,
            slot_cnt,
            slot_tok,
            slot_xsc,
            tok_map,
            num_act,
            route_ws,
            a13_zz,
            c13_i32,
            a2_zz,
            a2_sc,
            c2_i32,
            y_local,
            moe_out,
            hyper,
            inj,
            next_w,
            next_h_norm,
            T,
            H,
            I,
            rank,
            world_size,
            e_lo,
            E_loc,
            top_k,
            max_slots,
            has_shared,
            do_p2p_ar,
            use_mc_p2p,
            eps);
    });
}

void xengine_launch_qwen4_mix_w8a8_moe_prefill(
    void* x,
    void* topk_ids,
    void* topk_w,
    void* shared_partial,
    void* shared_gate,
    void* w13_nz,
    void* w13_sc,
    void* w2_nz,
    void* w2_sc,
    void* x_i8,
    void* x_sc,
    void* slot_eid,
    void* slot_cnt,
    void* slot_xsc,
    void* tok_map,
    void* num_act,
    void* route_ws,
    void* a13_zz,
    void* c13_i32,
    void* a2_zz,
    void* a2_sc,
    void* c2_i32,
    void* moe_out,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t e_lo,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t has_shared,
    void* stream)
{
    if (T <= 0 || H <= 0 || I <= 0) return;
    uint32_t cube_blocks = static_cast<uint32_t>(g_max_aiv_cores / 2);
    if (cube_blocks == 0) cube_blocks = 20;
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_moe_pf", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_mix_w8a8_moe_prefill)(
            cube_blocks,
            _xe_s,
            x,
            topk_ids,
            topk_w,
            shared_partial,
            shared_gate,
            w13_nz,
            w13_sc,
            w2_nz,
            w2_sc,
            x_i8,
            x_sc,
            slot_eid,
            slot_cnt,
            slot_xsc,
            tok_map,
            num_act,
            route_ws,
            a13_zz,
            c13_i32,
            a2_zz,
            a2_sc,
            c2_i32,
            moe_out,
            T,
            H,
            I,
            e_lo,
            E_loc,
            top_k,
            max_slots,
            has_shared);
    });
}

void xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm(
    void* local_in,
    void* peer_ptrs,
    void* epoch,
    void* hyper,
    void* inj,
    void* next_w,
    void* next_h_norm,
    int32_t T,
    int32_t H,
    int32_t rank,
    int32_t world_size,
    float eps,
    void* stream)
{
    if (T <= 0 || H <= 0 || world_size <= 1) return;
    uint32_t block_dim = static_cast<uint32_t>(world_size);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_p2p_hc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_p2p_ar_hc_combine_rmsnorm)(
            block_dim,
            _xe_s,
            local_in,
            peer_ptrs,
            epoch,
            hyper,
            inj,
            next_w,
            next_h_norm,
            T,
            H,
            rank,
            world_size,
            eps);
    });
}

void xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc(
    void* local_in,
    void* peer_ptrs,
    void* epoch,
    void* hyper,
    void* inj,
    void* next_w,
    void* next_h_norm,
    int32_t local_rows,
    int32_t H,
    int32_t rank,
    int32_t world_size,
    float eps,
    void* stream)
{
    if (local_rows <= 0 || H <= 0 || world_size <= 1) return;
    int32_t k_sub = xengine_p2p_mc_k_sub(world_size);
    uint32_t block_dim = static_cast<uint32_t>(world_size * k_sub);
    XENGINE_DISPATCH_STREAM(stream, "xe_q4_p2p_rshc", [=](aclrtStream _xe_s) {
        ACLRT_LAUNCH_KERNEL(qwen4_p2p_rs_hc_combine_rmsnorm_mc)(
            block_dim,
            _xe_s,
            local_in,
            peer_ptrs,
            epoch,
            hyper,
            inj,
            next_w,
            next_h_norm,
            local_rows,
            H,
            rank,
            world_size,
            k_sub,
            eps);
    });
}

void xengine_launch_indexer_relu_wsum_bf16(
    void* raw_sc,
    void* w_idx,
    void* out_scores,
    int32_t rows,
    int32_t H_loc,
    int32_t N_c,
    float weight_scale,
    void* stream)
{
    if (rows <= 0 || H_loc <= 0 || N_c <= 0) {
        return;
    }
    int64_t n_tiles = (static_cast<int64_t>(N_c) + 4095) / 4096;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(rows) * n_tiles);
    ACLRT_LAUNCH_KERNEL(dsv41_indexer_relu_wsum_bf16)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        raw_sc,
        w_idx,
        out_scores,
        rows,
        H_loc,
        N_c,
        weight_scale);
}

void xengine_launch_indexer_topk_slots_f32(
    void* scores,
    void* cand_mask,
    void* comp_lens,
    void* row_seq_ids,
    void* mla_bt,
    void* out_topk,
    int32_t rows,
    int32_t N_c,
    int32_t cand_stride,
    int32_t bt_width,
    int32_t lat_pp,
    int32_t mla_arena_base,
    int32_t out_stride,
    int32_t out_col_off,
    int32_t K,
    void* stream)
{
    if (rows <= 0 || K <= 0 || lat_pp <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(rows));
    ACLRT_LAUNCH_KERNEL(dsv41_indexer_topk_slots_f32)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        scores,
        cand_mask,
        comp_lens,
        row_seq_ids,
        mla_bt,
        out_topk,
        rows,
        N_c,
        cand_stride,
        bt_width,
        lat_pp,
        mla_arena_base,
        out_stride,
        out_col_off,
        K);
}

void xengine_launch_rmsnorm_bf16(
    void* x,
    void* weight,
    void* out,
    int32_t M,
    int32_t H,
    float eps,
    void* stream)
{
    if (M <= 0 || H <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(M);
    ACLRT_LAUNCH_KERNEL(dsv41_rmsnorm_bf16)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x,
        weight,
        out,
        M,
        H,
        eps);
}

void xengine_launch_swiglu_limited_bf16(
    void* gate_up,
    void* out,
    int32_t M,
    int32_t I,
    float limit,
    void* stream)
{
    if (M <= 0 || I <= 0) {
        return;
    }
    int64_t chunks = (static_cast<int64_t>(I) + 2047) / 2048;
    uint32_t block_dim = xengine_clamp_block_dim(static_cast<int64_t>(M) * chunks);
    ACLRT_LAUNCH_KERNEL(dsv41_swiglu_limited_bf16)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        gate_up,
        out,
        M,
        I,
        limit);
}

void xengine_launch_dynamic_quant_i8(
    void* x,
    void* qx,
    void* scale,
    int32_t M,
    int32_t K,
    void* stream)
{
    if (M <= 0 || K <= 0) {
        return;
    }
    uint32_t block_dim = xengine_clamp_block_dim(M);
    ACLRT_LAUNCH_KERNEL(dsv41_dynamic_quant_i8)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x,
        qx,
        scale,
        M,
        K);
}

void xengine_launch_cube_bf16_gemm(
    void* a,
    void* b,
    void* c,
    int32_t batch,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t out_f32,
    void* stream)
{
    if (batch <= 0 || M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    int64_t m_tiles = (static_cast<int64_t>(M) + 127) / 128;
    int64_t n_tiles = (static_cast<int64_t>(N) + 127) / 128;
    int64_t total_tasks = static_cast<int64_t>(batch) * m_tiles * n_tiles;
    int64_t max_aic = static_cast<int64_t>(g_max_aiv_cores / 2);
    if (max_aic <= 0) {
        max_aic = 20;
    }
    uint32_t block_dim = static_cast<uint32_t>(total_tasks < max_aic ? total_tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(dsv41_cube_bf16_gemm)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        a,
        b,
        c,
        batch,
        M,
        N,
        K,
        trans_b,
        out_f32);
}

void xengine_launch_mix_w8a8_gemm(
    void* x_i8,
    void* w_i8,
    void* x_sc,
    void* w_sc,
    void* ws_i32,
    void* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t trans_b,
    int32_t w_sc_is_bf16,
    void* stream)
{
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    int64_t m_tiles = (static_cast<int64_t>(M) + 63) / 64;
    int64_t n_tiles = (static_cast<int64_t>(N) + 127) / 128;
    int64_t total_tasks = m_tiles * n_tiles;
    int64_t max_aic = static_cast<int64_t>(g_max_aiv_cores / 2);
    if (max_aic <= 0) {
        max_aic = 20;
    }
    uint32_t block_dim = static_cast<uint32_t>(total_tasks < max_aic ? total_tasks : max_aic);
    ACLRT_LAUNCH_KERNEL(dsv41_mix_w8a8_gemm)(
        block_dim,
        reinterpret_cast<aclrtStream>(stream),
        x_i8,
        w_i8,
        x_sc,
        w_sc,
        ws_i32,
        out,
        M,
        N,
        K,
        trans_b,
        w_sc_is_bf16);
}
} // extern "C"
