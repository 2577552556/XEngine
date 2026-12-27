# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Huawei Ascend 910C (`torch_npu` + Ascend C + HCCS P2P + NPUGraph) runner
for Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text` / `qwen4_exp` / `qwen4_exp_text`).

Architecture & runtime highlights:
- 40 layers (`10 x [3 x GatedDeltaNet + 1 x Qwen Sparse Attention]`) + 4-stream Hyper-Connections
  + Layer-1 Per-Layer Embedding (16-head sharded n-gram + dilated k=4 d=3 conv1d) + 256-expert
  Top-8 MoE with sigmoid-gated shared expert + 1-layer QSA+MoE MTP-3 drafter.
- Custom Ascend C (`__aicore__`) kernels for HC combine+norm fusion, PLE lookup/gate/conv,
  UB-resident FP32 128x128 GDN recurrence + gated RMSNorm, QSA prologue + Block-4 indexer +
  Split-K paged GQA (dense & sparse), fused router/shared SwiGLU, and single-launch rollback.
- Full NPUGraph capture for decode buckets, ragged/uniform verify buckets, and single-replay
  batched MTP-3 drafting; Sequence-Parallel HC (`SP-HC`) with 32-core HCCS P2P on prefill.
"""

from __future__ import annotations

import contextlib
import gc
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from xengine_worker.ascend_config import (
    chunk_gdn_supported,
    fia_supports_block_size,
    qwen4_mix_w8a8_supported,
    qwen4_qsa_splitk_supported,
    qwen4_wy_cube_supported,
)
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.kernels_ascend.dsv41_ascend_ops import (
    dense_bf16_gemm,
    get_ascend_op_dispatch,
    get_ascend_ops_extension,
    set_ascend_no_aclnn_mode,
)
from xengine_worker.kernels_ascend.op_dispatch import probe_ascend_op_dispatch
from xengine_worker.kernels_ascend.hccl_collectives import (
    AscendHcclCollectives,
    init_hccl_group,
)
from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    QsaSparsePrefillPlan,
    Qwen4ApcGdnGraphCache,
    Qwen4MixMoeWorkspace,
    Qwen4WyPrefillGroup,
    build_qwen4_contig_kv_slots_i64,
    build_qwen4_neox_cos_sin_table,
    build_qwen4_qsa_sparse_prefill_plan,
    build_qwen4_wy_prefill_plan,
    cast_weight_nz,
    choose_qsa_splitk,
    get_qwen4_ascend_ops,
    qwen4_gdn_chunk_prefill_npu,
    qwen4_gdn_wy_prefill_npu,
    qwen4_moe_bf16_grouped_matmul,
    qwen4_moe_w8a8_grouped_matmul,
    qwen4_qsa_prefill_dense_fia,
    qwen4_qsa_prefill_sparse_fia,
    qwen4_qsa_prologue_multimodal,
)
from xengine_worker.models._deepseek_v41_common import stage_and_sample_stochastic_logits
from xengine_worker.models._qwen4_common import (
    DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
    QWEN4_APC_GDN_GRAPH_SEG_COUNTS,
    QWEN4_APC_GDN_NODE_TOKENS,
    QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS,
    QWEN4_WY_PREFILL_SHORT_SCAN_LIMIT,
    QWEN4_ASCEND_950_MC_P2P_AG_MAX_CHUNK_BYTES,
    QWEN4_ASCEND_950_MC_P2P_RS_MAX_CHUNK_BYTES,
    QWEN4_ASCEND_950_P2P_AR_MAX_TOTAL_BYTES,
    QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES,
    QWEN4_DECODE_GRAPH_BUCKETS,
    QWEN4_FUSED_VERIFY_MAX_MTP_K,
    QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS,
    QWEN4_LONGCTX_PREFILL_TILE_M,
    QWEN4_PACKED_D2H_MAX_K,
    QWEN4_PACKED_H2D_MAX_PAGES,
    QWEN4_PACKED_H2D_MAX_ROWS,
    QWEN4_PACKED_H2D_MAX_SEQS,
    QWEN4_PREFILL_GRAPH_BUCKETS,
    QWEN4_SHORT_KV_GQA_MAX_LEN,
    QWEN4_VERIFY_GRAPH_BUCKETS,
    Qwen4AscendPipelineSyncState,
    align_qwen4_hc_down_rows,
    build_qwen4_fused_spec_results,
    choose_qwen4_gdn_v_splits,
    classify_qwen4_fused_prefill_mtp_regime,
    classify_qwen4_fused_verify_mtp_regime,
    compute_qwen4_active_pages,
    compute_qwen4_d2h_pack_len,
    compute_qwen4_h2d_pack_layout,
    compute_qwen4_sample_capacity,
    is_qwen4_verify_graph_eligible,
    plan_qwen4_apc_gdn_segment_chunks,
    plan_qwen4_apc_gdn_wy_padded_chunks,
    plan_qwen4_longctx_prefill_tiles,
    resolve_qwen4_effective_mtp_k,
    select_qwen4_decode_bucket,
    select_qwen4_lcp_single_apc_save,
    select_qwen4_longctx_prefill_bucket,
    select_qwen4_mtp_full_bucket,
    select_qwen4_p2p_ar_mode,
    select_qwen4_prefill_bucket,
    select_qwen4_verify_graph_plan,
    select_qwen4_verify_short_kv_gqa_splits,
    should_use_qwen4_fused_apc_gdn_conv_save,
    should_use_qwen4_p2p_rs_hc_mc,
)
from xengine_worker.graph_lifecycle import GraphLifecycleRegistry, clear_named_graph_dicts
from xengine_worker.models._qwen4_ascend_weights import (
    _ApcStepPlan as _ApcStepPlan,
    _GdnWeights as _GdnWeights,
    _HcWeights as _HcWeights,
    _MoeWeights as _MoeWeights,
    _PleWeights as _PleWeights,
    _QsaWeights as _QsaWeights,
    _Qwen4AscendConfig as _Qwen4AscendConfig,
    _Qwen4AscendLaunchedStep as _Qwen4AscendLaunchedStep,
    _Qwen4LayerWeights as _Qwen4LayerWeights,
    _SafetensorReader as _SafetensorReader,
    _pad_rows_align as _pad_rows_align,
    load_qwen4_ascend_moe_weights,
)
from xengine_worker.models.qwen4_mtp_ascend import Qwen4MtpAscendDrafter
from xengine_worker.multimodal import (
    Qwen4VisionConfig,
    Qwen4VisionTower,
    SlotMultimodalState,
    load_staged_manifest,
    merge_qwen4_multimodal_prefill,
)
from xengine_worker.numa_pin import pin_process_to_device_numa
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.shm_bridge import (
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_MULTIMODAL,
    STEP_FLAG_PENALTY,
    STEP_FLAG_SAMPLING,
    SeqResult,
    ShmBridge,
    StepHeader,
    StepPlanView,
)
from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch


class Qwen4AscendStepRunner:
    """Standalone Ascend 910C (`torch_npu` + Ascend C + NPUGraph) runner for Qwen4-35B-A3B."""

    backend_name: str = "ascend"

    def __init__(
        self,
        *,
        model_dir: Path,
        rank: int,
        bridge: ShmBridge,
        dist_init_file: str,
        allreduce_name: str,
        allreduce_blocks: int,
        allreduce_threads: int,
        num_kv_pages: int,
        runtime_config: WorkerRuntimeConfig | None = None,
    ) -> None:
        del allreduce_name, allreduce_blocks, allreduce_threads
        import torch_npu

        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.runtime_config = (
            runtime_config if runtime_config is not None else WorkerRuntimeConfig.from_env()
        )
        self.ascend_cfg = self.runtime_config.ascend
        self.geometry = (
            bridge.superblock.geometry if hasattr(bridge, "superblock") else bridge.config
        )
        self.world_size = int(self.geometry.world_size)
        self.pp_size = 1
        self.is_first_pp = True
        self.is_result_rank = self.rank == 0
        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        self.max_pages_per_seq = int(self.geometry.max_pages_per_seq)
        self.page_block_tokens = int(self.geometry.page_block_tokens)
        self.num_kv_pages = int(num_kv_pages)
        self.dummy_kv_page = self.num_kv_pages
        self.dummy_slot = self.max_seqs
        self._closed = False

        if self.page_block_tokens != 16:
            raise ValueError(
                f"Qwen4AscendStepRunner requires page_block_tokens=16 (got {self.page_block_tokens})"
            )
        self.num_recurrent_checkpoints = int(self.runtime_config.num_recurrent_checkpoints)
        if self.world_size not in (1, 2, 4, 8, 16):
            raise ValueError(
                f"Qwen4AscendStepRunner requires world_size in (1, 2, 4, 8, 16) (got {self.world_size})"
            )

        self.no_aclnn = bool(self.ascend_cfg.no_aclnn)
        set_ascend_no_aclnn_mode(self.no_aclnn)
        self._op_dispatch = probe_ascend_op_dispatch(
            no_aclnn=self.no_aclnn,
            torch_npu_mod=torch_npu,
            aot_ext=None,
        )
        torch.npu.set_device(self.rank)
        torch.npu.set_compile_mode(jit_compile=False)
        self.device = torch.device("npu", self.rank)
        try:
            _dev_name = str(torch.npu.get_device_name(self.rank))
        except Exception:
            _dev_name = ""
        self._soc_version = _dev_name
        self._is_atlas_a2 = "910b" in _dev_name.lower()
        self._is_ascend_950 = _dev_name.startswith("Ascend950")
        self.use_nz_weights = (
            bool(self.ascend_cfg.use_nz_weights)
            and self._op_dispatch.nz_format_cast
            and not self._is_ascend_950
        )
        # Ascend 950 rejects allow_internal_format=True, but explicit npu_format_cast(..., 29)
        # succeeds on INT8 GMM/lm_head weights and unlocks fused npu_grouped_matmul_swiglu_quant.
        self.use_nz_int8_weights = (
            bool(self.ascend_cfg.use_nz_weights) and self._op_dispatch.nz_format_cast
        )
        torch.npu.config.allow_internal_format = self.use_nz_weights
        self._fia_allowed = not self.ascend_cfg.disable_fia
        self._fia_paged_allowed = self._fia_allowed and fia_supports_block_size(
            self.page_block_tokens, soc_version=self._soc_version
        )
        self._chunk_gdn_allowed = chunk_gdn_supported(self._soc_version)
        self._qsa_splitk_allowed = qwen4_qsa_splitk_supported(self._soc_version)
        pin_process_to_device_numa(self.rank)

        self.cfg = _Qwen4AscendConfig.from_model_dir(self.model_dir)
        self.eps = float(self.cfg.rms_norm_eps)
        self.sm_scale = 1.0 / math.sqrt(self.cfg.head_dim)
        self.enable_npugraph = bool(self.ascend_cfg.enable_npugraph)
        self.has_chunk_gdn = self._op_dispatch.chunk_gdn and self._chunk_gdn_allowed
        self.has_fia_op = self._op_dispatch.fia_attn and self._fia_allowed
        self.has_fia_paged_op = self._op_dispatch.fia_attn and self._fia_paged_allowed
        self.use_fia_contig_kv = self.has_fia_op and (not self.has_fia_paged_op)
        self.use_nz_int8_weights = (
            bool(self.ascend_cfg.use_nz_weights) and self._op_dispatch.nz_format_cast
        )
        self.has_grouped_matmul = self._op_dispatch.grouped_matmul
        self.disable_sparse_indexer = bool(self.runtime_config.qwen4_disable_sparse_indexer)
        self.max_model_len = min(
            int(self.cfg.max_position_embeddings),
            int(self.max_pages_per_seq * self.page_block_tokens),
        )
        self.topk_blocks = self.cfg.indexer_budget // self.cfg.indexer_compress_ratio
        self.max_idx_blocks = max(
            self.topk_blocks,
            (self.max_pages_per_seq * self.page_block_tokens) // self.cfg.indexer_compress_ratio,
        )

        # TP / Zero-AllToAll EP geometry
        self.n_q_local = self.cfg.num_attention_heads // self.world_size
        self.q_out_local_dim = self.n_q_local * self.cfg.head_dim
        self.n_kv_local = max(1, self.cfg.num_key_value_heads // self.world_size)
        self.n_q_per_kv = self.n_q_local // self.n_kv_local
        self.kv_group = max(1, self.world_size // self.cfg.num_key_value_heads)
        self.kv_head_idx = (
            (self.rank // self.kv_group) * self.n_kv_local
        ) % self.cfg.num_key_value_heads
        self.n_k_local = self.cfg.linear_num_key_heads // self.world_size
        self.n_v_local = self.cfg.linear_num_value_heads // self.world_size
        self.gdn_conv_dim = (2 * self.n_k_local + self.n_v_local) * self.cfg.linear_key_head_dim
        self.gdn_proj_dim = (
            self.gdn_conv_dim
            + self.n_v_local * self.cfg.linear_value_head_dim
            + 2 * self.n_v_local
        )
        self.qkv_idx_dim = (
            self.n_q_local * 2 * self.cfg.head_dim
            + self.n_kv_local * 2 * self.cfg.head_dim
            + (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim
        )
        self.sh_inter_local = self.cfg.shared_expert_intermediate_size // self.world_size
        self.e_per_rank = self.cfg.num_experts // self.world_size
        self.e_lo = self.rank * self.e_per_rank
        self.e_hi = self.e_lo + self.e_per_rank
        self.vocab_per_rank = self.cfg.vocab_size // self.world_size
        self.gate_is_sigmoid = self.cfg.output_gate_type != "silu"

        # Speculative decoding (MTP) policy
        self.spec_method = str(self.runtime_config.spec_method)
        cfg_spec_k = int(self.runtime_config.num_spec_tokens)
        self.num_spec_tokens = (
            cfg_spec_k if cfg_spec_k > 0 else int(getattr(self.geometry, "num_spec_tokens", 0))
        )
        self.spec_high_batch_threshold = int(self.runtime_config.spec_high_batch_threshold)
        self.spec_high_batch_tokens = int(self.runtime_config.spec_high_batch_tokens)
        self.high_batch_spec_tokens: int = (
            self.spec_high_batch_tokens
            if (
                self.spec_high_batch_threshold > 0
                and 0 < self.spec_high_batch_tokens < self.num_spec_tokens
            )
            else 0
        )
        cfg_mtp_cap = int(self.runtime_config.qwen4_mtp_max_batch_size)
        default_mtp_cap = (
            128
            if (self.max_seqs >= 128 and 0 < self.num_spec_tokens <= 4)
            else DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE
        )
        self.mtp_max_batch_size = cfg_mtp_cap if cfg_mtp_cap > 0 else default_mtp_cap
        self.sample_capacity = compute_qwen4_sample_capacity(
            self.max_seqs, self.max_step_tokens, self.num_spec_tokens
        )

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
        )

        # Build/resolve AOT Ascend C extension on rank 0 before distributed init barrier
        if self.rank == 0:
            _ = get_ascend_ops_extension(aot_ops_lib=self.ascend_cfg.aot_ops_lib)
            _ = get_qwen4_ascend_ops(aot_ops_lib=self.ascend_cfg.aot_ops_lib)
            self._op_dispatch = get_ascend_op_dispatch(
                refresh=True, aot_ops_lib=self.ascend_cfg.aot_ops_lib
            )
            from xengine_worker.kernels_ascend.aclrt_runtime import probe_ascend_capabilities

            caps = probe_ascend_capabilities(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib, device_id=self.rank
            )
            print(
                f"[xengine-qwen4-ascend] capabilities {caps.format_summary()} "
                f"dispatch({self._op_dispatch.format_summary()})",
                flush=True,
            )
        self.hccl_group = init_hccl_group(
            rank=self.rank,
            world_size=self.world_size,
            dist_init_file=dist_init_file,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
        )
        if dist.is_initialized():
            dist.barrier()
        self.ops = get_qwen4_ascend_ops(aot_ops_lib=self.ascend_cfg.aot_ops_lib)
        self._op_dispatch = get_ascend_op_dispatch(
            refresh=True, aot_ops_lib=self.ascend_cfg.aot_ops_lib
        )
        self.has_chunk_gdn = self._op_dispatch.chunk_gdn and self._chunk_gdn_allowed
        self.use_wy_gdn_prefill = bool(
            self.enable_npugraph
            and self.ops.has_gdn_wy_fused_kernels
            and not self.has_chunk_gdn
            and self.n_k_local > 0
            and self.n_v_local > 0
            and (self.n_v_local % self.n_k_local) == 0
            and self.n_v_local <= 32
        )
        self.has_fia_op = self._op_dispatch.fia_attn and self._fia_allowed
        self.has_fia_paged_op = self._op_dispatch.fia_attn and self._fia_paged_allowed
        self.use_fia_contig_kv = self.has_fia_op and (not self.has_fia_paged_op)
        self.use_nz_int8_weights = (
            bool(self.ascend_cfg.use_nz_weights) and self._op_dispatch.nz_format_cast
        )
        self.has_grouped_matmul = self._op_dispatch.grouped_matmul
        self.use_mix_w8a8_moe = (
            (
                self.ascend_cfg.moe_backend in ("auto", "mix_w8a8")
                or self.no_aclnn
                or not self.has_grouped_matmul
            )
            and (
                self.ascend_cfg.moe_backend == "mix_w8a8"
                or qwen4_mix_w8a8_supported(self._soc_version)
            )
            and self.ops.has_mix_w8a8_moe()
            and self.e_per_rank <= 128
            and self.cfg.hidden_size in (2048, 2560)
            and self.cfg.moe_intermediate_size in (512, 640)
            and self.cfg.num_experts_per_tok <= 16
        )
        # Dual-copy hybrid W8A8 (MIX zZ + GMM NZ) adds ~14.4 GiB/rank on 48L x 512E (EP8),
        # which exceeds 64 GiB HBM headroom alongside KV+APC pools; keep <= 256E gate and use
        # single-copy `XENGINE_ASCEND_MOE_BACKEND=w8a8_gmm` when ablating pure GMM on 512E.
        self.use_hybrid_w8a8_gmm_prefill = (
            self.use_mix_w8a8_moe
            and self.has_grouped_matmul
            and self._op_dispatch.dynamic_quant != "torch"
            and self.e_per_rank <= 64
            and self.cfg.num_experts <= 256
        )
        self.use_w8a8_gmm_moe = (
            not self.use_mix_w8a8_moe
            and self.ascend_cfg.moe_backend in ("auto", "w8a8_gmm")
            and self.has_grouped_matmul
            and hasattr(torch_npu, "npu_dynamic_quant")
            and not self.no_aclnn
        )

        use_file_p2p_boot = self.world_size > 1 and (
            self.ascend_cfg.p2p_bootstrap_mode == "file"
            or (self.ascend_cfg.p2p_bootstrap_mode == "auto" and self.no_aclnn)
        )
        p2p_boot = None
        if use_file_p2p_boot:
            from xengine_worker.kernels_ascend.aclrt_runtime import FileP2pBootstrap

            p2p_boot = FileP2pBootstrap(
                Path(f"{dist_init_file}.p2p_ipc"),
                rank=self.rank,
                world_size=self.world_size,
                namespace="world",
            )

        self.comm = AscendHcclCollectives(
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            hccl_group=self.hccl_group,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
            max_top2_rows=self.sample_capacity,
            enable_mc_p2p=True,
            p2p_bootstrap=p2p_boot,
            max_p2p_ar_total_bytes=(
                QWEN4_ASCEND_950_P2P_AR_MAX_TOTAL_BYTES if self._is_ascend_950 else None
            ),
            max_mc_ag_chunk_bytes=(
                QWEN4_ASCEND_950_MC_P2P_AG_MAX_CHUNK_BYTES
                if self._is_ascend_950
                else (QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES if self._is_atlas_a2 else None)
            ),
            max_mc_rs_chunk_bytes=(
                QWEN4_ASCEND_950_MC_P2P_RS_MAX_CHUNK_BYTES if self._is_ascend_950 else None
            ),
        )

        t0 = time.perf_counter()
        self._reader = _SafetensorReader(self.model_dir)
        self._pfx = (
            "model.language_model."
            if self._reader.has("model.language_model.embed_tokens.weight")
            else "model."
        )
        self._load_backbone_weights()
        self.vision_cfg: Qwen4VisionConfig | None = (
            None
            if self.runtime_config.disable_vision
            else Qwen4VisionConfig.from_model_dir(self.model_dir)
        )
        self.vision_tower: Qwen4VisionTower | None = (
            Qwen4VisionTower.load_from_model_dir(
                self.model_dir,
                self.vision_cfg,
                device=self.device,
                dtype=torch.bfloat16,
            )
            if self.vision_cfg is not None
            else None
        )
        self._slot_mm_states: dict[int, SlotMultimodalState] = {}
        self._slot_mm_fresh: set[int] = set()
        self._slot_mrope_deltas_np: np.ndarray = np.zeros(self.max_seqs + 1, dtype=np.int32)
        self._alloc_caches_and_buffers()

        # Optional native 1-layer MTP-3 drafter
        self.mtp_drafter: Qwen4MtpAscendDrafter | None = None
        if (
            self.spec_method == "mtp"
            and self.num_spec_tokens > 0
            and self.cfg.mtp_num_hidden_layers > 0
            and self._reader.has("mtp.pre_fc_norm_embedding.weight")
        ):
            self.mtp_drafter = Qwen4MtpAscendDrafter(self)

        self._lm_head_w_raw = None
        self._reader.close()
        gc.collect()
        torch.npu.empty_cache()

        # Pre-allocate double-buffered events + MTP telemetry counters.
        # Non-timing ACL events cut ~92us/step of hardware timestamp overhead; opt into
        # hardware timing events automatically when XENGINE_STEP_TRACE_PATH is enabled.
        self._use_event_timing = bool(self.runtime_config.step_trace_path)
        self.start_events = [
            torch.npu.Event(enable_timing=self._use_event_timing) for _ in range(2)
        ]
        self.end_events = [
            torch.npu.Event(enable_timing=self._use_event_timing) for _ in range(2)
        ]
        self._mm_start_event = torch.npu.Event(enable_timing=True)
        self._mm_end_event = torch.npu.Event(enable_timing=True)
        self.mtp_done_event = torch.npu.Event(enable_timing=self._use_event_timing)
        self._penalty_state: SlotPenaltyState | None = None
        self._mtp_verify_steps = 0
        self._mtp_verify_seq_steps = 0
        self._mtp_accepted_tokens = 0
        self._mtp_total_us = 0

        # Capture NPUGraphs (short-ctx + tiered long-ctx decode/verify + single-replay MTP-3)
        self.graph_pool = torch.npu.graph_pool_handle()
        self.fia_update_stream = torch.npu.Stream()
        self.fia_lse_empty = torch.empty((0,), dtype=torch.float32, device=self.device)
        self._pipeline_sync = Qwen4AscendPipelineSyncState(
            (
                torch.npu.Event(enable_timing=False),
                torch.npu.Event(enable_timing=False),
            )
        )
        self._fia_has_prev = False
        self.decode_fia_ws: dict[int, torch.Tensor] = {}
        self.decode_fia_tasks: dict[
            int,
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.verify_fia_ws: torch.Tensor | None = None
        self.verify_fia_tasks: dict[
            int,
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.verify_fia_tasks_high_batch: dict[
            int,
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.use_fia_decode_graph = bool(
            self.enable_npugraph
            and self.has_fia_op
            and self.num_qsa_layers > 0
            and hasattr(torch.npu, "ExternalEvent")
            and hasattr(torch.npu, "graph_task_group_begin")
            and hasattr(torch_npu, "_npu_fused_infer_attention_score_get_max_workspace")
        )
        self._fia_decode_max_kv = (
            min(self.max_model_len, self.cfg.indexer_budget + 3)
            if not self.disable_sparse_indexer
            else min(self.max_model_len, 32768)
        )
        if self.use_fia_contig_kv:
            self._fia_decode_max_kv = min(self._fia_decode_max_kv, 2064)
        _raw_contig_pages = (
            self._fia_decode_max_kv + self.page_block_tokens - 1
        ) // self.page_block_tokens
        if (
            (_raw_contig_pages * self.page_block_tokens) % 32 != 0
            and _raw_contig_pages + 1 <= self.max_pages_per_seq
        ):
            _raw_contig_pages += 1
        self._fia_contig_max_pages = (
            min(self.max_pages_per_seq, _raw_contig_pages)
            if (self.use_fia_contig_kv and self.use_fia_decode_graph)
            else 0
        )
        self._fia_contig_kv_cap = self._fia_contig_max_pages * self.page_block_tokens
        self._fia_contig_k_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_seqs, self._fia_contig_kv_cap, 1, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self._fia_contig_max_pages > 0
            else None
        )
        self._fia_contig_v_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_seqs, self._fia_contig_kv_cap, 1, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self._fia_contig_max_pages > 0
            else None
        )
        self._fia_contig_mask_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_seqs, 1, 1, self._fia_contig_kv_cap),
                dtype=torch.bool,
                device=self.device,
            )
            if (self._fia_contig_max_pages > 0 and (self._fia_contig_kv_cap % 32) == 0)
            else None
        )
        self.decode_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs_high_batch: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs_short_kv: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs_short_kv_high_batch: dict[int, torch.npu.NPUGraph] = {}
        self.longctx_tiers: tuple[int, ...] = (
            tuple(
                sorted(
                    {
                        min(t, self.max_model_len)
                        for t in (8192, 32768)
                        if min(t, self.max_model_len) > self.cfg.indexer_budget + 3
                    }
                )
            )
            if (not self.disable_sparse_indexer and self.max_model_len > self.cfg.indexer_budget + 3)
            else ()
        )
        self.longctx_decode_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_decode_fia_ws: dict[int, torch.Tensor] = {}
        self.longctx_decode_fia_tasks: dict[
            tuple[int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.longctx_verify_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_verify_fia_tasks: dict[
            tuple[int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.longctx_verify_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_verify_fia_tasks_high_batch: dict[
            tuple[int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.prefill_fia_ws: dict[tuple[int, int], torch.Tensor] = {}
        self.prefill_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.prefill_fia_tasks: dict[
            tuple[int, int],
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.longctx_prefill_fia_ws: dict[int, torch.Tensor] = {}
        self.longctx_prefill_graphs: dict[tuple[int, int, int], torch.npu.NPUGraph] = {}
        self.longctx_prefill_fia_tasks: dict[
            tuple[int, int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self._lcp_apc_enabled_keys: set[tuple[int, int, int]] = set()
        self._lcp_apc_staged: tuple[int, int] = (-1, -1)
        self._apc_gdn_graph_cache: Qwen4ApcGdnGraphCache | None = None
        if self.enable_npugraph:
            self._capture_decode_graphs()
            self._capture_prefill_graphs()
            if self.use_wy_gdn_prefill or (
                self.has_chunk_gdn and self.num_recurrent_checkpoints > 0
            ):
                wy_seg_counts = (
                    QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS
                    if self.use_wy_gdn_prefill
                    else QWEN4_APC_GDN_GRAPH_SEG_COUNTS
                )
                self._apc_gdn_graph_cache = Qwen4ApcGdnGraphCache(
                    n_k=self.n_k_local,
                    n_v=self.n_v_local,
                    device=self.device,
                    node_tokens=QWEN4_APC_GDN_NODE_TOKENS,
                    seg_counts=wy_seg_counts,
                    ops=self.ops,
                    allow_cube_wy=qwen4_wy_cube_supported(self._soc_version),
                    enable_batched_multi_seq=self.use_wy_gdn_prefill,
                    short_scan_limit=QWEN4_WY_PREFILL_SHORT_SCAN_LIMIT,
                )
                self._apc_gdn_graph_cache.capture(graph_pool=self.graph_pool)
            if self.mtp_drafter is not None:
                self._capture_verify_graphs()
                self.mtp_drafter.capture_graphs()

        if (
            self._is_atlas_a2
            and self.world_size > 1
            and self.hccl_group is not None
            and self.sp_ag_buf.shape[0] >= 4096
            and self.sp_rs_buf.shape[0] >= (4096 // self.world_size)
        ):
            # Pre-warm CANN HCCL AIV AllGather at 2.8K and 4K SP-HC chunk shapes so cold
            # long-context prefills avoid one-time ~15-20ms HCCL communicator/tiling setup.
            # ReduceScatter stays on FP32-accumulated MC-P2P (0-ULP exact, no BF16 ring-hop drift).
            self.sp_ag_buf[:4096].zero_()
            self.sp_rs_buf[: 4096 // self.world_size].zero_()
            for warm_rows in (2816, 4096):
                if warm_rows % self.world_size != 0:
                    continue
                warm_loc = warm_rows // self.world_size
                self.comm.all_gather_bf16(
                    self.sp_rs_buf[:warm_loc], output=self.sp_ag_buf[:warm_rows]
                )
            torch.npu.synchronize()

        if dist.is_initialized():
            dist.barrier()
        if self.is_result_rank:
            load_s = time.perf_counter() - t0
            moe_label = (
                "mix_w8a8+gmm"
                if self.use_hybrid_w8a8_gmm_prefill
                else (
                    "mix_w8a8"
                    if self.use_mix_w8a8_moe
                    else ("w8a8_gmm" if self.use_w8a8_gmm_moe else "bf16_gmm")
                )
            )
            print(
                f"[xengine-qwen4-ascend] ready in {load_s:.1f}s | TP={self.world_size} EP={self.world_size} "
                f"layers={self.cfg.num_hidden_layers} kv_pages={self.num_kv_pages} "
                f"moe={moe_label} no_aclnn={int(self.no_aclnn)} "
                f"nz_i8={int(self.use_nz_int8_weights)} "
                f"fia_dec={int(self.use_fia_decode_graph)} "
                f"fia_contig={int(self.use_fia_contig_kv)} "
                f"mtp_cfia={int(bool(self.mtp_drafter is not None and self.mtp_drafter.mtp_full_fia_tasks))} "
                f"wy_gdn={int(self.use_wy_gdn_prefill)} "
                f"gdn_drb={int(self._use_gdn_delta_rollback)} "
                f"npugraph={int(self.enable_npugraph)} decode_buckets={sorted(self.decode_graphs)} "
                f"verify_buckets={sorted(self.verify_graphs)} "
                f"verify_hb_buckets={sorted(self.verify_graphs_high_batch)} "
                f"prefill_buckets={sorted(self.prefill_graphs)} "
                f"lc_tiers={list(self.longctx_tiers)} "
                f"mtp_k={self.num_spec_tokens if self.mtp_drafter is not None else 0} "
                f"mtp_hb={self.spec_high_batch_threshold}:{self.high_batch_spec_tokens} "
                f"vision={int(self.vision_tower is not None)} "
                f"({self.ascend_cfg.format_log_fragment()})",
                flush=True,
            )
        _ = torch_npu

    def _load_hc_weights(self, prefix: str, *, has_inject: bool) -> _HcWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        norm_w = rd.get(f"{prefix}hc_norm.weight", dev)
        w_down = rd.get(f"{prefix}input_mix_weight_down.weight", dev)
        if has_inject:
            w_inj = rd.get(f"{prefix}block_inject_weight.weight", dev)
            w_down = _pad_rows_align(torch.cat([w_down, w_inj], dim=0), 32)
        w_down_t = cast_weight_nz(w_down.contiguous(), enable=nz).t()
        w_up_t = cast_weight_nz(
            rd.get(f"{prefix}input_mix_weight_up.weight", dev).transpose(0, 1).contiguous(),
            enable=nz,
        )
        return _HcWeights(
            norm_w=norm_w, w_down_t=w_down_t, w_up_t=w_up_t, has_inject=has_inject
        )

    def _load_moe_weights(self, prefix: str) -> _MoeWeights:
        return load_qwen4_ascend_moe_weights(self, prefix)

    def _load_linear_bf16(
        self,
        proj_prefix: str,
        *,
        row_slice: slice | None = None,
        col_slice: slice | None = None,
    ) -> torch.Tensor:
        """Load linear weight `[N, K]` as BF16, dequantizing ModelSlim `W8A8_DYNAMIC` if present."""
        rd = self._reader
        w = rd.get_cpu(f"{proj_prefix}.weight")
        if row_slice is not None:
            w = w[row_slice]
        if col_slice is not None:
            w = w[:, col_slice]
        sc_key = f"{proj_prefix}.weight_scale"
        if not rd.has(sc_key):
            return w.to(torch.bfloat16)
        sc = rd.get_cpu(sc_key).to(torch.float32)
        if sc.ndim == 1:
            sc = sc.unsqueeze(-1)
        if row_slice is not None:
            sc = sc[row_slice]
        wf = w.to(torch.float32)
        off_key = f"{proj_prefix}.weight_offset"
        if rd.has(off_key):
            off = rd.get_cpu(off_key).to(torch.float32)
            if off.ndim == 1:
                off = off.unsqueeze(-1)
            if row_slice is not None:
                off = off[row_slice]
            wf = wf - off
        return (wf * sc).to(torch.bfloat16)

    def _load_qsa_weights(self, prefix: str, *, qsa_idx: int) -> _QsaWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        q_lo = self.rank * self.n_q_local * 2 * self.cfg.head_dim
        q_hi = q_lo + self.n_q_local * 2 * self.cfg.head_dim
        kv_lo = self.kv_head_idx * self.cfg.head_dim
        kv_hi = kv_lo + self.n_kv_local * self.cfg.head_dim
        o_lo = self.rank * self.q_out_local_dim
        o_hi = o_lo + self.q_out_local_dim

        wq = self._load_linear_bf16(f"{prefix}q_proj", row_slice=slice(q_lo, q_hi))
        wk = self._load_linear_bf16(f"{prefix}k_proj", row_slice=slice(kv_lo, kv_hi))
        wv = self._load_linear_bf16(f"{prefix}v_proj", row_slice=slice(kv_lo, kv_hi))
        w_idx = self._load_linear_bf16(f"{prefix}indexer.index_qk_proj")
        w_qkv_idx = torch.cat([wq, wk, wv, w_idx], dim=0).to(dev).contiguous()
        w_qkv_idx_t = cast_weight_nz(w_qkv_idx.transpose(0, 1).contiguous(), enable=nz)

        wo = (
            self._load_linear_bf16(f"{prefix}o_proj", col_slice=slice(o_lo, o_hi))
            .to(dev)
            .contiguous()
        )
        w_o_t = cast_weight_nz(wo.transpose(0, 1).contiguous(), enable=nz)

        return _QsaWeights(
            qsa_idx=qsa_idx,
            w_qkv_idx_t=w_qkv_idx_t,
            q_norm_w=rd.get(f"{prefix}q_norm.weight", dev),
            k_norm_w=rd.get(f"{prefix}k_norm.weight", dev),
            idx_q_norm_w=rd.get(f"{prefix}indexer.q_layernorm.weight", dev),
            idx_k_norm_w=rd.get(f"{prefix}indexer.k_layernorm.weight", dev),
            w_o_t=w_o_t,
        )

    def _load_qsa_moe_layer(self, prefix: str, *, qsa_idx: int) -> _Qwen4LayerWeights:
        return _Qwen4LayerWeights(
            layer_idx=0,
            is_qsa=True,
            attn_hc=self._load_hc_weights(f"{prefix}attn_hyper_connection.", has_inject=True),
            mlp_hc=self._load_hc_weights(f"{prefix}mlp_hyper_connection.", has_inject=True),
            gdn=None,
            qsa=self._load_qsa_weights(f"{prefix}self_attn.", qsa_idx=qsa_idx),
            moe=self._load_moe_weights(f"{prefix}mlp."),
        )

    def _load_gdn_weights(self, prefix: str, *, gdn_idx: int) -> _GdnWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        dk = self.cfg.linear_key_head_dim
        dv = self.cfg.linear_value_head_dim
        k_tot = self.cfg.linear_num_key_heads * dk
        q_lo = self.rank * self.n_k_local * dk
        q_hi = q_lo + self.n_k_local * dk
        v_lo = self.rank * self.n_v_local * dv
        v_hi = v_lo + self.n_v_local * dv
        vh_lo = self.rank * self.n_v_local
        vh_hi = vh_lo + self.n_v_local

        w_qkv_full = rd.get_cpu(f"{prefix}in_proj_qkv.weight").to(torch.bfloat16)
        wq = w_qkv_full[q_lo:q_hi]
        wk = w_qkv_full[k_tot + q_lo : k_tot + q_hi]
        wv = w_qkv_full[2 * k_tot + v_lo : 2 * k_tot + v_hi]
        wz = rd.get_cpu(f"{prefix}in_proj_z.weight")[v_lo:v_hi].to(torch.bfloat16)
        wb = rd.get_cpu(f"{prefix}in_proj_b.weight")[vh_lo:vh_hi].to(torch.bfloat16)
        wa = rd.get_cpu(f"{prefix}in_proj_a.weight")[vh_lo:vh_hi].to(torch.bfloat16)
        w_qkvzba = _pad_rows_align(
            torch.cat([wq, wk, wv, wz, wb, wa], dim=0), 32
        ).to(dev).contiguous()
        w_qkvzba_t = cast_weight_nz(w_qkvzba.transpose(0, 1).contiguous(), enable=nz)

        cw_full = rd.get_cpu(f"{prefix}conv1d.weight").squeeze(1).to(torch.bfloat16)
        cw = torch.cat(
            [
                cw_full[q_lo:q_hi],
                cw_full[k_tot + q_lo : k_tot + q_hi],
                cw_full[2 * k_tot + v_lo : 2 * k_tot + v_hi],
            ],
            dim=0,
        )
        # Transpose to [4, conv_dim] for 100% contiguous DMA loads in Ascend C!
        conv_w = cw.transpose(0, 1).contiguous().to(dev)

        a_log = rd.get_cpu(f"{prefix}A_log")[vh_lo:vh_hi].to(torch.float32).to(dev).contiguous()
        dt_bias = rd.get_cpu(f"{prefix}dt_bias")[vh_lo:vh_hi].to(torch.float32).to(dev).contiguous()
        norm_w = rd.get_cpu(f"{prefix}norm.weight").to(torch.float32).to(dev).contiguous()
        w_out = (
            rd.get_cpu(f"{prefix}out_proj.weight")[:, v_lo:v_hi]
            .to(torch.bfloat16)
            .to(dev)
            .contiguous()
        )
        w_out_t = cast_weight_nz(w_out.transpose(0, 1).contiguous(), enable=nz)

        return _GdnWeights(
            gdn_idx=gdn_idx,
            w_qkvzba_t=w_qkvzba_t,
            conv_w=conv_w,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_w=norm_w,
            w_out_t=w_out_t,
        )

    def _load_ple_weights(self, prefix: str) -> _PleWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        parts = self.cfg.split_ngram_parts
        per_rank = parts // self.world_size
        s_beg = self.rank * per_rank
        s_end = parts if self.rank == self.world_size - 1 else s_beg + per_rank

        row_cursor = 0
        row_start = 0
        shard_tensors: list[torch.Tensor] = []
        for s_idx in range(parts):
            key = f"{prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            sl = rd.get_slice(key)
            n_rows = int(sl.get_shape()[0])
            if s_idx == s_beg:
                row_start = row_cursor
            if s_beg <= s_idx < s_end:
                shard_tensors.append(rd.get_cpu(key).to(torch.bfloat16))
            row_cursor += n_rows
        ngram_shard = torch.cat(shard_tensors, dim=0).to(dev).contiguous()
        row_end = row_start + int(ngram_shard.shape[0])

        layer_mult = (
            rd.get_cpu(f"{prefix}ple_embedding.layer_multipliers")
            .to(torch.int64)
            .to(dev)
            .contiguous()
        )
        vocab_sizes = (
            rd.get_cpu(f"{prefix}ple_embedding.ngram_heads_vocab_sizes")
            .to(torch.int64)
            .to(dev)
            .contiguous()
        )
        offsets = (
            rd.get_cpu(f"{prefix}ple_embedding.ngram_heads_offsets")
            .to(torch.int64)
            .to(dev)
            .contiguous()
        )
        wk = rd.get_cpu(f"{prefix}key_proj.weight").to(torch.bfloat16)
        wv = rd.get_cpu(f"{prefix}value_proj.weight").to(torch.bfloat16)
        w_kv_t = cast_weight_nz(
            torch.cat([wk, wv], dim=0).transpose(0, 1).contiguous().to(dev), enable=nz
        )
        conv_w = (
            rd.get_cpu(f"{prefix}conv1d.weight")
            .squeeze(1)
            .to(torch.bfloat16)
            .transpose(0, 1)
            .contiguous()
            .to(dev)
        )
        return _PleWeights(
            ngram_shard=ngram_shard,
            row_start=row_start,
            row_end=row_end,
            layer_mult=layer_mult,
            vocab_sizes=vocab_sizes,
            offsets=offsets,
            w_kv_t=w_kv_t,
            norm_key_w=rd.get(f"{prefix}norm_key.weight", dev),
            norm_query_w=rd.get(f"{prefix}norm_query.weight", dev),
            norm_conv_w=rd.get(f"{prefix}norm_conv.weight", dev),
            conv_w=conv_w,
        )

    def _load_backbone_weights(self) -> None:
        rd = self._reader
        pfx = self._pfx
        dev = self.device
        nz = self.use_nz_weights

        self.embed_w = rd.get(f"{pfx}embed_tokens.weight", dev)
        lm_key = "lm_head.weight" if rd.has("lm_head.weight") else f"{pfx}lm_head.weight"
        v_lo = self.rank * self.vocab_per_rank
        v_hi = v_lo + self.vocab_per_rank
        lm_slice = rd.get_slice(lm_key)[v_lo:v_hi].to(torch.bfloat16).to(dev).contiguous()
        self._lm_head_w_raw: torch.Tensor | None = lm_slice
        self.lm_head_w_t = cast_weight_nz(lm_slice.transpose(0, 1).contiguous(), enable=nz)
        self.final_hc = self._load_hc_weights(f"{pfx}hyper_connection_mixer.", has_inject=False)

        self.ple: _PleWeights | None = None
        self.layers: list[_Qwen4LayerWeights] = []
        gdn_count = 0
        qsa_count = 0
        for i in range(self.cfg.num_hidden_layers):
            lp = f"{pfx}layers.{i}."
            if i == self.cfg.ple_layer_idx and rd.has(f"{lp}ple.key_proj.weight"):
                self.ple = self._load_ple_weights(f"{lp}ple.")
            attn_hc = self._load_hc_weights(f"{lp}attn_hyper_connection.", has_inject=True)
            mlp_hc = self._load_hc_weights(f"{lp}mlp_hyper_connection.", has_inject=True)
            is_qsa = self.cfg.layer_types[i] == "full_attention"
            if is_qsa:
                qsa_w = self._load_qsa_weights(f"{lp}self_attn.", qsa_idx=qsa_count)
                gdn_w = None
                qsa_count += 1
            else:
                gdn_w = self._load_gdn_weights(f"{lp}linear_attn.", gdn_idx=gdn_count)
                qsa_w = None
                gdn_count += 1
            moe_w = self._load_moe_weights(f"{lp}mlp.")
            self.layers.append(
                _Qwen4LayerWeights(
                    layer_idx=i,
                    is_qsa=is_qsa,
                    attn_hc=attn_hc,
                    mlp_hc=mlp_hc,
                    gdn=gdn_w,
                    qsa=qsa_w,
                    moe=moe_w,
                )
            )
        self.num_gdn_layers = gdn_count
        self.num_qsa_layers = qsa_count

    def _alloc_caches_and_buffers(self) -> None:
        dev = self.device
        num_pages = self.num_kv_pages + 1
        state_slots = self.max_seqs + 1
        save_slots = (
            min(self.max_seqs, self.mtp_max_batch_size) * 4
            if self.num_spec_tokens > 0
            else 1
        )
        mt = self.max_step_tokens
        max_b = self.max_seqs
        h = self.cfg.hidden_size
        hc_h = self.cfg.hc_hidden

        # Precomputed BF16-exact NeoX partial RoPE table
        self.cos_sin_table = build_qwen4_neox_cos_sin_table(
            self.max_model_len + 64,
            rotary_dim=self.cfg.rotary_dim,
            rope_theta=self.cfg.rope_theta,
            device=dev,
        )
        self.rope_positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.rope_positions_npu = torch.zeros(mt, dtype=torch.int32, device=dev)
        self.fia_causal_mask = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1
        )

        # QSA KV + compressed-K caches
        kv_cache_shape = (
            (self.num_qsa_layers, self.n_kv_local, num_pages, self.page_block_tokens, self.cfg.head_dim)
            if self.n_kv_local > 1
            else (self.num_qsa_layers, num_pages, self.page_block_tokens, self.cfg.head_dim)
        )
        self.k_caches = torch.zeros(kv_cache_shape, dtype=torch.bfloat16, device=dev)
        self.v_caches = torch.zeros(kv_cache_shape, dtype=torch.bfloat16, device=dev)
        self.idx_k_comp_caches = torch.zeros(
            (
                self.num_qsa_layers,
                num_pages,
                self.page_block_tokens // self.cfg.indexer_compress_ratio,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.idx_k_tails = torch.zeros(
            (
                self.num_qsa_layers,
                state_slots,
                self.cfg.indexer_compress_ratio - 1,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.save_idx_k_tails = torch.zeros(
            (
                self.num_qsa_layers,
                save_slots,
                self.cfg.indexer_compress_ratio - 1,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )

        # GDN recurrent states (conv_states [L, S, 3, C] BF16, ssm_states [L, S, n_v, 128, 128] FP32)
        self.gdn_conv_states = torch.zeros(
            (self.num_gdn_layers, state_slots, 3, self.gdn_conv_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.save_gdn_conv_states = torch.zeros(
            (self.num_gdn_layers, save_slots, 3, self.gdn_conv_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.gdn_ssm_states = torch.zeros(
            (self.num_gdn_layers, state_slots, self.n_v_local, 128, 128),
            dtype=torch.float32,
            device=dev,
        )
        self._use_gdn_delta_rollback = (
            self.num_spec_tokens > 0 and self.ops.has_gdn_delta_rollback
        )
        save_ssm_slots = (
            min(self.max_seqs, self.mtp_max_batch_size)
            if self._use_gdn_delta_rollback
            else save_slots
        )
        self.save_gdn_ssm_states = torch.zeros(
            (self.num_gdn_layers, save_ssm_slots, self.n_v_local, 128, 128),
            dtype=torch.float32,
            device=dev,
        )
        self.save_gdn_ssm_deltas: torch.Tensor | None = (
            torch.zeros(
                (self.num_gdn_layers, save_ssm_slots, self.n_v_local, 3, 264),
                dtype=torch.float32,
                device=dev,
            )
            if self._use_gdn_delta_rollback
            else None
        )

        # PLE recurrent states
        self.ple_conv_state = torch.zeros(
            (state_slots, 9, hc_h), dtype=torch.bfloat16, device=dev
        )
        self.save_ple_conv_state = torch.zeros(
            (save_slots, 9, hc_h), dtype=torch.bfloat16, device=dev
        )
        self.ple_tok_hist = torch.full(
            (state_slots, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )
        self.save_ple_tok_hist = torch.full(
            (save_slots, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )

        # Hybrid APC recurrent checkpoint pools (GDN conv/SSM, PLE conv/tok_hist, QSA idx_k_tails)
        self._apc_gdn_ssm_states: torch.Tensor | None = None
        self._apc_gdn_conv_states: torch.Tensor | None = None
        self._apc_idx_k_tails: torch.Tensor | None = None
        self._apc_ple_conv_state: torch.Tensor | None = None
        self._apc_ple_tok_hist: torch.Tensor | None = None
        self._apc_restore_src_cpu: torch.Tensor | None = None
        self._apc_restore_src_npu: torch.Tensor | None = None
        self._apc_restore_dst_cpu: torch.Tensor | None = None
        self._apc_restore_dst_npu: torch.Tensor | None = None
        self._lcp_apc_meta_cpu: torch.Tensor | None = None
        self._lcp_apc_meta_npu: torch.Tensor | None = None
        self._lcp_apc_row_npu: torch.Tensor | None = None
        self._lcp_apc_dst_npu: torch.Tensor | None = None
        if self.num_recurrent_checkpoints > 0:
            n_ckpt = self.num_recurrent_checkpoints
            self._apc_gdn_ssm_states = torch.zeros(
                (self.num_gdn_layers, n_ckpt, self.n_v_local, 128, 128),
                dtype=torch.float32,
                device=dev,
            )
            self._apc_gdn_conv_states = torch.zeros(
                (self.num_gdn_layers, n_ckpt, 3, self.gdn_conv_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            self._apc_idx_k_tails = torch.zeros(
                (self.num_qsa_layers, n_ckpt, 3, self.cfg.indexer_head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            self._apc_ple_conv_state = torch.zeros(
                (n_ckpt, 9, hc_h), dtype=torch.bfloat16, device=dev
            )
            self._apc_ple_tok_hist = torch.full(
                (n_ckpt, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
            )
            self._apc_restore_src_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
            self._apc_restore_src_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
            self._apc_restore_dst_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
            self._apc_restore_dst_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
            self._lcp_apc_meta_cpu = torch.full((2, 2), -1, dtype=torch.int32, pin_memory=True)
            self._lcp_apc_meta_npu = torch.full((2,), -1, dtype=torch.int32, device=dev)
            self._lcp_apc_row_npu = self._lcp_apc_meta_npu[0:1]
            self._lcp_apc_dst_npu = self._lcp_apc_meta_npu[1:2]

        # Staging buffers (pinned host + NPU)
        self.token_ids_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.req_slots_cpu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, pin_memory=True)
        self.slots_i64_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.slot_mapping_cpu = torch.full((mt,), -1, dtype=torch.int64, pin_memory=True)
        self.qsl_cpu = torch.zeros(max_b + 1, dtype=torch.int32, pin_memory=True)
        self.tok_to_seq_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.sample_rows_cpu = torch.zeros(self.sample_capacity, dtype=torch.int64, pin_memory=True)
        self.block_table_cpu = torch.full(
            (max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=torch.int32, pin_memory=True
        )
        self.rb_dst_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
        self.rb_src_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)

        self.token_ids_npu = torch.zeros(mt, dtype=torch.int64, device=dev)
        self.positions_npu = torch.zeros(mt, dtype=torch.int32, device=dev)
        self.req_slots_npu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, device=dev)
        self.slots_i64_npu = torch.zeros(mt, dtype=torch.int64, device=dev)
        self.slot_mapping_npu = torch.full((mt,), -1, dtype=torch.int64, device=dev)
        self.qsl_npu = torch.zeros(max_b + 1, dtype=torch.int32, device=dev)
        self.tok_to_seq_npu = torch.zeros(mt, dtype=torch.int32, device=dev)
        # Immutable identity metadata for decode NPUGraphs (never overwritten by prefill/verify!)
        self.decode_qsl_npu = torch.arange(max_b + 1, dtype=torch.int32, device=dev)
        self.decode_tok_to_seq_npu = torch.arange(max_b, dtype=torch.int32, device=dev)
        self.sample_rows_npu = torch.zeros(self.sample_capacity, dtype=torch.int64, device=dev)
        self.block_table_npu = torch.full(
            (max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=torch.int32, device=dev
        )
        self.rb_dst_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.rb_src_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.slot_last_tok_npu = torch.zeros(state_slots, dtype=torch.int64, device=dev)

        # Single-copy contiguous packed H2D/D2H buffers (double-buffered on host by step parity)
        h2d_pack_seqs = min(max_b, QWEN4_PACKED_H2D_MAX_SEQS)
        h2d_pack_pages = ((min(self.max_pages_per_seq, QWEN4_PACKED_H2D_MAX_PAGES) + 7) & ~7)
        h2d_pack_cap = (
            2 * QWEN4_PACKED_H2D_MAX_ROWS
            + 3 * QWEN4_PACKED_H2D_MAX_SEQS
            + 32
            + h2d_pack_seqs * h2d_pack_pages
        )
        self._h2d_pack_cpu = torch.zeros((2, h2d_pack_cap), dtype=torch.int32, pin_memory=True)
        self._h2d_pack_np = [self._h2d_pack_cpu[0].numpy(), self._h2d_pack_cpu[1].numpy()]
        self._h2d_pack_npu = torch.zeros(h2d_pack_cap, dtype=torch.int32, device=dev)

        d2h_pack_cap = 2 * max(self.sample_capacity, 1) + QWEN4_PACKED_D2H_MAX_K * max_b + 32
        self._d2h_pack_cpu = torch.zeros((2, d2h_pack_cap), dtype=torch.int32, pin_memory=True)
        self._d2h_pack_np = [self._d2h_pack_cpu[0].numpy(), self._d2h_pack_cpu[1].numpy()]
        self._d2h_pack_npu = torch.zeros(d2h_pack_cap, dtype=torch.int32, device=dev)
        self._default_stream_ptr = int(torch.npu.default_stream(dev).npu_stream)

        # Forward activation workspaces (reused across layers & NPUGraph captures)
        mt_pad = ((mt + self.world_size - 1) // self.world_size) * self.world_size
        self.hyper_buf = torch.empty((mt_pad, hc_h), dtype=torch.bfloat16, device=dev)
        self.hc_norm_buf = torch.zeros((mt_pad, hc_h), dtype=torch.bfloat16, device=dev)
        self._hc_down_out_dim = ((self.cfg.hc_lowrank + self.cfg.hc_count + 31) // 32) * 32
        self.hc_down_buf = torch.empty((mt_pad, self._hc_down_out_dim), dtype=torch.bfloat16, device=dev)
        self.hc_up_buf = torch.empty(
            (max(512, mt_pad // max(1, self.world_size)), hc_h),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.hc_low_buf = torch.empty((mt_pad, self.cfg.hc_lowrank), dtype=torch.bfloat16, device=dev)
        self.hc_inj_buf = torch.empty((mt_pad, self.cfg.hc_count), dtype=torch.bfloat16, device=dev)
        self.hc_mixed_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        qkv_proj_max_dim = max(
            ((self.gdn_proj_dim + 31) // 32) * 32,
            ((self.qkv_idx_dim + 31) // 32) * 32,
        )
        self.qkv_proj_buf = torch.empty(
            (mt, qkv_proj_max_dim), dtype=torch.bfloat16, device=dev
        )
        self.attn_partial_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self._moe_rs_dim = ((self.cfg.num_experts + 1 + 2 * self.sh_inter_local + 31) // 32) * 32
        self.moe_rs_buf = torch.empty((mt, self._moe_rs_dim), dtype=torch.bfloat16, device=dev)
        self.ar_out_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self.sp_ag_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self.sp_rs_buf = torch.empty((mt_pad // self.world_size, h), dtype=torch.bfloat16, device=dev)
        self.target_multi_hidden_buf = torch.empty((mt_pad, hc_h), dtype=torch.bfloat16, device=dev)

        # PLE workspaces
        self.ple_triples_buf = torch.zeros((mt, 3), dtype=torch.int64, device=dev)
        self.ple_emb_buf = torch.empty((mt, h), dtype=torch.bfloat16, device=dev)
        self.ple_gv_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=dev)
        self.ple_gvn_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=dev)

        # GDN workspaces
        self.gdn_conv_out_buf = torch.empty((mt, self.gdn_conv_dim), dtype=torch.bfloat16, device=dev)
        self.gdn_out_buf = torch.empty(
            (mt, self.n_v_local, self.cfg.linear_value_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.gdn_y_chunk_buf = torch.empty(
            (mt, self.n_v_local, self.cfg.linear_value_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.gdn_prefill_q: torch.Tensor | None = (
            torch.empty((mt, self.n_k_local, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_k: torch.Tensor | None = (
            torch.empty((mt, self.n_k_local, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_v: torch.Tensor | None = (
            torch.empty((mt, self.n_v_local, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_beta: torch.Tensor | None = (
            torch.empty((mt, self.n_v_local), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_g: torch.Tensor | None = (
            torch.empty((mt, self.n_v_local), dtype=torch.float32, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_init_s: torch.Tensor | None = (
            torch.empty((max_b, self.n_v_local, 128, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )

        # QSA workspaces
        self.q_buf = torch.empty((mt, self.n_q_local, self.cfg.head_dim), dtype=torch.bfloat16, device=dev)
        self.gate_buf = torch.empty((mt, self.n_q_local, self.cfg.head_dim), dtype=torch.bfloat16, device=dev)
        self.idx_q_buf = torch.empty(
            (mt, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.attn_out_buf = torch.empty(
            (mt, self.n_q_local, self.cfg.head_dim), dtype=torch.bfloat16, device=dev
        )
        self.q_kv_sub_buf: torch.Tensor | None = (
            torch.empty(
                (self.n_kv_local, mt, self.n_q_per_kv, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            if self.n_kv_local > 1
            else None
        )
        self.attn_kv_sub_buf: torch.Tensor | None = (
            torch.empty(
                (self.n_kv_local, mt, self.n_q_per_kv, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            if self.n_kv_local > 1
            else None
        )
        self.gqa_part_o = torch.empty(
            (16, 16, self.n_q_local, self.cfg.head_dim), dtype=torch.float32, device=dev
        )
        self.gqa_part_m = torch.empty((16, 16, self.n_q_local), dtype=torch.float32, device=dev)
        self.gqa_part_l = torch.empty((16, 16, self.n_q_local), dtype=torch.float32, device=dev)
        self.idx_scores_buf = torch.empty(
            (min(mt, 256), min(self.max_idx_blocks, 32768)), dtype=torch.float32, device=dev
        )
        self.idx_blk_arange = torch.arange(
            min(self.max_idx_blocks, 32768), dtype=torch.int32, device=dev
        )
        self.sparse_kv_stride = self.topk_blocks * self.cfg.indexer_compress_ratio + (
            self.cfg.indexer_compress_ratio - 1
        )
        lc_max_rows = min(max(max_b, self.sample_capacity, 256), mt)
        self.sparse_k_buf = torch.empty(
            (lc_max_rows, self.sparse_kv_stride, 1, self.cfg.head_dim), dtype=torch.bfloat16, device=dev
        )
        self.sparse_v_buf = torch.empty(
            (lc_max_rows, self.sparse_kv_stride, 1, self.cfg.head_dim), dtype=torch.bfloat16, device=dev
        )

        # MoE workspaces
        self.moe_topk_w = torch.empty((mt, self.cfg.num_experts_per_tok), dtype=torch.float32, device=dev)
        self.moe_topk_ids = torch.empty((mt, self.cfg.num_experts_per_tok), dtype=torch.int32, device=dev)
        self.moe_shared_gate = torch.empty((mt, 1), dtype=torch.bfloat16, device=dev)
        self.moe_shared_act = torch.empty((mt, self.sh_inter_local), dtype=torch.bfloat16, device=dev)
        self.moe_zero_row = torch.zeros((1, h), dtype=torch.bfloat16, device=dev)
        self.moe_partial_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self.mix_moe_ws: Qwen4MixMoeWorkspace | None = (
            Qwen4MixMoeWorkspace(
                max_tokens=4096 if not self.use_hybrid_w8a8_gmm_prefill else 512,
                hidden_size=h,
                inter_size=self.cfg.moe_intermediate_size,
                max_slots=768,
                device=dev,
            )
            if self.use_mix_w8a8_moe
            else None
        )

        # Logits, top-2 output & stochastic sampling staging buffers
        sc = self.sample_capacity
        self.local_logits_buf = torch.empty((sc, self.vocab_per_rank), dtype=torch.bfloat16, device=dev)
        self.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32, device=dev)
        self.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32, device=dev)
        self.out_tokens_cpu = torch.zeros((2, sc, 2), dtype=torch.int32, pin_memory=True)
        self.out_logprobs_cpu = torch.zeros((2, sc, 2), dtype=torch.int32, pin_memory=True)
        self._out_tokens_np = [self.out_tokens_cpu[0].numpy(), self.out_tokens_cpu[1].numpy()]
        self._out_logprobs_np = [self.out_logprobs_cpu[0].numpy(), self.out_logprobs_cpu[1].numpy()]

        self._samp_temp_cpu = torch.zeros(sc, dtype=torch.float32, pin_memory=True)
        self._samp_top_p_cpu = torch.ones(sc, dtype=torch.float32, pin_memory=True)
        self._samp_top_k_cpu = torch.zeros(sc, dtype=torch.int32, pin_memory=True)
        self._samp_seed_cpu = torch.zeros(sc, dtype=torch.int64, pin_memory=True)
        self._samp_slots_cpu = torch.zeros(sc, dtype=torch.int64, pin_memory=True)
        self._samp_pres_cpu = torch.zeros(sc, dtype=torch.float32, pin_memory=True)
        self._samp_freq_cpu = torch.zeros(sc, dtype=torch.float32, pin_memory=True)
        self._samp_reset_cpu = torch.zeros(sc, dtype=torch.uint8, pin_memory=True)
        self._samp_temp_np = self._samp_temp_cpu.numpy()
        self._samp_top_p_np = self._samp_top_p_cpu.numpy()
        self._samp_top_k_np = self._samp_top_k_cpu.numpy()
        self._samp_seed_np = self._samp_seed_cpu.numpy()
        self._samp_slots_np = self._samp_slots_cpu.numpy()
        self._samp_pres_np = self._samp_pres_cpu.numpy()
        self._samp_freq_np = self._samp_freq_cpu.numpy()
        self._samp_reset_np = self._samp_reset_cpu.numpy()
        self._samp_temp_npu = torch.zeros(sc, dtype=torch.float32, device=dev)
        self._samp_top_p_npu = torch.ones(sc, dtype=torch.float32, device=dev)
        self._samp_top_k_npu = torch.zeros(sc, dtype=torch.int32, device=dev)
        self._samp_seed_npu = torch.zeros(sc, dtype=torch.int64, device=dev)
        self._samp_slots_npu = torch.zeros(sc, dtype=torch.int64, device=dev)
        self._samp_pres_npu = torch.zeros(sc, dtype=torch.float32, device=dev)
        self._samp_freq_npu = torch.zeros(sc, dtype=torch.float32, device=dev)
        self._samp_reset_npu = torch.zeros(sc, dtype=torch.uint8, device=dev)

    def _resolve_p2p_ar_handles(
        self, rows: int, *, is_moe: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        comm = self.comm
        mode = select_qwen4_p2p_ar_mode(
            rows,
            self.cfg.hidden_size,
            self.world_size,
            p2p_enabled=bool(
                comm._p2p_enabled
                and comm._p2p_peer_ptrs is not None
                and comm._p2p_epoch is not None
            ),
            is_atlas_a2=self._is_atlas_a2,
            is_ascend_950=self._is_ascend_950,
            is_moe=is_moe,
        )
        if mode == "p2p":
            return comm._p2p_peer_ptrs, comm._p2p_epoch
        return None, None

    def _resolve_p2p_rs_hc_mc_handles(
        self, local_rows: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        comm = self.comm
        if self.ops.has_p2p_rs_hc_combine_rmsnorm_mc and should_use_qwen4_p2p_rs_hc_mc(
            local_rows,
            self.cfg.hidden_size,
            self.world_size,
            p2p_mc_enabled=bool(
                comm._p2p_mc_enabled
                and comm._p2p_mc_peer_ptrs is not None
                and comm._p2p_mc_epoch is not None
            ),
            rs_chunk_cap_bytes=comm._max_mc_rs_chunk_bytes,
            has_hccl_group=comm.hccl_group is not None,
        ):
            return comm._p2p_mc_peer_ptrs, comm._p2p_mc_epoch
        return None, None

    def _run_moe_sublayer(
        self,
        mx: torch.Tensor,
        moe: _MoeWeights,
        *,
        rows: int,
        in_sp: bool,
        rows_pad: int,
        local_rows: int,
        fuse_hyper: torch.Tensor | None = None,
        fuse_inj: torch.Tensor | None = None,
        fuse_next_w: torch.Tensor | None = None,
        fuse_next_h_norm: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        ops = self.ops
        comm = self.comm

        def _finish_sp_moe(rs_in: torch.Tensor) -> torch.Tensor | None:
            if (
                fuse_hyper is not None
                and fuse_inj is not None
                and rs_in.is_contiguous()
                and fuse_hyper.is_contiguous()
                and fuse_inj.is_contiguous()
                and (fuse_next_h_norm is None or fuse_next_h_norm.is_contiguous())
            ):
                rs_ptrs, rs_ep = self._resolve_p2p_rs_hc_mc_handles(local_rows)
                if rs_ptrs is not None and rs_ep is not None:
                    ops.p2p_rs_hc_combine_rmsnorm_mc(
                        rs_in,
                        rs_ptrs,
                        rs_ep,
                        fuse_hyper,
                        fuse_inj,
                        next_w=fuse_next_w,
                        next_h_norm=fuse_next_h_norm,
                        rank=self.rank,
                        world_size=self.world_size,
                        eps=self.eps,
                    )
                    return None
            return comm.reduce_scatter_bf16(rs_in, output=self.sp_rs_buf[:local_rows])

        def _finish_ar_moe(ar_in: torch.Tensor) -> torch.Tensor | None:
            p2p_ptrs, p2p_ep = self._resolve_p2p_ar_handles(rows, is_moe=True)
            if (
                ops.has_p2p_ar_hc_combine_rmsnorm
                and p2p_ptrs is not None
                and p2p_ep is not None
                and fuse_hyper is not None
                and fuse_inj is not None
                and ar_in.is_contiguous()
                and fuse_hyper.is_contiguous()
                and fuse_inj.is_contiguous()
                and (fuse_next_h_norm is None or fuse_next_h_norm.is_contiguous())
            ):
                ops.p2p_ar_hc_combine_rmsnorm(
                    ar_in,
                    p2p_ptrs,
                    p2p_ep,
                    fuse_hyper,
                    fuse_inj,
                    next_w=fuse_next_w,
                    next_h_norm=fuse_next_h_norm,
                    rank=self.rank,
                    world_size=self.world_size,
                    eps=self.eps,
                )
                return None
            return comm.all_reduce_bf16(
                ar_in,
                output=self.ar_out_buf[:rows],
                prefer_p2p=p2p_ptrs is not None,
            )

        rs_dim = int(moe.w_router_shared_t.shape[1])
        rs_need = rows * rs_dim
        rs_out = (
            self.moe_rs_buf.view(-1)[:rs_need].view(rows, rs_dim)
            if rs_need <= self.moe_rs_buf.numel()
            else None
        )
        rs = dense_bf16_gemm(mx, moe.w_router_shared_t, out=rs_out)
        tw = self.moe_topk_w[:rows]
        tid = self.moe_topk_ids[:rows]
        sg = self.moe_shared_gate[:rows]
        sa = self.moe_shared_act[:rows]
        ops.router_softmax_topk8_shared(
            rs,
            tw,
            tid,
            sg,
            sa,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
        )
        sh_out = self.attn_partial_buf[:rows] if rows <= self.attn_partial_buf.shape[0] else None
        shared_partial = dense_bf16_gemm(sa, moe.w_shared_down_t, out=sh_out)

        if (
            self.use_mix_w8a8_moe
            and self.mix_moe_ws is not None
            and moe.w13_nz is not None
            and moe.w13_sc is not None
            and moe.w2_nz is not None
            and moe.w2_sc is not None
        ):
            ws = self.mix_moe_ws
            if not in_sp and rows <= ws.max_tokens:
                p2p_ptrs, p2p_ep = self._resolve_p2p_ar_handles(rows, is_moe=True)
                if p2p_ptrs is not None and p2p_ep is not None:
                    do_fuse = (
                        fuse_hyper is not None
                        and fuse_inj is not None
                        and fuse_hyper.is_contiguous()
                        and fuse_inj.is_contiguous()
                        and (fuse_next_h_norm is None or fuse_next_h_norm.is_contiguous())
                    )
                    out = ops.mix_w8a8_moe(
                        mx,
                        tid,
                        tw,
                        moe.w13_nz,
                        moe.w13_sc,
                        moe.w2_nz,
                        moe.w2_sc,
                        ws,
                        self.ar_out_buf[:rows],
                        rank=self.rank,
                        world_size=self.world_size,
                        e_lo=self.e_lo,
                        e_loc=self.e_per_rank,
                        top_k=self.cfg.num_experts_per_tok,
                        shared_partial=shared_partial,
                        shared_gate=sg,
                        peer_ptrs=p2p_ptrs,
                        epoch=p2p_ep,
                        hyper=fuse_hyper if do_fuse else None,
                        inj=fuse_inj if do_fuse else None,
                        next_w=fuse_next_w if do_fuse else None,
                        next_h_norm=fuse_next_h_norm if do_fuse else None,
                        eps=self.eps,
                    )
                    return None if do_fuse else out
                moe_partial = ops.mix_w8a8_moe(
                    mx,
                    tid,
                    tw,
                    moe.w13_nz,
                    moe.w13_sc,
                    moe.w2_nz,
                    moe.w2_sc,
                    ws,
                    self.moe_partial_buf[:rows],
                    rank=self.rank,
                    world_size=self.world_size,
                    e_lo=self.e_lo,
                    e_loc=self.e_per_rank,
                    top_k=self.cfg.num_experts_per_tok,
                    shared_partial=shared_partial,
                    shared_gate=sg,
                )
                return comm.all_reduce_bf16(moe_partial, output=None, prefer_p2p=False)

            # Hybrid prefill fast path: single-launch W8A8 Cube GMM for rows > 256 (2.8x faster than chunked MIX)
            if (
                rows > ws.max_tokens
                and moe.w13_gmm_i8 is not None
                and moe.w13_gmm_sc_bf16 is not None
                and moe.w2_gmm_i8 is not None
                and moe.w2_gmm_sc_bf16 is not None
            ):
                dst_rows = rows_pad if in_sp else rows
                out_buf = (
                    self.moe_partial_buf[:dst_rows]
                    if dst_rows <= self.moe_partial_buf.shape[0]
                    else None
                )
                moe_partial = qwen4_moe_w8a8_grouped_matmul(
                    mx,
                    tid,
                    tw,
                    moe.w13_gmm_i8,
                    moe.w13_gmm_sc_bf16,
                    moe.w13_sc,
                    moe.w2_gmm_i8,
                    moe.w2_gmm_sc_bf16,
                    self.moe_zero_row,
                    num_experts=self.cfg.num_experts,
                    e_lo=self.e_lo,
                    e_hi=self.e_hi,
                    ops=ops,
                    shared_partial=shared_partial,
                    shared_gate=sg,
                    out=out_buf,
                )
                if in_sp:
                    if moe_partial.shape[0] < rows_pad:
                        self.sp_ag_buf[:rows].copy_(moe_partial)
                        self.sp_ag_buf[rows:rows_pad].zero_()
                        return _finish_sp_moe(self.sp_ag_buf[:rows_pad])
                    return _finish_sp_moe(moe_partial)
                return _finish_ar_moe(moe_partial)

            # Chunked MIX W8A8 MoE fallback (SP-HC with rows <= 256, TP=2, or no_aclnn=True)
            dst_full = self.moe_partial_buf[:rows_pad] if in_sp else self.moe_partial_buf[:rows]
            for t0 in range(0, rows, ws.max_tokens):
                t1 = min(rows, t0 + ws.max_tokens)
                ops.mix_w8a8_moe(
                    mx[t0:t1],
                    tid[t0:t1],
                    tw[t0:t1],
                    moe.w13_nz,
                    moe.w13_sc,
                    moe.w2_nz,
                    moe.w2_sc,
                    ws,
                    dst_full[t0:t1],
                    rank=self.rank,
                    world_size=self.world_size,
                    e_lo=self.e_lo,
                    e_loc=self.e_per_rank,
                    top_k=self.cfg.num_experts_per_tok,
                    shared_partial=shared_partial[t0:t1],
                    shared_gate=sg[t0:t1],
                )
            if in_sp:
                if rows_pad > rows:
                    dst_full[rows:rows_pad].zero_()
                return _finish_sp_moe(dst_full)
            return _finish_ar_moe(dst_full)

        if (
            self.use_w8a8_gmm_moe
            and moe.w13_gmm_i8 is not None
            and moe.w13_gmm_sc_bf16 is not None
            and moe.w13_sc is not None
            and moe.w2_gmm_i8 is not None
            and moe.w2_gmm_sc_bf16 is not None
        ):
            dst_rows = rows_pad if in_sp else rows
            out_buf = (
                self.moe_partial_buf[:dst_rows]
                if dst_rows <= self.moe_partial_buf.shape[0]
                else None
            )
            moe_partial = qwen4_moe_w8a8_grouped_matmul(
                mx,
                tid,
                tw,
                moe.w13_gmm_i8,
                moe.w13_gmm_sc_bf16,
                moe.w13_sc,
                moe.w2_gmm_i8,
                moe.w2_gmm_sc_bf16,
                self.moe_zero_row,
                num_experts=self.cfg.num_experts,
                e_lo=self.e_lo,
                e_hi=self.e_hi,
                ops=ops,
                shared_partial=shared_partial,
                shared_gate=sg,
                out=out_buf,
            )
            if in_sp:
                if moe_partial.shape[0] < rows_pad:
                    self.sp_ag_buf[:rows].copy_(moe_partial)
                    self.sp_ag_buf[rows:rows_pad].zero_()
                    return _finish_sp_moe(self.sp_ag_buf[:rows_pad])
                return _finish_sp_moe(moe_partial)
            return _finish_ar_moe(moe_partial)

        assert moe.w_experts_gu_t is not None and moe.w_experts_down_t is not None
        dst_rows = rows_pad if in_sp else rows
        out_buf = (
            self.moe_partial_buf[:dst_rows]
            if dst_rows <= self.moe_partial_buf.shape[0]
            else None
        )
        moe_partial = qwen4_moe_bf16_grouped_matmul(
            mx,
            tid,
            tw,
            moe.w_experts_gu_t,
            moe.w_experts_down_t,
            self.moe_zero_row,
            num_experts=self.cfg.num_experts,
            e_lo=self.e_lo,
            e_hi=self.e_hi,
            ops=ops,
            shared_partial=shared_partial,
            shared_gate=sg,
            out=out_buf,
        )
        if in_sp:
            if moe_partial.shape[0] < rows_pad:
                self.sp_ag_buf[:rows].copy_(moe_partial)
                self.sp_ag_buf[rows:rows_pad].zero_()
                return _finish_sp_moe(self.sp_ag_buf[:rows_pad])
            return _finish_sp_moe(moe_partial)
        return _finish_ar_moe(moe_partial)

    def _hc_pre_mix(
        self, h_norm: torch.Tensor, hc: _HcWeights
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rows = int(h_norm.shape[0])
        down_dim = int(hc.w_down_t.shape[1])
        rows_gemm = rows
        h_in = h_norm
        if h_norm.data_ptr() == self.hc_norm_buf.data_ptr():
            rows_gemm = align_qwen4_hc_down_rows(
                rows,
                has_inject=hc.has_inject,
                capacity=min(self.hc_norm_buf.shape[0], self.hc_down_buf.shape[0]),
            )
            if rows_gemm > rows:
                h_in = self.hc_norm_buf[:rows_gemm]
        down_need = rows_gemm * down_dim
        down_out = (
            self.hc_down_buf.view(-1)[:down_need].view(rows_gemm, down_dim)
            if down_need <= self.hc_down_buf.numel()
            else None
        )
        down_inj = dense_bf16_gemm(h_in, hc.w_down_t, out=down_out)
        if rows_gemm > rows:
            down_inj = down_inj[:rows]
        low = self.hc_low_buf[:rows]
        inj = self.hc_inj_buf[:rows] if hc.has_inject else None
        self.ops.hc_down_act(down_inj, low, inj)
        up_out = self.hc_up_buf[:rows] if rows <= self.hc_up_buf.shape[0] else None
        up = dense_bf16_gemm(low, hc.w_up_t, out=up_out)
        mixed = self.ops.hc_up_mix_mean(up, h_norm, self.hc_mixed_buf[:rows])
        return mixed, inj

    def _build_apc_step_plan(
        self,
        *,
        apc_save_ids_np: np.ndarray,
        req_slots_list: list[int],
        q_lens_list: list[int],
        start_pos_list: list[int],
    ) -> _ApcStepPlan:
        dst_list: list[int] = []
        ple_tok_src: list[int] = []
        ple_conv_src: list[int] = []
        gdn_conv_src: list[int] = []
        gdn_conv_end_rows: list[int] = []
        ple_tok_fast = True
        ple_conv_fast = True
        gdn_conv_fast = True
        seq_entries: list[tuple[int, int, int, int, list[int], list[int]]] = []
        gdn_segments: list[tuple[int, int, list[tuple[int, int, int, torch.Tensor]]]] = []
        len_cache: dict[int, torch.Tensor] = {}

        def _len_t(n: int) -> torch.Tensor:
            t = len_cache.get(n)
            if t is None:
                t = torch.tensor([n], dtype=torch.int32, device=self.device)
                len_cache[n] = t
            return t

        beg = 0
        for slot, ql, spos in zip(req_slots_list, q_lens_list, start_pos_list, strict=True):
            end = beg + ql
            seq_saves = apc_save_ids_np[beg:end]
            rel_idx = np.flatnonzero(seq_saves >= 0)
            rel_rows = [int(r) for r in rel_idx]
            ckpt_ids = [int(seq_saves[r]) for r in rel_rows]
            segs: list[tuple[int, int, int, torch.Tensor]] = []
            cur = beg
            for rel, cid in zip(rel_rows, ckpt_ids, strict=True):
                abs_row = beg + rel
                seg_end = abs_row + 1
                segs.append((cur, seg_end, cid, _len_t(seg_end - cur)))
                cur = seg_end
                dst_list.append(cid)
                if rel >= 1:
                    ple_tok_src.extend((abs_row - 1, abs_row))
                else:
                    ple_tok_fast = False
                if rel >= 2:
                    gdn_conv_src.extend((abs_row - 2, abs_row - 1, abs_row))
                    gdn_conv_end_rows.append(abs_row)
                else:
                    gdn_conv_fast = False
                if rel >= 8:
                    ple_conv_src.extend(range(abs_row - 8, abs_row + 1))
                else:
                    ple_conv_fast = False
            if cur < end:
                segs.append((cur, end, -1, _len_t(end - cur)))
            if rel_rows:
                seq_entries.append((int(slot), beg, end, int(spos), rel_rows, ckpt_ids))
            gdn_segments.append((int(slot), int(spos), segs))
            beg = end

        ckpt_dst_i64 = torch.tensor(dst_list, dtype=torch.int64, device=self.device)
        gdn_chunk_plans: list[list[tuple[str, int, int, int, int, int, torch.Tensor | None]]] | None = None
        gdn_all_wy = False
        if self._apc_gdn_graph_cache is not None and self._apc_gdn_graph_cache.graphs:
            cache = self._apc_gdn_graph_cache
            graph_ks = tuple(cache.graphs.keys())
            gdn_chunk_plans = []
            if cache.use_wy_fused_io:
                gdn_all_wy = True
                for _slot, _spos, segs in gdn_segments:
                    raw_plan = plan_qwen4_apc_gdn_wy_padded_chunks(
                        [seg_end - seg_beg for seg_beg, seg_end, _, _ in segs],
                        [cid for _, _, cid, _ in segs],
                        node_tokens=cache.node_tokens,
                        graph_ks=graph_ks,
                    )
                    seq_plan: list[tuple[str, int, int, int, int, int, torch.Tensor | None]] = []
                    for mode, seg_idx, seg_count, graph_k in raw_plan:
                        if mode == "wy":
                            cids = [
                                segs[seg_idx + j][2]
                                for j in range(seg_count)
                                if segs[seg_idx + j][2] >= 0
                            ]
                            n_ckpts = len(cids)
                            if n_ckpts == 0:
                                seq_plan.append((mode, seg_idx, seg_count, graph_k, 0, -1, None))
                            elif n_ckpts == 1 or all(
                                cids[j] == cids[0] + j for j in range(1, n_ckpts)
                            ):
                                seq_plan.append(
                                    (mode, seg_idx, seg_count, graph_k, n_ckpts, cids[0], None)
                                )
                            else:
                                seq_plan.append(
                                    (
                                        mode,
                                        seg_idx,
                                        seg_count,
                                        graph_k,
                                        n_ckpts,
                                        -1,
                                        torch.tensor(cids, dtype=torch.int64, device=self.device),
                                    )
                                )
                        else:
                            gdn_all_wy = False
                            seq_plan.append((mode, seg_idx, 1, 0, 0, -1, None))
                    gdn_chunk_plans.append(seq_plan)
            else:
                for _slot, _spos, segs in gdn_segments:
                    raw_plan_legacy = plan_qwen4_apc_gdn_segment_chunks(
                        [seg_end - seg_beg for seg_beg, seg_end, _, _ in segs],
                        [cid for _, _, cid, _ in segs],
                        node_tokens=cache.node_tokens,
                        graph_ks=graph_ks,
                    )
                    seq_plan = []
                    for mode, seg_idx, count in raw_plan_legacy:
                        if mode == "graph":
                            cids = [segs[seg_idx + j][2] for j in range(count)]
                            if count == 1 or all(cids[j] == cids[0] + j for j in range(1, count)):
                                seq_plan.append(
                                    (mode, seg_idx, count, count, count, cids[0], None)
                                )
                            else:
                                seq_plan.append(
                                    (
                                        mode,
                                        seg_idx,
                                        count,
                                        count,
                                        count,
                                        -1,
                                        torch.tensor(cids, dtype=torch.int64, device=self.device),
                                    )
                                )
                        else:
                            seq_plan.append((mode, seg_idx, 1, 0, 0, -1, None))
                    gdn_chunk_plans.append(seq_plan)
        return _ApcStepPlan(
            ckpt_dst_i64=ckpt_dst_i64,
            ple_tok_fast=ple_tok_fast,
            ple_tok_src_i64=(
                torch.tensor(ple_tok_src, dtype=torch.int64, device=self.device)
                if ple_tok_fast
                else None
            ),
            ple_conv_fast=ple_conv_fast,
            ple_conv_src_i64=(
                torch.tensor(ple_conv_src, dtype=torch.int64, device=self.device)
                if ple_conv_fast
                else None
            ),
            gdn_conv_fast=gdn_conv_fast,
            gdn_conv_src_i64=(
                torch.tensor(gdn_conv_src, dtype=torch.int64, device=self.device)
                if gdn_conv_fast
                else None
            ),
            gdn_conv_end_rows_i32=(
                torch.tensor(gdn_conv_end_rows, dtype=torch.int32, device=self.device)
                if gdn_conv_fast and gdn_conv_end_rows
                else None
            ),
            ckpt_dst_i32=(
                torch.tensor(dst_list, dtype=torch.int32, device=self.device)
                if dst_list
                else None
            ),
            seq_entries=seq_entries,
            gdn_segments=gdn_segments,
            gdn_chunk_plans=gdn_chunk_plans,
            gdn_all_wy=gdn_all_wy,
        )

    def _forward_backbone(
        self,
        *,
        tokens_npu: torch.Tensor,
        positions_npu: torch.Tensor,
        req_slots_npu: torch.Tensor,
        slot_mapping_npu: torch.Tensor,
        block_table_npu: torch.Tensor,
        qsl_npu: torch.Tensor,
        tok_to_seq_npu: torch.Tensor,
        rows: int,
        num_seqs: int,
        is_decode: bool,
        is_verify: bool,
        is_longctx: bool,
        max_kv_len: int,
        capture_multi_hidden: bool,
        req_slots_list: list[int] | None = None,
        q_lens_list: list[int] | None = None,
        start_pos_list: list[int] | None = None,
        cu_q_lens_list: list[int] | None = None,
        kv_lens_list: list[int] | None = None,
        fia_decode_ws: torch.Tensor | None = None,
        fia_decode_tasks: list[Any] | None = None,
        fia_decode_kv_len: int = 0,
        fia_verify_ws: torch.Tensor | None = None,
        fia_verify_tasks: list[Any] | None = None,
        fia_verify_cu_q: list[int] | None = None,
        fia_verify_kv_len: int = 0,
        fia_sparse_ws: torch.Tensor | None = None,
        fia_sparse_tasks: list[Any] | None = None,
        fia_sparse_tiled_ws: torch.Tensor | None = None,
        fia_sparse_tiled_tasks: list[Any] | None = None,
        sample_last_row_npu: torch.Tensor | None = None,
        qsa_num_splits_override: int = 0,
        apc_save_ids_np: np.ndarray | None = None,
        lcp_apc_save_row_npu: torch.Tensor | None = None,
        lcp_apc_save_dst_npu: torch.Tensor | None = None,
        q_start_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        is_multimodal: bool = False,
        rope_positions_npu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ops = self.ops
        comm = self.comm
        apc_plan: _ApcStepPlan | None = None
        if (
            apc_save_ids_np is not None
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
        ):
            apc_plan = self._build_apc_step_plan(
                apc_save_ids_np=apc_save_ids_np,
                req_slots_list=req_slots_list,
                q_lens_list=q_lens_list,
                start_pos_list=start_pos_list,
            )
        is_graph_step = (
            is_decode
            or is_verify
            or (fia_verify_ws is not None)
            or (fia_sparse_ws is not None)
            or (fia_sparse_tiled_ws is not None)
        )
        use_chunk_gdn = (
            self.has_chunk_gdn
            and not is_graph_step
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
            and (rows >= 64 or apc_plan is not None)
        )
        use_wy_prefill = (
            self.use_wy_gdn_prefill
            and not use_chunk_gdn
            and self._apc_gdn_graph_cache is not None
            and bool(self._apc_gdn_graph_cache.graphs)
            and not is_graph_step
            and apc_plan is None
            and lcp_apc_save_row_npu is None
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
            and rows >= 64
        )
        wy_prefill_plan: list[Qwen4WyPrefillGroup] | None = (
            build_qwen4_wy_prefill_plan(
                req_slots_list,
                q_lens_list,
                start_pos_list,
                self._apc_gdn_graph_cache,
            )
            if (
                use_wy_prefill
                and req_slots_list is not None
                and q_lens_list is not None
                and start_pos_list is not None
                and self._apc_gdn_graph_cache is not None
            )
            else None
        )
        gdn_seq_lens_npu: torch.Tensor | None = (
            torch.tensor([int(ql) for ql in q_lens_list], dtype=torch.int32, device=self.device)
            if use_chunk_gdn and q_lens_list is not None
            else None
        )
        use_eager_verify_contig_fia = (
            self.use_fia_contig_kv
            and is_verify
            and fia_verify_ws is None
            and fia_sparse_ws is None
        )
        use_fia_prefill = (
            self.has_fia_op
            and (not is_graph_step or use_eager_verify_contig_fia)
            and not is_longctx
            and cu_q_lens_list is not None
            and kv_lens_list is not None
            and (rows >= 64 or use_eager_verify_contig_fia)
        )
        prefill_cu_kv_lens: list[int] | None = None
        prefill_kv_slots_i64: torch.Tensor | None = None
        if use_fia_prefill and self.use_fia_contig_kv:
            assert cu_q_lens_list is not None and kv_lens_list is not None
            acc_kv = 0
            prefill_cu_kv_lens = []
            for _kv in kv_lens_list:
                acc_kv += int(_kv)
                prefill_cu_kv_lens.append(acc_kv)
            if prefill_cu_kv_lens == cu_q_lens_list:
                prefill_kv_slots_i64 = slot_mapping_npu.to(torch.int64)
            else:
                prefill_kv_slots_i64 = build_qwen4_contig_kv_slots_i64(
                    block_table_npu,
                    kv_lens_list,
                    block_size=self.page_block_tokens,
                    dummy_page=self.dummy_kv_page,
                )
        use_fused_contig_gather = bool(
            self.use_fia_contig_kv
            and self._fia_contig_max_pages > 0
            and ops.has_qsa_gather_contig_kv
            and num_seqs <= 256
            and self._fia_contig_max_pages <= 256
        )
        contig_bt_flat: torch.Tensor | None = None
        if (
            self.use_fia_contig_kv
            and self._fia_contig_max_pages > 0
            and not use_fused_contig_gather
            and (fia_decode_ws is not None or fia_verify_ws is not None)
        ):
            contig_bt_flat = (
                block_table_npu[:num_seqs, : self._fia_contig_max_pages]
                .reshape(-1)
                .clamp(0, self.dummy_kv_page)
                .to(torch.int64)
            )
        # Keep SP-HC strictly for eager prefill chunks (rows >= 128); disabling SP-HC on
        # decode/verify/captured prefill graphs unlocks in-kernel 0-launch HCCS P2P AllReduce
        # inside mix_w8a8_moe and eliminates 96 AG+RS collectives per step.
        use_sp_hc = (
            self.world_size > 1
            and self.ple is not None
            and not is_graph_step
            and not self.no_aclnn
            and rows >= max(128, self.world_size)
        )
        rows_pad = (
            ((rows + self.world_size - 1) // self.world_size) * self.world_size
            if use_sp_hc
            else rows
        )
        local_rows = rows_pad // self.world_size if use_sp_hc else rows
        r_beg = self.rank * local_rows
        r_end = r_beg + local_rows

        # 1. Embed + optional multimodal vision scatter / 3D mRoPE / DeepStack
        emb = F.embedding(tokens_npu, self.embed_w)
        mm_cos_row: torch.Tensor | None = None
        mm_sin_row: torch.Tensor | None = None
        deepstack_buf: torch.Tensor | None = None
        if (
            is_multimodal
            and not is_decode
            and not is_verify
            and self.vision_cfg is not None
            and self._slot_mm_states
            and q_start_np is not None
            and slot_np is not None
            and pos_np is not None
        ):
            mm_cos_row, mm_sin_row, deepstack_buf = merge_qwen4_multimodal_prefill(
                slot_states=self._slot_mm_states,
                emb=emb,
                q_start_np=q_start_np,
                slot_np=slot_np,
                pos_np=pos_np,
                positions_gpu=positions_npu,
                cos_table=self.cos_sin_table[:, :32],
                sin_table=self.cos_sin_table[:, 32:64],
                mrope_section=self.vision_cfg.mrope_section,
                mrope_interleaved=self.vision_cfg.mrope_interleaved,
                half_dim_table=True,
            )
            if deepstack_buf is not None:
                use_sp_hc = False
                rows_pad = rows
                local_rows = rows
                r_beg = 0
                r_end = rows
        hyper_full = self.hyper_buf[:rows_pad]
        hyper_full[:rows].copy_(
            emb.unsqueeze(1).expand(-1, self.cfg.hc_count, -1).reshape(rows, self.cfg.hc_hidden)
        )
        if rows_pad > rows:
            hyper_full[rows:rows_pad].zero_()

        # Precompute sequence-grouped Cube indexer gather indices + causal block mask ONCE per step
        lc_cube_max_blks = 0
        lc_bt_flat: torch.Tensor | None = None
        lc_idx_mask: torch.Tensor | None = None
        lc_tile_n = 0
        lc_tile_row_mask: torch.Tensor | None = None
        lc_tile_denom: torch.Tensor | None = None
        lc_tile_min_pos: torch.Tensor | None = None
        lc_tile_max_pos: torch.Tensor | None = None
        lc_tile_future_mask: torch.Tensor | None = None
        lc_tile_local_mask: torch.Tensor | None = None
        lc_tile_tts: torch.Tensor | None = None
        use_fused_cube_epi = ops.has_qsa_cube_idx_score_epilogue
        if (
            is_longctx
            and not self.no_aclnn
            and (is_decode or fia_sparse_ws is not None or fia_sparse_tiled_ws is not None)
            and num_seqs > 0
            and rows % num_seqs == 0
        ):
            _mb = max(self.topk_blocks, min(self.max_idx_blocks, max_kv_len // 4))
            _bp = _mb // 4
            if (
                _mb % 4 == 0
                and _mb <= self.idx_blk_arange.shape[0]
                and _bp <= block_table_npu.shape[1]
            ):
                lc_cube_max_blks = _mb
                lc_bt_flat = (
                    block_table_npu[:num_seqs, :_bp]
                    .reshape(-1)
                    .clamp(0, self.dummy_kv_page)
                )
                if (
                    fia_sparse_tiled_ws is not None
                    and sample_last_row_npu is not None
                    and num_seqs == 1
                    and rows % QWEN4_LONGCTX_PREFILL_TILE_M == 0
                ):
                    _tm = QWEN4_LONGCTX_PREFILL_TILE_M
                    lc_tile_n = rows // _tm
                    _last_i64 = sample_last_row_npu[:1]
                    _last_i32 = _last_i64.to(torch.int32)
                    lc_tile_row_mask = (
                        (self.idx_blk_arange[:rows].view(lc_tile_n, _tm) <= _last_i32)
                        .to(torch.float32)
                        .view(lc_tile_n, _tm, 1, 1)
                    )
                    lc_tile_denom = lc_tile_row_mask.sum(dim=1).clamp(min=1.0)
                    _t_starts = (self.idx_blk_arange[:lc_tile_n] * _tm).to(torch.int64)
                    _t_ends = _t_starts + (_tm - 1)
                    _t_min_idx = torch.minimum(_t_starts, _last_i64)
                    _t_max_idx = torch.minimum(_t_ends, _last_i64)
                    lc_tile_min_pos = torch.index_select(positions_npu, 0, _t_min_idx)
                    lc_tile_max_pos = torch.index_select(positions_npu, 0, _t_max_idx)
                    if not use_fused_cube_epi:
                        _t_vis_blks = (lc_tile_max_pos.unsqueeze(1) + 1) >> 2
                        _blk_ids = self.idx_blk_arange[:_mb].unsqueeze(0)
                        lc_tile_future_mask = _blk_ids >= _t_vis_blks
                        lc_tile_local_mask = (_blk_ids * 4 + 3 >= lc_tile_min_pos.unsqueeze(1)) & (
                            _blk_ids < _t_vis_blks
                        )
                    lc_tile_tts = tok_to_seq_npu[:lc_tile_n]
                elif not use_fused_cube_epi:
                    _vis_blks = torch.clamp(positions_npu + 1, min=0) >> 2
                    lc_idx_mask = self.idx_blk_arange[:_mb].unsqueeze(0) >= _vis_blks.unsqueeze(1)

        # Precompute hybrid dense-prefix + sparse-tail QSA metadata ONCE before 48L loop
        qsa_sparse_prefill_plan: QsaSparsePrefillPlan | None = None
        if (
            self.has_fia_paged_op
            and is_longctx
            and not is_graph_step
            and not is_decode
            and not is_verify
            and q_lens_list is not None
            and start_pos_list is not None
            and rows >= 64
        ):
            qsa_sparse_prefill_plan = build_qwen4_qsa_sparse_prefill_plan(
                q_lens_list,
                start_pos_list,
                max_pages_bt=int(block_table_npu.shape[1]),
                device=self.device,
                topk_blocks=self.topk_blocks,
                tile_m=QWEN4_LONGCTX_PREFILL_TILE_M,
                block_table=block_table_npu,
                use_fused_cube_epilogue=use_fused_cube_epi,
            )

        # Initial GroupedGemmaRMSNorm for Layer 0 attn_hc
        hyper_cur = hyper_full[:rows]
        hc_n = ops.grouped_gemma_rmsnorm(
            hyper_cur, self.layers[0].attn_hc.norm_w, self.hc_norm_buf[:rows], eps=self.eps
        )
        in_sp = False

        for i, lyr in enumerate(self.layers):
            # Layer 1 PLE runs before Layer 1 attn_hc norm (Layer 0 MLP left hyper un-normed!)
            if i == self.cfg.ple_layer_idx and self.ple is not None:
                ple = self.ple
                if apc_plan is not None and self._apc_ple_tok_hist is not None:
                    if apc_plan.ple_tok_fast and apc_plan.ple_tok_src_i64 is not None:
                        saved_pairs = tokens_npu.index_select(0, apc_plan.ple_tok_src_i64).view(
                            -1, 2
                        )
                        self._apc_ple_tok_hist.index_copy_(0, apc_plan.ckpt_dst_i64, saved_pairs)
                    else:
                        eos_ctx = torch.full(
                            (2,), self.cfg.eos_token_id, dtype=torch.int64, device=self.device
                        )
                        for slot, beg, end, spos, rel_rows, ckpt_ids in apc_plan.seq_entries:
                            prev_ctx = eos_ctx if spos == 0 else self.ple_tok_hist[slot]
                            full_tok = torch.cat([prev_ctx, tokens_npu[beg:end]], dim=0)
                            dst_t = torch.tensor(ckpt_ids, dtype=torch.int64, device=self.device)
                            i1 = torch.tensor(
                                [r + 1 for r in rel_rows], dtype=torch.int64, device=self.device
                            )
                            i2 = torch.tensor(
                                [r + 2 for r in rel_rows], dtype=torch.int64, device=self.device
                            )
                            pairs = torch.stack(
                                [full_tok.index_select(0, i1), full_tok.index_select(0, i2)],
                                dim=-1,
                            )
                            self._apc_ple_tok_hist.index_copy_(0, dst_t, pairs)
                ple_emb = ops.ple_ngram_lookup(
                    tokens_npu,
                    positions_npu,
                    qsl_npu,
                    req_slots_npu,
                    self.ple_tok_hist,
                    self.ple_triples_buf[:rows],
                    ple.layer_mult,
                    ple.vocab_sizes,
                    ple.offsets,
                    ple.ngram_shard,
                    self.ple_emb_buf[:rows],
                    num_seqs=num_seqs,
                    num_rows=rows,
                    row_start=ple.row_start,
                    row_end=ple.row_end,
                    eos_id=self.cfg.eos_token_id,
                    is_decode=is_decode,
                    save_tok_hist=self.save_ple_tok_hist if is_verify else None,
                )
                ple_emb = comm.all_reduce_bf16(ple_emb, output=self.ar_out_buf[:rows])
                kv_raw = dense_bf16_gemm(ple_emb, ple.w_kv_t)
                key_raw = kv_raw[:, : self.cfg.hc_hidden].contiguous()
                val_raw = kv_raw[:, self.cfg.hc_hidden :].contiguous()
                gv = self.ple_gv_buf[:rows]
                gvn = self.ple_gvn_buf[:rows]
                ops.ple_signed_sqrt_gate_norm(
                    key_raw,
                    val_raw,
                    hyper_cur,
                    ple.norm_key_w,
                    ple.norm_query_w,
                    ple.norm_conv_w,
                    gv,
                    gvn,
                    eps=self.eps,
                )
                if apc_plan is not None and self._apc_ple_conv_state is not None:
                    if apc_plan.ple_conv_fast and apc_plan.ple_conv_src_i64 is not None:
                        ple_snaps = gvn.index_select(0, apc_plan.ple_conv_src_i64).view(
                            -1, 9, self.cfg.hc_hidden
                        )
                        self._apc_ple_conv_state.index_copy_(0, apc_plan.ckpt_dst_i64, ple_snaps)
                    else:
                        zero_ple = torch.zeros(
                            (9, self.cfg.hc_hidden), dtype=torch.bfloat16, device=self.device
                        )
                        for slot, beg, end, spos, rel_rows, ckpt_ids in apc_plan.seq_entries:
                            prev_ple = zero_ple if spos == 0 else self.ple_conv_state[slot]
                            full_gvn = torch.cat([prev_ple, gvn[beg:end]], dim=0)
                            for rel, cid in zip(rel_rows, ckpt_ids, strict=True):
                                self._apc_ple_conv_state[cid].copy_(full_gvn[rel + 1 : rel + 10])
                ops.ple_dilated_conv1d_add(
                    gv,
                    gvn,
                    ple.conv_w,
                    self.ple_conv_state,
                    hyper_cur,
                    qsl_npu,
                    req_slots_npu,
                    positions_npu,
                    num_seqs=num_seqs,
                    is_decode=is_decode,
                    save_state=self.save_ple_conv_state if is_verify else None,
                )
                if use_sp_hc:
                    if rows_pad > rows:
                        hyper_full[rows:rows_pad].zero_()
                    hyper_cur = hyper_full[r_beg:r_end]
                    in_sp = True
                    hc_n = ops.grouped_gemma_rmsnorm(
                        hyper_cur, lyr.attn_hc.norm_w, self.hc_norm_buf[:local_rows], eps=self.eps
                    )
                else:
                    hc_n = ops.grouped_gemma_rmsnorm(
                        hyper_cur, lyr.attn_hc.norm_w, self.hc_norm_buf[:rows], eps=self.eps
                    )

            # ---- Attention / GDN Sublayer ----
            ax_local, attn_inj = self._hc_pre_mix(hc_n, lyr.attn_hc)
            assert attn_inj is not None
            if in_sp:
                ax_full = comm.all_gather_bf16(ax_local, output=self.sp_ag_buf[:rows_pad])
                ax = ax_full[:rows]
            else:
                ax = ax_local

            if lyr.is_qsa:
                assert lyr.qsa is not None
                qsa = lyr.qsa
                ql = qsa.qsa_idx
                qkv_dim = int(qsa.w_qkv_idx_t.shape[1])
                qkv_need = rows * qkv_dim
                qkv_idx_out = (
                    self.qkv_proj_buf.view(-1)[:qkv_need].view(rows, qkv_dim)
                    if qkv_need <= self.qkv_proj_buf.numel()
                    else None
                )
                qkv_idx = dense_bf16_gemm(ax, qsa.w_qkv_idx_t, out=qkv_idx_out)
                q_b = self.q_buf[:rows]
                g_b = self.gate_buf[:rows]
                iq_b = self.idx_q_buf[:rows]
                if (mm_cos_row is not None and mm_sin_row is not None) or (
                    rope_positions_npu is not None
                ):
                    qwen4_qsa_prologue_multimodal(
                        qkv_idx,
                        qsa.q_norm_w,
                        qsa.k_norm_w,
                        qsa.idx_q_norm_w,
                        qsa.idx_k_norm_w,
                        self.cos_sin_table,
                        positions_npu,
                        slot_mapping_npu,
                        qsl_npu,
                        req_slots_npu,
                        q_b,
                        g_b,
                        iq_b,
                        self.k_caches[ql],
                        self.v_caches[ql],
                        self.idx_k_tails[ql],
                        self.idx_k_comp_caches[ql],
                        num_seqs=num_seqs,
                        n_q=self.n_q_local,
                        n_kv=self.n_kv_local,
                        eps=self.eps,
                        is_decode=is_decode,
                        save_idx_k_tails=self.save_idx_k_tails[ql] if is_verify else None,
                        mm_cos_row=mm_cos_row,
                        mm_sin_row=mm_sin_row,
                        rope_positions=rope_positions_npu,
                        pos_np=pos_np,
                        rope_pos_np=(
                            self.rope_positions_cpu[:rows].numpy()
                            if rope_positions_npu is not None
                            else pos_np
                        ),
                        slot_mapping_np=self.slot_mapping_cpu[:rows].numpy(),
                        qsl_np=q_start_np,
                        req_slots_np=req_slots_list,
                    )
                else:
                    ops.qsa_prologue(
                        qkv_idx,
                        qsa.q_norm_w,
                        qsa.k_norm_w,
                        qsa.idx_q_norm_w,
                        qsa.idx_k_norm_w,
                        self.cos_sin_table,
                        positions_npu,
                        slot_mapping_npu,
                        qsl_npu,
                        req_slots_npu,
                        q_b,
                        g_b,
                        iq_b,
                        self.k_caches[ql],
                        self.v_caches[ql],
                        self.idx_k_tails[ql],
                        self.idx_k_comp_caches[ql],
                        num_seqs=num_seqs,
                        n_q=self.n_q_local,
                        n_kv=self.n_kv_local,
                        eps=self.eps,
                        is_decode=is_decode,
                        save_idx_k_tails=self.save_idx_k_tails[ql] if is_verify else None,
                    )
                attn_heads = self.attn_out_buf[:rows]
                if use_fia_prefill:
                    assert cu_q_lens_list is not None and kv_lens_list is not None
                    attn_heads = qwen4_qsa_prefill_dense_fia(
                        ops,
                        q_b,
                        g_b,
                        self.k_caches[ql],
                        self.v_caches[ql],
                        block_table_npu,
                        cu_q_lens_list,
                        kv_lens_list,
                        self.fia_causal_mask,
                        num_heads=self.n_q_local,
                        num_kv_heads=1,
                        block_size=self.page_block_tokens,
                        sm_scale=self.sm_scale,
                        use_contig_kv=self.use_fia_contig_kv,
                        kv_slots_i64=prefill_kv_slots_i64,
                        cu_kv_lens=prefill_cu_kv_lens,
                    )
                elif fia_decode_ws is not None:
                    kv_cap = [fia_decode_kv_len] * rows
                    g_q = self.n_q_per_kv
                    for kh in range(self.n_kv_local):
                        if self.n_kv_local > 1:
                            assert self.q_kv_sub_buf is not None and self.attn_kv_sub_buf is not None
                            k_3d = self.k_caches[ql, kh]
                            v_3d = self.v_caches[ql, kh]
                            q_kh = self.q_kv_sub_buf[kh, :rows]
                            q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                            out_kh = self.attn_kv_sub_buf[kh, :rows]
                        else:
                            k_3d = self.k_caches[ql].view(
                                self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                            )
                            v_3d = self.v_caches[ql].view(
                                self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                            )
                            q_kh = q_b
                            out_kh = attn_heads
                        q_4d = q_kh.unsqueeze(1)
                        out_4d = out_kh.unsqueeze(1)
                        if self.use_fia_contig_kv:
                            assert (
                                self._fia_contig_k_buf is not None
                                and self._fia_contig_v_buf is not None
                            )
                            k_g = self._fia_contig_k_buf[:rows]
                            v_g = self._fia_contig_v_buf[:rows]
                            if use_fused_contig_gather:
                                ops.qsa_gather_contig_kv(
                                    k_3d,
                                    v_3d,
                                    block_table_npu[:rows],
                                    positions_npu[:rows],
                                    k_g,
                                    v_g,
                                    row_stride=1,
                                )
                            else:
                                assert contig_bt_flat is not None
                                torch.index_select(
                                    k_3d,
                                    0,
                                    contig_bt_flat,
                                    out=k_g.view(
                                        rows * self._fia_contig_max_pages,
                                        self.page_block_tokens,
                                        self.cfg.head_dim,
                                    ),
                                )
                                torch.index_select(
                                    v_3d,
                                    0,
                                    contig_bt_flat,
                                    out=v_g.view(
                                        rows * self._fia_contig_max_pages,
                                        self.page_block_tokens,
                                        self.cfg.head_dim,
                                    ),
                                )
                            if fia_decode_tasks is not None:
                                cs = torch.npu.current_stream()
                                ev = torch.npu.ExternalEvent()
                                ev.wait(cs)
                                ev.reset(cs)
                                torch.npu.graph_task_group_begin(cs)
                                torch.ops.npu.npu_fused_infer_attention_score.out(
                                    q_4d,
                                    k_g,
                                    v_g,
                                    num_heads=g_q,
                                    num_key_value_heads=1,
                                    input_layout="BSND",
                                    scale=self.sm_scale,
                                    actual_seq_lengths_kv=kv_cap,
                                    workspace=fia_decode_ws,
                                    out=[out_4d, self.fia_lse_empty],
                                )
                                handle = torch.npu.graph_task_group_end(cs)
                                fia_decode_tasks.append(
                                    (handle, ev, q_4d, k_g, v_g, block_table_npu, out_4d)
                                )
                            else:
                                torch.ops.npu.npu_fused_infer_attention_score.out(
                                    q_4d,
                                    k_g,
                                    v_g,
                                    num_heads=g_q,
                                    num_key_value_heads=1,
                                    input_layout="BSND",
                                    scale=self.sm_scale,
                                    actual_seq_lengths_kv=kv_cap,
                                    workspace=fia_decode_ws,
                                    out=[out_4d, self.fia_lse_empty],
                                )
                        elif fia_decode_tasks is not None:
                            cs = torch.npu.current_stream()
                            ev = torch.npu.ExternalEvent()
                            ev.wait(cs)
                            ev.reset(cs)
                            torch.npu.graph_task_group_begin(cs)
                            torch.ops.npu.npu_fused_infer_attention_score.out(
                                q_4d,
                                k_3d,
                                v_3d,
                                num_heads=g_q,
                                num_key_value_heads=1,
                                input_layout="BSND",
                                scale=self.sm_scale,
                                block_table=block_table_npu,
                                block_size=self.page_block_tokens,
                                actual_seq_lengths_kv=kv_cap,
                                workspace=fia_decode_ws,
                                out=[out_4d, self.fia_lse_empty],
                            )
                            handle = torch.npu.graph_task_group_end(cs)
                            fia_decode_tasks.append(
                                (handle, ev, q_4d, k_3d, v_3d, block_table_npu, out_4d)
                            )
                        else:
                            torch.ops.npu.npu_fused_infer_attention_score.out(
                                q_4d,
                                k_3d,
                                v_3d,
                                num_heads=g_q,
                                num_key_value_heads=1,
                                input_layout="BSND",
                                scale=self.sm_scale,
                                block_table=block_table_npu,
                                block_size=self.page_block_tokens,
                                actual_seq_lengths_kv=kv_cap,
                                workspace=fia_decode_ws,
                                out=[out_4d, self.fia_lse_empty],
                            )
                        if self.n_kv_local > 1:
                            attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                    ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
                elif fia_verify_ws is not None and fia_verify_cu_q is not None:
                    kv_cap = [fia_verify_kv_len] * num_seqs
                    g_q = self.n_q_per_kv
                    for kh in range(self.n_kv_local):
                        if self.n_kv_local > 1:
                            assert self.q_kv_sub_buf is not None and self.attn_kv_sub_buf is not None
                            k_3d = self.k_caches[ql, kh]
                            v_3d = self.v_caches[ql, kh]
                            q_kh = self.q_kv_sub_buf[kh, :rows]
                            q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                            out_kh = self.attn_kv_sub_buf[kh, :rows]
                        else:
                            k_3d = self.k_caches[ql].view(
                                self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                            )
                            v_3d = self.v_caches[ql].view(
                                self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                            )
                            q_kh = q_b
                            out_kh = attn_heads
                        if self.use_fia_contig_kv:
                            assert (
                                self._fia_contig_k_buf is not None
                                and self._fia_contig_v_buf is not None
                            )
                            width_v = rows // num_seqs
                            q_4d = q_kh.view(num_seqs, width_v, g_q, self.cfg.head_dim)
                            out_4d = out_kh.view(num_seqs, width_v, g_q, self.cfg.head_dim)
                            k_g = self._fia_contig_k_buf[:num_seqs]
                            v_g = self._fia_contig_v_buf[:num_seqs]
                            if use_fused_contig_gather:
                                ops.qsa_gather_contig_kv(
                                    k_3d,
                                    v_3d,
                                    block_table_npu[:num_seqs],
                                    positions_npu[:rows],
                                    k_g,
                                    v_g,
                                    row_stride=width_v,
                                )
                            else:
                                assert contig_bt_flat is not None
                                torch.index_select(
                                    k_3d,
                                    0,
                                    contig_bt_flat,
                                    out=k_g.view(
                                        num_seqs * self._fia_contig_max_pages,
                                        self.page_block_tokens,
                                        self.cfg.head_dim,
                                    ),
                                )
                                torch.index_select(
                                    v_3d,
                                    0,
                                    contig_bt_flat,
                                    out=v_g.view(
                                        num_seqs * self._fia_contig_max_pages,
                                        self.page_block_tokens,
                                        self.cfg.head_dim,
                                    ),
                                )
                            q_lens_v = [width_v] * num_seqs
                            if fia_verify_tasks is not None:
                                cs = torch.npu.current_stream()
                                ev = torch.npu.ExternalEvent()
                                ev.wait(cs)
                                ev.reset(cs)
                                torch.npu.graph_task_group_begin(cs)
                                torch.ops.npu.npu_fused_infer_attention_score.out(
                                    q_4d,
                                    k_g,
                                    v_g,
                                    num_heads=g_q,
                                    num_key_value_heads=1,
                                    input_layout="BSND",
                                    scale=self.sm_scale,
                                    actual_seq_lengths=q_lens_v,
                                    actual_seq_lengths_kv=kv_cap,
                                    atten_mask=self.fia_causal_mask,
                                    sparse_mode=3,
                                    workspace=fia_verify_ws,
                                    out=[out_4d, self.fia_lse_empty],
                                )
                                handle = torch.npu.graph_task_group_end(cs)
                                fia_verify_tasks.append(
                                    (handle, ev, q_4d, k_g, v_g, block_table_npu, out_4d)
                                )
                            else:
                                torch.ops.npu.npu_fused_infer_attention_score.out(
                                    q_4d,
                                    k_g,
                                    v_g,
                                    num_heads=g_q,
                                    num_key_value_heads=1,
                                    input_layout="BSND",
                                    scale=self.sm_scale,
                                    actual_seq_lengths=q_lens_v,
                                    actual_seq_lengths_kv=kv_cap,
                                    atten_mask=self.fia_causal_mask,
                                    sparse_mode=3,
                                    workspace=fia_verify_ws,
                                    out=[out_4d, self.fia_lse_empty],
                                )
                        elif fia_verify_tasks is not None:
                            cs = torch.npu.current_stream()
                            ev = torch.npu.ExternalEvent()
                            ev.wait(cs)
                            ev.reset(cs)
                            torch.npu.graph_task_group_begin(cs)
                            torch.ops.npu.npu_fused_infer_attention_score.out(
                                q_kh,
                                k_3d,
                                v_3d,
                                num_heads=g_q,
                                num_key_value_heads=1,
                                input_layout="TND",
                                scale=self.sm_scale,
                                block_table=block_table_npu,
                                block_size=self.page_block_tokens,
                                actual_seq_lengths=fia_verify_cu_q,
                                actual_seq_lengths_kv=kv_cap,
                                atten_mask=self.fia_causal_mask,
                                sparse_mode=3,
                                workspace=fia_verify_ws,
                                out=[out_kh, self.fia_lse_empty],
                            )
                            handle = torch.npu.graph_task_group_end(cs)
                            fia_verify_tasks.append(
                                (handle, ev, q_kh, k_3d, v_3d, block_table_npu, out_kh)
                            )
                        else:
                            torch.ops.npu.npu_fused_infer_attention_score.out(
                                q_kh,
                                k_3d,
                                v_3d,
                                num_heads=g_q,
                                num_key_value_heads=1,
                                input_layout="TND",
                                scale=self.sm_scale,
                                block_table=block_table_npu,
                                block_size=self.page_block_tokens,
                                actual_seq_lengths=fia_verify_cu_q,
                                actual_seq_lengths_kv=kv_cap,
                                atten_mask=self.fia_causal_mask,
                                sparse_mode=3,
                                workspace=fia_verify_ws,
                                out=[out_kh, self.fia_lse_empty],
                            )
                        if self.n_kv_local > 1:
                            attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                    ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
                elif (
                    fia_sparse_tiled_ws is not None
                    and lc_tile_n > 0
                    and lc_bt_flat is not None
                    and lc_tile_row_mask is not None
                    and lc_tile_denom is not None
                    and lc_tile_min_pos is not None
                    and lc_tile_max_pos is not None
                    and (
                        use_fused_cube_epi
                        or (lc_tile_future_mask is not None and lc_tile_local_mask is not None)
                    )
                    and lc_tile_tts is not None
                    and lc_tile_n <= self.sparse_k_buf.shape[0]
                ):
                    _tm = QWEN4_LONGCTX_PREFILL_TILE_M
                    st_q = (
                        (
                            iq_b.view(
                                lc_tile_n,
                                _tm,
                                self.cfg.indexer_n_heads,
                                self.cfg.indexer_head_dim,
                            ).float()
                            * lc_tile_row_mask
                        ).sum(dim=1)
                        / lc_tile_denom
                    ).to(torch.bfloat16)
                    k_flat = torch.index_select(
                        self.idx_k_comp_caches[ql], 0, lc_bt_flat
                    ).view(lc_cube_max_blks, self.cfg.indexer_head_dim)
                    dots = torch.mm(
                        st_q.reshape(
                            lc_tile_n * self.cfg.indexer_n_heads, self.cfg.indexer_head_dim
                        ),
                        k_flat.transpose(0, 1),
                    )
                    if use_fused_cube_epi:
                        sc_need = lc_tile_n * lc_cube_max_blks
                        sc_buf = (
                            self.idx_scores_buf.view(-1)[:sc_need].view(
                                lc_tile_n, lc_cube_max_blks
                            )
                            if sc_need <= self.idx_scores_buf.numel()
                            else torch.empty(
                                (lc_tile_n, lc_cube_max_blks),
                                dtype=torch.float32,
                                device=self.device,
                            )
                        )
                        ops.qsa_cube_idx_score_epilogue(
                            dots, lc_tile_max_pos, sc_buf, min_pos=lc_tile_min_pos
                        )
                    else:
                        assert lc_tile_future_mask is not None and lc_tile_local_mask is not None
                        sc_buf = (
                            torch.relu(dots.float())
                            .view(lc_tile_n, self.cfg.indexer_n_heads, lc_cube_max_blks)
                            .sum(dim=1)
                        )
                        sc_buf.masked_fill_(lc_tile_future_mask, -1.0e30)
                        sc_buf.masked_fill_(lc_tile_local_mask, 1.0e20)
                    _, topk_b = torch.topk(
                        sc_buf, k=self.topk_blocks, dim=-1, largest=True, sorted=False
                    )
                    sparse_blks = topk_b.to(torch.int32)
                    if ops.has_qsa_tile_mean_and_sort and self.topk_blocks <= 1024:
                        ops.qsa_sort_int32_rows(sparse_blks, sparse_blks)
                    else:
                        sparse_blks, _ = torch.sort(sparse_blks, dim=-1)
                    k_sp = self.sparse_k_buf[:lc_tile_n]
                    v_sp = self.sparse_v_buf[:lc_tile_n]
                    q_cap = [_tm] * lc_tile_n
                    kv_cap = [self.sparse_kv_stride] * lc_tile_n
                    g_q = self.n_q_per_kv
                    for kh in range(self.n_kv_local):
                        if self.n_kv_local > 1:
                            assert (
                                self.q_kv_sub_buf is not None
                                and self.attn_kv_sub_buf is not None
                            )
                            k_src = self.k_caches[ql, kh]
                            v_src = self.v_caches[ql, kh]
                            q_kh = self.q_kv_sub_buf[kh, :rows]
                            q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                            out_kh = self.attn_kv_sub_buf[kh, :rows]
                        else:
                            k_src = self.k_caches[ql]
                            v_src = self.v_caches[ql]
                            q_kh = q_b
                            out_kh = attn_heads
                        ops.qsa_gather_sparse_kv(
                            k_src,
                            v_src,
                            block_table_npu,
                            lc_tile_max_pos,
                            lc_tile_tts,
                            sparse_blks,
                            k_sp,
                            v_sp,
                        )
                        q_4d = q_kh.view(lc_tile_n, _tm, g_q, self.cfg.head_dim)
                        out_4d = out_kh.view(lc_tile_n, _tm, g_q, self.cfg.head_dim)
                        if fia_sparse_tiled_tasks is not None:
                            cs = torch.npu.current_stream()
                            ev = torch.npu.ExternalEvent()
                            ev.wait(cs)
                            ev.reset(cs)
                            torch.npu.graph_task_group_begin(cs)
                            torch.ops.npu.npu_fused_infer_attention_score.out(
                                q_4d,
                                k_sp,
                                v_sp,
                                num_heads=g_q,
                                num_key_value_heads=1,
                                input_layout="BSND",
                                scale=self.sm_scale,
                                actual_seq_lengths=q_cap,
                                actual_seq_lengths_kv=kv_cap,
                                atten_mask=self.fia_causal_mask,
                                sparse_mode=3,
                                workspace=fia_sparse_tiled_ws,
                                out=[out_4d, self.fia_lse_empty],
                            )
                            handle = torch.npu.graph_task_group_end(cs)
                            fia_sparse_tiled_tasks.append((handle, ev, q_4d, k_sp, v_sp, out_4d))
                        else:
                            torch.ops.npu.npu_fused_infer_attention_score.out(
                                q_4d,
                                k_sp,
                                v_sp,
                                num_heads=g_q,
                                num_key_value_heads=1,
                                input_layout="BSND",
                                scale=self.sm_scale,
                                actual_seq_lengths=q_cap,
                                actual_seq_lengths_kv=kv_cap,
                                atten_mask=self.fia_causal_mask,
                                sparse_mode=3,
                                workspace=fia_sparse_tiled_ws,
                                out=[out_4d, self.fia_lse_empty],
                            )
                        if self.n_kv_local > 1:
                            attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                    ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
                elif (
                    self.has_fia_paged_op
                    and is_longctx
                    and not is_decode
                    and not is_verify
                    and q_lens_list is not None
                    and start_pos_list is not None
                    and rows >= 64
                ):
                    attn_heads = qwen4_qsa_prefill_sparse_fia(
                        ops,
                        q_b,
                        g_b,
                        iq_b,
                        self.k_caches[ql],
                        self.v_caches[ql],
                        self.idx_k_comp_caches[ql],
                        block_table_npu,
                        q_lens_list,
                        start_pos_list,
                        self.fia_causal_mask,
                        self.sparse_k_buf,
                        self.sparse_v_buf,
                        num_heads=self.n_q_local,
                        sm_scale=self.sm_scale,
                        topk_blocks=self.topk_blocks,
                        sparse_plan=qsa_sparse_prefill_plan,
                        out_buf=attn_heads,
                    )
                else:
                    sparse_blks: torch.Tensor | None = None
                    if is_longctx:
                        if lc_bt_flat is not None and (
                            use_fused_cube_epi or lc_idx_mask is not None
                        ):
                            if num_seqs == 1:
                                k_flat = torch.index_select(
                                    self.idx_k_comp_caches[ql], 0, lc_bt_flat
                                ).view(lc_cube_max_blks, self.cfg.indexer_head_dim)
                                dots = torch.mm(
                                    iq_b.view(
                                        rows * self.cfg.indexer_n_heads,
                                        self.cfg.indexer_head_dim,
                                    ),
                                    k_flat.transpose(0, 1),
                                )
                            else:
                                k_flat = torch.index_select(
                                    self.idx_k_comp_caches[ql], 0, lc_bt_flat
                                ).view(num_seqs, lc_cube_max_blks, self.cfg.indexer_head_dim)
                                iq_grp = iq_b.view(
                                    num_seqs,
                                    (rows // num_seqs) * self.cfg.indexer_n_heads,
                                    self.cfg.indexer_head_dim,
                                )
                                dots = torch.bmm(iq_grp, k_flat.transpose(1, 2))
                            if use_fused_cube_epi:
                                sc_need = rows * lc_cube_max_blks
                                sc_buf = (
                                    self.idx_scores_buf.view(-1)[:sc_need].view(
                                        rows, lc_cube_max_blks
                                    )
                                    if sc_need <= self.idx_scores_buf.numel()
                                    else torch.empty(
                                        (rows, lc_cube_max_blks),
                                        dtype=torch.float32,
                                        device=self.device,
                                    )
                                )
                                ops.qsa_cube_idx_score_epilogue(dots, positions_npu, sc_buf)
                            else:
                                assert lc_idx_mask is not None
                                sc_buf = (
                                    torch.relu(dots.float())
                                    .view(rows, self.cfg.indexer_n_heads, lc_cube_max_blks)
                                    .sum(dim=1)
                                )
                                sc_buf.masked_fill_(lc_idx_mask, -1.0e30)
                            _, topk_b = torch.topk(
                                sc_buf, k=self.topk_blocks, dim=-1, largest=True, sorted=False
                            )
                            sparse_blks = topk_b.to(torch.int32)
                        else:
                            max_blks = max(
                                self.topk_blocks, min(self.max_idx_blocks, max_kv_len // 4)
                            )
                            if (
                                rows <= self.idx_scores_buf.shape[0]
                                and max_blks <= self.idx_scores_buf.shape[1]
                            ):
                                sc_buf = self.idx_scores_buf[:rows, :max_blks]
                            else:
                                sc_buf = torch.empty(
                                    (rows, max_blks), dtype=torch.float32, device=self.device
                                )
                            ops.qsa_idx_score(
                                iq_b,
                                self.idx_k_comp_caches[ql],
                                block_table_npu,
                                positions_npu,
                                tok_to_seq_npu,
                                sc_buf,
                            )
                            _, topk_b = torch.topk(
                                sc_buf, k=self.topk_blocks, dim=-1, largest=True, sorted=False
                            )
                            sparse_blks = topk_b.to(torch.int32)
                    if fia_sparse_ws is not None and sparse_blks is not None and rows <= self.sparse_k_buf.shape[0]:
                        k_sp = self.sparse_k_buf[:rows]
                        v_sp = self.sparse_v_buf[:rows]
                        kv_cap = [self.sparse_kv_stride] * rows
                        g_q = self.n_q_per_kv
                        for kh in range(self.n_kv_local):
                            if self.n_kv_local > 1:
                                assert self.q_kv_sub_buf is not None and self.attn_kv_sub_buf is not None
                                k_src = self.k_caches[ql, kh]
                                v_src = self.v_caches[ql, kh]
                                q_kh = self.q_kv_sub_buf[kh, :rows]
                                q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                                out_kh = self.attn_kv_sub_buf[kh, :rows]
                            else:
                                k_src = self.k_caches[ql]
                                v_src = self.v_caches[ql]
                                q_kh = q_b
                                out_kh = attn_heads
                            ops.qsa_gather_sparse_kv(
                                k_src,
                                v_src,
                                block_table_npu,
                                positions_npu,
                                tok_to_seq_npu,
                                sparse_blks,
                                k_sp,
                                v_sp,
                            )
                            q_4d = q_kh.unsqueeze(1)
                            out_4d = out_kh.unsqueeze(1)
                            if fia_sparse_tasks is not None:
                                cs = torch.npu.current_stream()
                                ev = torch.npu.ExternalEvent()
                                ev.wait(cs)
                                ev.reset(cs)
                                torch.npu.graph_task_group_begin(cs)
                                torch.ops.npu.npu_fused_infer_attention_score.out(
                                    q_4d,
                                    k_sp,
                                    v_sp,
                                    num_heads=g_q,
                                    num_key_value_heads=1,
                                    input_layout="BSND",
                                    scale=self.sm_scale,
                                    actual_seq_lengths_kv=kv_cap,
                                    workspace=fia_sparse_ws,
                                    out=[out_4d, self.fia_lse_empty],
                                )
                                handle = torch.npu.graph_task_group_end(cs)
                                fia_sparse_tasks.append((handle, ev, q_4d, k_sp, v_sp, out_4d))
                            else:
                                torch.ops.npu.npu_fused_infer_attention_score.out(
                                    q_4d,
                                    k_sp,
                                    v_sp,
                                    num_heads=g_q,
                                    num_key_value_heads=1,
                                    input_layout="BSND",
                                    scale=self.sm_scale,
                                    actual_seq_lengths_kv=kv_cap,
                                    workspace=fia_sparse_ws,
                                    out=[out_4d, self.fia_lse_empty],
                                )
                            if self.n_kv_local > 1:
                                attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                        ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
                    else:
                        if not self._qsa_splitk_allowed:
                            num_splits = 1
                        else:
                            num_splits = (
                                qsa_num_splits_override
                                if qsa_num_splits_override > 0
                                else choose_qsa_splitk(rows, max_kv_len, ops._aiv_cores)
                            )
                        ops.qsa_paged_gqa_gated(
                            q_b,
                            g_b,
                            self.k_caches[ql],
                            self.v_caches[ql],
                            block_table_npu,
                            positions_npu,
                            tok_to_seq_npu,
                            attn_heads,
                            sparse_blks=sparse_blks,
                            part_o=self.gqa_part_o,
                            part_m=self.gqa_part_m,
                            part_l=self.gqa_part_l,
                            num_splits=num_splits,
                            sm_scale=self.sm_scale,
                        )
                attn_partial = dense_bf16_gemm(
                    attn_heads.reshape(rows, self.q_out_local_dim),
                    qsa.w_o_t,
                    out=self.attn_partial_buf[:rows],
                )
            else:
                assert lyr.gdn is not None
                gdn = lyr.gdn
                gl = gdn.gdn_idx
                gdn_dim = int(gdn.w_qkvzba_t.shape[1])
                gdn_need = rows * gdn_dim
                qkvzba_out = (
                    self.qkv_proj_buf.view(-1)[:gdn_need].view(rows, gdn_dim)
                    if gdn_need <= self.qkv_proj_buf.numel()
                    else None
                )
                qkvzba = dense_bf16_gemm(ax, gdn.w_qkvzba_t, out=qkvzba_out)
                fused_apc_conv = (
                    apc_plan is not None
                    and self._apc_gdn_conv_states is not None
                    and apc_plan.gdn_conv_end_rows_i32 is not None
                    and apc_plan.ckpt_dst_i32 is not None
                    and should_use_qwen4_fused_apc_gdn_conv_save(
                        gdn_conv_fast=apc_plan.gdn_conv_fast,
                        has_kernel=ops.has_gdn_conv1d_prefill_apc,
                        is_decode=is_decode,
                        is_verify=is_verify,
                        rows=rows,
                        num_seqs=num_seqs,
                        num_ckpts=int(apc_plan.ckpt_dst_i32.numel()),
                    )
                )
                if (
                    apc_plan is not None
                    and self._apc_gdn_conv_states is not None
                    and not fused_apc_conv
                ):
                    if apc_plan.gdn_conv_fast and apc_plan.gdn_conv_src_i64 is not None:
                        gdn_snaps = (
                            qkvzba[:, : self.gdn_conv_dim]
                            .index_select(0, apc_plan.gdn_conv_src_i64)
                            .view(-1, 3, self.gdn_conv_dim)
                        )
                        self._apc_gdn_conv_states[gl].index_copy_(
                            0, apc_plan.ckpt_dst_i64, gdn_snaps
                        )
                    else:
                        zero_gdn = torch.zeros(
                            (3, self.gdn_conv_dim), dtype=torch.bfloat16, device=self.device
                        )
                        for slot, beg, end, spos, rel_rows, ckpt_ids in apc_plan.seq_entries:
                            prev_gdn = zero_gdn if spos == 0 else self.gdn_conv_states[gl, slot]
                            full_qkv = torch.cat(
                                [prev_gdn, qkvzba[beg:end, : self.gdn_conv_dim]], dim=0
                            )
                            for rel, cid in zip(rel_rows, ckpt_ids, strict=True):
                                self._apc_gdn_conv_states[gl, cid].copy_(full_qkv[rel + 1 : rel + 4])
                use_lcp_apc = (
                    lcp_apc_save_row_npu is not None
                    and lcp_apc_save_dst_npu is not None
                    and self._apc_gdn_conv_states is not None
                    and self._apc_gdn_ssm_states is not None
                )
                qkv_conv = ops.gdn_conv1d(
                    qkvzba,
                    gdn.conv_w,
                    self.gdn_conv_states[gl],
                    self.gdn_conv_out_buf[:rows],
                    qsl_npu,
                    req_slots_npu,
                    positions_npu,
                    num_seqs=num_seqs,
                    conv_dim=self.gdn_conv_dim,
                    is_decode=is_decode,
                    save_states=self.save_gdn_conv_states[gl] if is_verify else None,
                    apc_conv_states=(
                        self._apc_gdn_conv_states[gl]
                        if ((fused_apc_conv or use_lcp_apc) and self._apc_gdn_conv_states is not None)
                        else None
                    ),
                    apc_src_rows=(
                        apc_plan.gdn_conv_end_rows_i32
                        if (fused_apc_conv and apc_plan is not None)
                        else (lcp_apc_save_row_npu if use_lcp_apc else None)
                    ),
                    apc_dst_ids=(
                        apc_plan.ckpt_dst_i32
                        if (fused_apc_conv and apc_plan is not None)
                        else (lcp_apc_save_dst_npu if use_lcp_apc else None)
                    ),
                )
                if use_chunk_gdn:
                    assert (
                        req_slots_list is not None
                        and q_lens_list is not None
                        and start_pos_list is not None
                    )
                    gdn_out_2d = qwen4_gdn_chunk_prefill_npu(
                        ops,
                        qkv_conv,
                        qkvzba,
                        self.gdn_ssm_states[gl],
                        gdn.a_log,
                        gdn.dt_bias,
                        gdn.norm_w,
                        req_slots_list,
                        q_lens_list,
                        start_pos_list,
                        n_k=self.n_k_local,
                        n_v=self.n_v_local,
                        conv_dim=self.gdn_conv_dim,
                        eps=self.eps,
                        gate_is_sigmoid=self.gate_is_sigmoid,
                        actual_seq_lengths_npu=gdn_seq_lens_npu,
                        q_l2_buf=self.gdn_prefill_q,
                        k_l2_buf=self.gdn_prefill_k,
                        v_in_buf=self.gdn_prefill_v,
                        beta_buf=self.gdn_prefill_beta,
                        g_buf=self.gdn_prefill_g,
                        init_states_buf=self.gdn_prefill_init_s,
                        out_buf=self.gdn_out_buf,
                        y_chunk_buf=self.gdn_y_chunk_buf,
                        apc_gdn_segments=apc_plan.gdn_segments if apc_plan is not None else None,
                        apc_save_ssm_states=(
                            self._apc_gdn_ssm_states[gl]
                            if (apc_plan is not None and self._apc_gdn_ssm_states is not None)
                            else None
                        ),
                        apc_gdn_graph_cache=self._apc_gdn_graph_cache,
                        apc_gdn_chunk_plans=(
                            apc_plan.gdn_chunk_plans if apc_plan is not None else None
                        ),
                        apc_gdn_all_wy=(apc_plan.gdn_all_wy if apc_plan is not None else False),
                    )
                elif wy_prefill_plan is not None and self._apc_gdn_graph_cache is not None:
                    gdn_out_2d = qwen4_gdn_wy_prefill_npu(
                        ops,
                        self._apc_gdn_graph_cache,
                        wy_prefill_plan,
                        qkv_conv,
                        qkvzba,
                        self.gdn_ssm_states[gl],
                        gdn.a_log,
                        gdn.dt_bias,
                        gdn.norm_w,
                        n_k=self.n_k_local,
                        n_v=self.n_v_local,
                        conv_dim=self.gdn_conv_dim,
                        eps=self.eps,
                        gate_is_sigmoid=self.gate_is_sigmoid,
                        out_buf=self.gdn_out_buf,
                    )
                else:
                    gdn_out = ops.gdn_delta_recurrence_gated_norm(
                        qkv_conv,
                        qkvzba,
                        self.gdn_ssm_states[gl],
                        gdn.a_log,
                        gdn.dt_bias,
                        gdn.norm_w,
                        self.gdn_out_buf[:rows],
                        qsl_npu,
                        req_slots_npu,
                        positions_npu,
                        num_seqs=num_seqs,
                        n_k=self.n_k_local,
                        n_v=self.n_v_local,
                        conv_dim=self.gdn_conv_dim,
                        eps=self.eps,
                        gate_is_sigmoid=self.gate_is_sigmoid,
                        is_decode=is_decode,
                        save_ssm_states=self.save_gdn_ssm_states[gl] if is_verify else None,
                        save_ssm_deltas=(
                            self.save_gdn_ssm_deltas[gl]
                            if (is_verify and self.save_gdn_ssm_deltas is not None)
                            else None
                        ),
                        apc_ssm_states=(
                            self._apc_gdn_ssm_states[gl]
                            if (use_lcp_apc and self._apc_gdn_ssm_states is not None)
                            else None
                        ),
                        apc_save_row=lcp_apc_save_row_npu if use_lcp_apc else None,
                        apc_save_dst=lcp_apc_save_dst_npu if use_lcp_apc else None,
                        y_raw=self.gdn_y_chunk_buf[:rows],
                        v_splits=choose_qwen4_gdn_v_splits(
                            num_seqs, self.n_v_local, ops._aiv_cores, rows=rows
                        ),
                    )
                    gdn_out_2d = gdn_out.view(rows, self.n_v_local * self.cfg.linear_value_head_dim)
                attn_partial = dense_bf16_gemm(
                    gdn_out_2d, gdn.w_out_t, out=self.attn_partial_buf[:rows]
                )

            attn_fused_hc = False
            if in_sp:
                if rows_pad > rows:
                    self.attn_partial_buf[rows:rows_pad].zero_()
                    attn_rs_in = self.attn_partial_buf[:rows_pad]
                else:
                    attn_rs_in = attn_partial
                rs_ptrs, rs_ep = self._resolve_p2p_rs_hc_mc_handles(local_rows)
                if (
                    rs_ptrs is not None
                    and rs_ep is not None
                    and attn_rs_in.is_contiguous()
                    and hyper_cur.is_contiguous()
                    and attn_inj.is_contiguous()
                    and hc_n.is_contiguous()
                ):
                    ops.p2p_rs_hc_combine_rmsnorm_mc(
                        attn_rs_in,
                        rs_ptrs,
                        rs_ep,
                        hyper_cur,
                        attn_inj,
                        next_w=lyr.mlp_hc.norm_w,
                        next_h_norm=hc_n,
                        rank=self.rank,
                        world_size=self.world_size,
                        eps=self.eps,
                    )
                    attn_fused_hc = True
                else:
                    attn_sub = comm.reduce_scatter_bf16(
                        attn_rs_in, output=self.sp_rs_buf[:local_rows]
                    )
            else:
                p2p_ptrs, p2p_ep = (
                    self._resolve_p2p_ar_handles(rows, is_moe=False)
                    if ops.has_p2p_ar_hc_combine_rmsnorm
                    else (None, None)
                )
                if (
                    p2p_ptrs is not None
                    and p2p_ep is not None
                    and attn_partial.is_contiguous()
                    and hyper_cur.is_contiguous()
                    and attn_inj.is_contiguous()
                    and hc_n.is_contiguous()
                ):
                    ops.p2p_ar_hc_combine_rmsnorm(
                        attn_partial,
                        p2p_ptrs,
                        p2p_ep,
                        hyper_cur,
                        attn_inj,
                        next_w=lyr.mlp_hc.norm_w,
                        next_h_norm=hc_n,
                        rank=self.rank,
                        world_size=self.world_size,
                        eps=self.eps,
                    )
                    attn_fused_hc = True
                else:
                    attn_sub = comm.all_reduce_bf16(
                        attn_partial,
                        output=None if attn_partial.is_contiguous() else self.ar_out_buf[:rows],
                        prefer_p2p=p2p_ptrs is not None,
                    )

            if not attn_fused_hc:
                # Fused Attn HC combine + MLP HC norm
                ops.hc_combine_and_rmsnorm(
                    hyper_cur,
                    attn_sub,
                    attn_inj,
                    next_w=lyr.mlp_hc.norm_w,
                    next_h_norm=hc_n,
                    eps=self.eps,
                )

            # ---- MoE Sublayer ----
            mx_local, mlp_inj = self._hc_pre_mix(hc_n, lyr.mlp_hc)
            assert mlp_inj is not None
            if in_sp:
                mx_full = comm.all_gather_bf16(mx_local, output=self.sp_ag_buf[:rows_pad])
                mx = mx_full[:rows]
            else:
                mx = mx_local

            has_deepstack_add = deepstack_buf is not None and i < deepstack_buf.shape[0]
            can_fuse_moe_hc = not has_deepstack_add
            if can_fuse_moe_hc:
                if i + 1 == self.cfg.ple_layer_idx and self.ple is not None:
                    fuse_next_w: torch.Tensor | None = None
                    fuse_next_hn: torch.Tensor | None = None
                elif i + 1 < self.cfg.num_hidden_layers:
                    fuse_next_w = self.layers[i + 1].attn_hc.norm_w
                    fuse_next_hn = hc_n
                else:
                    fuse_next_w = self.final_hc.norm_w
                    fuse_next_hn = hc_n
            else:
                fuse_next_w = None
                fuse_next_hn = None

            moe_sub = self._run_moe_sublayer(
                mx,
                lyr.moe,
                rows=rows,
                in_sp=in_sp,
                rows_pad=rows_pad,
                local_rows=local_rows,
                fuse_hyper=hyper_cur if can_fuse_moe_hc else None,
                fuse_inj=mlp_inj if can_fuse_moe_hc else None,
                fuse_next_w=fuse_next_w,
                fuse_next_h_norm=fuse_next_hn,
            )

            # Fused MLP HC combine + next layer's Attn HC norm (or final_hc norm on last layer).
            # Leave un-normed after Layer (ple_layer_idx - 1) because PLE mutates hyper first!
            if moe_sub is None:
                pass
            elif i + 1 == self.cfg.ple_layer_idx and self.ple is not None:
                ops.hc_combine_and_rmsnorm(hyper_cur, moe_sub, mlp_inj, next_w=None, eps=self.eps)
                if has_deepstack_add and deepstack_buf is not None:
                    hyper_cur.add_(deepstack_buf[i].repeat(1, self.cfg.hc_count))
            elif has_deepstack_add and deepstack_buf is not None:
                ops.hc_combine_and_rmsnorm(hyper_cur, moe_sub, mlp_inj, next_w=None, eps=self.eps)
                hyper_cur.add_(deepstack_buf[i].repeat(1, self.cfg.hc_count))
                next_w = (
                    self.layers[i + 1].attn_hc.norm_w
                    if i + 1 < self.cfg.num_hidden_layers
                    else self.final_hc.norm_w
                )
                hc_n = ops.grouped_gemma_rmsnorm(
                    hyper_cur, next_w, self.hc_norm_buf[:local_rows], eps=self.eps
                )
            elif i + 1 < self.cfg.num_hidden_layers:
                ops.hc_combine_and_rmsnorm(
                    hyper_cur,
                    moe_sub,
                    mlp_inj,
                    next_w=self.layers[i + 1].attn_hc.norm_w,
                    next_h_norm=hc_n,
                    eps=self.eps,
                )
            else:
                ops.hc_combine_and_rmsnorm(
                    hyper_cur,
                    moe_sub,
                    mlp_inj,
                    next_w=self.final_hc.norm_w,
                    next_h_norm=hc_n,
                    eps=self.eps,
                )

        # Capture post-Layer-39 4-stream hyper BEFORE final_hc collapse for MTP!
        if capture_multi_hidden:
            if in_sp:
                comm.all_gather_bf16(hyper_cur, output=self.target_multi_hidden_buf[:rows_pad])
            else:
                self.target_multi_hidden_buf[:rows].copy_(hyper_cur)

        # Final HC collapse (`has_inject=False`) -> [rows, 2048]
        final_local, _ = self._hc_pre_mix(hc_n, self.final_hc)
        if in_sp:
            return comm.all_gather_bf16(final_local, output=self.sp_ag_buf[:rows_pad])[:rows]
        return final_local

    def _capture_decode_graphs(self) -> None:
        import torch_npu

        buckets = [b for b in QWEN4_DECODE_GRAPH_BUCKETS if b <= self.max_seqs]
        capture_mh = self.mtp_drafter is not None
        fia_cap_kv = min(16, self._fia_decode_max_kv)
        for b in buckets:
            self.token_ids_npu[:b].zero_()
            self.positions_npu[:b].fill_(1)
            self.req_slots_npu[:b].fill_(self.dummy_slot)
            self.slot_mapping_npu[:b].fill_(-1)
            self.block_table_npu[:b].fill_(self.dummy_kv_page)

            ws_b: torch.Tensor | None = None
            if self.use_fia_decode_graph:
                q_ws_b = (
                    self.q_kv_sub_buf[0, :b] if self.q_kv_sub_buf is not None else self.q_buf[:b]
                )
                if self.use_fia_contig_kv:
                    assert (
                        self._fia_contig_k_buf is not None
                        and self._fia_contig_v_buf is not None
                    )
                    ws_b = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_b.unsqueeze(1),
                        self._fia_contig_k_buf[:b],
                        self._fia_contig_v_buf[:b],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths_kv=[self._fia_contig_kv_cap] * b,
                    )
                else:
                    k0_3d = (
                        self.k_caches[0, 0]
                        if self.n_kv_local > 1
                        else self.k_caches[0].view(
                            self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                        )
                    )
                    v0_3d = (
                        self.v_caches[0, 0]
                        if self.n_kv_local > 1
                        else self.v_caches[0].view(
                            self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                        )
                    )
                    ws_b = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_b.unsqueeze(1),
                        k0_3d,
                        v0_3d,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        block_table=self.block_table_npu[:b],
                        block_size=self.page_block_tokens,
                        actual_seq_lengths_kv=[self._fia_decode_max_kv] * b,
                    )
                self.decode_fia_ws[b] = ws_b

            def _run(
                _b: int = b,
                _ws: torch.Tensor | None = ws_b,
                _tasks: list[Any] | None = None,
            ) -> None:
                h_out = self._forward_backbone(
                    tokens_npu=self.token_ids_npu[:_b],
                    positions_npu=self.positions_npu[:_b],
                    req_slots_npu=self.req_slots_npu[:_b],
                    slot_mapping_npu=self.slot_mapping_npu[:_b],
                    block_table_npu=self.block_table_npu[:_b],
                    qsl_npu=self.decode_qsl_npu[: _b + 1],
                    tok_to_seq_npu=self.decode_tok_to_seq_npu[:_b],
                    rows=_b,
                    num_seqs=_b,
                    is_decode=True,
                    is_verify=False,
                    is_longctx=False,
                    max_kv_len=2048,
                    capture_multi_hidden=capture_mh,
                    fia_decode_ws=_ws,
                    fia_decode_tasks=_tasks,
                    fia_decode_kv_len=fia_cap_kv,
                )
                dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_b])
                self.comm.top2_argmax(
                    self.local_logits_buf[:_b],
                    vocab_per_rank=self.vocab_per_rank,
                    out_tokens=self.out_tokens_npu[:_b],
                    out_logprobs=self.out_logprobs_npu[:_b],
                )

            for _ in range(2):
                _run(_tasks=None)
            torch.npu.synchronize()
            tasks_b: list[Any] | None = [] if ws_b is not None else None
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, pool=self.graph_pool):
                _run(_tasks=tasks_b)
            g.replay()
            if tasks_b and ws_b is not None:
                self._update_decode_fia_tasks(tasks_b, ws_b, [fia_cap_kv] * b)
            torch.npu.synchronize()
            self._pipeline_sync.mark_device_drained()
            self._fia_has_prev = False
            self.decode_graphs[b] = g
            if tasks_b:
                self.decode_fia_tasks[b] = tasks_b

        # Capture tiered long-context decode NPUGraphs (Block-4 sparse indexer + Gather + Cube FIA)
        lc_buckets = [
            b
            for b in (1, 2, 4, 8, 16, 32, 64, 128)
            if b <= self.max_seqs and b <= self.sparse_k_buf.shape[0]
        ]
        for b in lc_buckets:
            if self.use_fia_decode_graph and b not in self.longctx_decode_fia_ws:
                q_ws_lc = (
                    self.q_kv_sub_buf[0, :b] if self.q_kv_sub_buf is not None else self.q_buf[:b]
                )
                self.longctx_decode_fia_ws[b] = (
                    torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_lc.unsqueeze(1),
                        self.sparse_k_buf[:b],
                        self.sparse_v_buf[:b],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths_kv=[self.sparse_kv_stride] * b,
                    )
                )
        for tier in self.longctx_tiers:
            for b in lc_buckets:
                self.token_ids_npu[:b].zero_()
                self.positions_npu[:b].fill_(self.cfg.indexer_budget + 8)
                self.req_slots_npu[:b].fill_(self.dummy_slot)
                self.slot_mapping_npu[:b].fill_(-1)
                self.block_table_npu[:b].fill_(self.dummy_kv_page)
                ws_lc = self.longctx_decode_fia_ws.get(b)

                def _run_lc(
                    _b: int = b,
                    _tier: int = tier,
                    _ws: torch.Tensor | None = ws_lc,
                    _tasks: list[Any] | None = None,
                ) -> None:
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:_b],
                        positions_npu=self.positions_npu[:_b],
                        req_slots_npu=self.req_slots_npu[:_b],
                        slot_mapping_npu=self.slot_mapping_npu[:_b],
                        block_table_npu=self.block_table_npu[:_b],
                        qsl_npu=self.decode_qsl_npu[: _b + 1],
                        tok_to_seq_npu=self.decode_tok_to_seq_npu[:_b],
                        rows=_b,
                        num_seqs=_b,
                        is_decode=True,
                        is_verify=False,
                        is_longctx=True,
                        max_kv_len=_tier,
                        capture_multi_hidden=capture_mh,
                        fia_sparse_ws=_ws,
                        fia_sparse_tasks=_tasks,
                    )
                    dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_b])
                    self.comm.top2_argmax(
                        self.local_logits_buf[:_b],
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[:_b],
                        out_logprobs=self.out_logprobs_npu[:_b],
                    )

                for _ in range(2):
                    _run_lc(_tasks=None)
                torch.npu.synchronize()
                lc_tasks: list[Any] | None = [] if ws_lc is not None else None
                g_lc = torch.npu.NPUGraph()
                with torch.npu.graph(g_lc, pool=self.graph_pool):
                    _run_lc(_tasks=lc_tasks)
                g_lc.replay()
                if lc_tasks and ws_lc is not None:
                    self._update_sparse_fia_tasks(lc_tasks, ws_lc, [self.cfg.indexer_budget] * b)
                torch.npu.synchronize()
                self._pipeline_sync.mark_device_drained()
                self._fia_has_prev = False
                self.longctx_decode_graphs[(tier, b)] = g_lc
                if lc_tasks:
                    self.longctx_decode_fia_tasks[(tier, b)] = lc_tasks
        self._zero_dummy_states()

    def _capture_verify_graphs(self) -> None:
        import torch_npu

        width_lo = self.num_spec_tokens + 1
        width_hi = self.high_batch_spec_tokens + 1 if self.high_batch_spec_tokens > 0 else 0
        max_b = min(self.max_seqs, self.mtp_max_batch_size)
        if width_hi > 0:
            buckets_lo = [
                b
                for b in QWEN4_VERIFY_GRAPH_BUCKETS
                if b < self.spec_high_batch_threshold
                and b <= max_b
                and b * width_lo <= self.sample_capacity
            ]
            buckets_hi = [
                b
                for b in QWEN4_VERIFY_GRAPH_BUCKETS
                if b <= max_b and b * width_hi <= self.sample_capacity
            ]
            capture_specs: list[
                tuple[
                    int,
                    list[int],
                    dict[int, torch.npu.NPUGraph],
                    dict[int, list[Any]],
                    dict[tuple[int, int], torch.npu.NPUGraph],
                    dict[tuple[int, int], list[Any]],
                ]
            ] = [
                (
                    width_lo,
                    buckets_lo,
                    self.verify_graphs,
                    self.verify_fia_tasks,
                    self.longctx_verify_graphs,
                    self.longctx_verify_fia_tasks,
                ),
                (
                    width_hi,
                    buckets_hi,
                    self.verify_graphs_high_batch,
                    self.verify_fia_tasks_high_batch,
                    self.longctx_verify_graphs_high_batch,
                    self.longctx_verify_fia_tasks_high_batch,
                ),
            ]
        else:
            buckets_lo = [
                b
                for b in QWEN4_VERIFY_GRAPH_BUCKETS
                if b <= max_b and b * width_lo <= self.sample_capacity
            ]
            capture_specs = [
                (
                    width_lo,
                    buckets_lo,
                    self.verify_graphs,
                    self.verify_fia_tasks,
                    self.longctx_verify_graphs,
                    self.longctx_verify_fia_tasks,
                )
            ]

        fia_cap_kv = min(16, self._fia_decode_max_kv)
        ws_v: torch.Tensor | None = None
        if self.use_fia_decode_graph:
            if self.use_fia_contig_kv:
                assert (
                    self._fia_contig_k_buf is not None
                    and self._fia_contig_v_buf is not None
                )
                for width_c, buckets_c, *_ in capture_specs:
                    if not buckets_c:
                        continue
                    b_hi = max(buckets_c)
                    r_hi = b_hi * width_c
                    q_ws_v = (
                        self.q_kv_sub_buf[0, :r_hi]
                        if self.q_kv_sub_buf is not None
                        else self.q_buf[:r_hi]
                    )
                    ws_cand = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_v.view(b_hi, width_c, self.n_q_per_kv, self.cfg.head_dim),
                        self._fia_contig_k_buf[:b_hi],
                        self._fia_contig_v_buf[:b_hi],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths=[width_c] * b_hi,
                        actual_seq_lengths_kv=[self._fia_contig_kv_cap] * b_hi,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                    )
                    if ws_v is None or ws_cand.numel() > ws_v.numel():
                        ws_v = ws_cand
            else:
                k0_3d = (
                    self.k_caches[0, 0]
                    if self.n_kv_local > 1
                    else self.k_caches[0].view(
                        self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                )
                v0_3d = (
                    self.v_caches[0, 0]
                    if self.n_kv_local > 1
                    else self.v_caches[0].view(
                        self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                )
                for width_c, buckets_c, *_ in capture_specs:
                    if not buckets_c:
                        continue
                    b_hi = max(buckets_c)
                    r_hi = b_hi * width_c
                    q_ws_v = (
                        self.q_kv_sub_buf[0, :r_hi]
                        if self.q_kv_sub_buf is not None
                        else self.q_buf[:r_hi]
                    )
                    ws_cand = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_v,
                        k0_3d,
                        v0_3d,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="TND",
                        scale=self.sm_scale,
                        block_table=self.block_table_npu[:b_hi],
                        block_size=self.page_block_tokens,
                        actual_seq_lengths=[width_c * (j + 1) for j in range(b_hi)],
                        actual_seq_lengths_kv=[self._fia_decode_max_kv] * b_hi,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                    )
                    if ws_v is None or ws_cand.numel() > ws_v.numel():
                        ws_v = ws_cand
            self.verify_fia_ws = ws_v

        for width_c, buckets_c, graphs_out, tasks_out, lc_graphs_out, lc_tasks_out in capture_specs:
            for b in buckets_c:
                rows = b * width_c
                self.token_ids_npu[:rows].zero_()
                self.positions_npu[:rows].fill_(1)
                self.req_slots_npu[:b].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows].fill_(-1)
                self.block_table_npu[:b].fill_(self.dummy_kv_page)
                self.qsl_npu[: b + 1].copy_(
                    torch.arange(0, rows + 1, width_c, dtype=torch.int32, device=self.device)
                )
                self.tok_to_seq_npu[:rows].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(
                        width_c
                    )
                )
                cu_cap_b = [width_c * (j + 1) for j in range(b)]

                def _run(
                    _b: int = b,
                    _rows: int = rows,
                    _cu: list[int] = cu_cap_b,
                    _tasks: list[Any] | None = None,
                ) -> None:
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:_b],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:_b],
                        qsl_npu=self.qsl_npu[: _b + 1],
                        tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                        rows=_rows,
                        num_seqs=_b,
                        is_decode=False,
                        is_verify=True,
                        is_longctx=False,
                        max_kv_len=2048,
                        capture_multi_hidden=True,
                        fia_verify_ws=ws_v,
                        fia_verify_tasks=_tasks,
                        fia_verify_cu_q=_cu,
                        fia_verify_kv_len=fia_cap_kv,
                    )
                    dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_rows])
                    self.comm.top2_argmax(
                        self.local_logits_buf[:_rows],
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[:_rows],
                        out_logprobs=self.out_logprobs_npu[:_rows],
                    )

                for _ in range(2):
                    _run(_tasks=None)
                torch.npu.synchronize()
                tasks_b: list[Any] | None = [] if ws_v is not None else None
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, pool=self.graph_pool):
                    _run(_tasks=tasks_b)
                g.replay()
                if tasks_b and ws_v is not None:
                    if self.use_fia_contig_kv:
                        self._update_bsnd_verify_fia_tasks(
                            tasks_b, ws_v, [width_c] * b, [fia_cap_kv] * b
                        )
                    else:
                        self._update_tnd_fia_tasks(tasks_b, ws_v, cu_cap_b, [fia_cap_kv] * b)
                torch.npu.synchronize()
                self._pipeline_sync.mark_device_drained()
                self._fia_has_prev = False
                graphs_out[b] = g
                if tasks_b:
                    tasks_out[b] = tasks_b

                short_kv_splits = select_qwen4_verify_short_kv_gqa_splits(
                    rows, QWEN4_SHORT_KV_GQA_MAX_LEN, self.ops._aiv_cores
                )
                if b == 1 and short_kv_splits > 0 and ws_v is not None and self._qsa_splitk_allowed:
                    short_kv_out = (
                        self.verify_graphs_short_kv_high_batch
                        if graphs_out is self.verify_graphs_high_batch
                        else self.verify_graphs_short_kv
                    )

                    def _run_short_kv(
                        _b: int = b,
                        _rows: int = rows,
                        _splits: int = short_kv_splits,
                    ) -> None:
                        h_out = self._forward_backbone(
                            tokens_npu=self.token_ids_npu[:_rows],
                            positions_npu=self.positions_npu[:_rows],
                            req_slots_npu=self.req_slots_npu[:_b],
                            slot_mapping_npu=self.slot_mapping_npu[:_rows],
                            block_table_npu=self.block_table_npu[:_b],
                            qsl_npu=self.qsl_npu[: _b + 1],
                            tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                            rows=_rows,
                            num_seqs=_b,
                            is_decode=False,
                            is_verify=True,
                            is_longctx=False,
                            max_kv_len=QWEN4_SHORT_KV_GQA_MAX_LEN,
                            capture_multi_hidden=True,
                            qsa_num_splits_override=_splits,
                        )
                        dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_rows])
                        self.comm.top2_argmax(
                            self.local_logits_buf[:_rows],
                            vocab_per_rank=self.vocab_per_rank,
                            out_tokens=self.out_tokens_npu[:_rows],
                            out_logprobs=self.out_logprobs_npu[:_rows],
                        )

                    for _ in range(2):
                        _run_short_kv()
                    torch.npu.synchronize()
                    g_skv = torch.npu.NPUGraph()
                    with torch.npu.graph(g_skv, pool=self.graph_pool):
                        _run_short_kv()
                    g_skv.replay()
                    torch.npu.synchronize()
                    short_kv_out[b] = g_skv

            # Capture tiered long-context verify NPUGraphs (Block-4 sparse indexer + Gather + Cube FIA)
            lc_vbuckets = [
                b
                for b in buckets_c
                if b in (1, 2, 3, 4, 6, 8, 16, 32)
                and b * width_c <= self.sparse_k_buf.shape[0]
            ]
            for b in lc_vbuckets:
                rows = b * width_c
                if self.use_fia_decode_graph and rows not in self.longctx_decode_fia_ws:
                    q_ws_r = (
                        self.q_kv_sub_buf[0, :rows]
                        if self.q_kv_sub_buf is not None
                        else self.q_buf[:rows]
                    )
                    self.longctx_decode_fia_ws[rows] = (
                        torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                            q_ws_r.unsqueeze(1),
                            self.sparse_k_buf[:rows],
                            self.sparse_v_buf[:rows],
                            num_heads=self.n_q_per_kv,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=[self.sparse_kv_stride] * rows,
                        )
                    )
            for tier in self.longctx_tiers:
                for b in lc_vbuckets:
                    rows = b * width_c
                    self.token_ids_npu[:rows].zero_()
                    self.positions_npu[:rows].fill_(self.cfg.indexer_budget + 8)
                    self.req_slots_npu[:b].fill_(self.dummy_slot)
                    self.slot_mapping_npu[:rows].fill_(-1)
                    self.block_table_npu[:b].fill_(self.dummy_kv_page)
                    self.qsl_npu[: b + 1].copy_(
                        torch.arange(0, rows + 1, width_c, dtype=torch.int32, device=self.device)
                    )
                    self.tok_to_seq_npu[:rows].copy_(
                        torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(
                            width_c
                        )
                    )
                    ws_vlc = self.longctx_decode_fia_ws.get(rows)

                    def _run_vlc(
                        _b: int = b,
                        _rows: int = rows,
                        _tier: int = tier,
                        _ws: torch.Tensor | None = ws_vlc,
                        _tasks: list[Any] | None = None,
                    ) -> None:
                        h_out = self._forward_backbone(
                            tokens_npu=self.token_ids_npu[:_rows],
                            positions_npu=self.positions_npu[:_rows],
                            req_slots_npu=self.req_slots_npu[:_b],
                            slot_mapping_npu=self.slot_mapping_npu[:_rows],
                            block_table_npu=self.block_table_npu[:_b],
                            qsl_npu=self.qsl_npu[: _b + 1],
                            tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                            rows=_rows,
                            num_seqs=_b,
                            is_decode=False,
                            is_verify=True,
                            is_longctx=True,
                            max_kv_len=_tier,
                            capture_multi_hidden=True,
                            fia_sparse_ws=_ws,
                            fia_sparse_tasks=_tasks,
                        )
                        dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_rows])
                        self.comm.top2_argmax(
                            self.local_logits_buf[:_rows],
                            vocab_per_rank=self.vocab_per_rank,
                            out_tokens=self.out_tokens_npu[:_rows],
                            out_logprobs=self.out_logprobs_npu[:_rows],
                        )

                    for _ in range(2):
                        _run_vlc(_tasks=None)
                    torch.npu.synchronize()
                    vlc_tasks: list[Any] | None = [] if ws_vlc is not None else None
                    g_vlc = torch.npu.NPUGraph()
                    with torch.npu.graph(g_vlc, pool=self.graph_pool):
                        _run_vlc(_tasks=vlc_tasks)
                    g_vlc.replay()
                    if vlc_tasks and ws_vlc is not None:
                        self._update_sparse_fia_tasks(
                            vlc_tasks, ws_vlc, [self.cfg.indexer_budget] * rows
                        )
                    torch.npu.synchronize()
                    self._pipeline_sync.mark_device_drained()
                    self._fia_has_prev = False
                    lc_graphs_out[(tier, b)] = g_vlc
                    if vlc_tasks:
                        lc_tasks_out[(tier, b)] = vlc_tasks
        self._zero_dummy_states()

    def _capture_prefill_graphs(self) -> None:
        import torch_npu

        if not self.use_fia_decode_graph:
            return
        max_mix_rows = self.mix_moe_ws.max_tokens if self.mix_moe_ws is not None else 0
        max_cap_rows = min(
            self.max_step_tokens,
            max_mix_rows if max_mix_rows > 0 else self.max_step_tokens,
        )
        capture_mh = self.mtp_drafter is not None
        k0_3d = (
            self.k_caches[0, 0]
            if self.n_kv_local > 1
            else self.k_caches[0].view(
                self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
            )
        )
        v0_3d = (
            self.v_caches[0, 0]
            if self.n_kv_local > 1
            else self.v_caches[0].view(
                self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
            )
        )

        # Short-context prefill NPUGraphs (FIA TND + dynamic cu_q/kv update via fia_update_stream)
        for rows_b, seq_b in (QWEN4_PREFILL_GRAPH_BUCKETS if self.has_fia_paged_op else ()):
            if (
                rows_b > max_cap_rows
                or seq_b > self.max_seqs
                or seq_b > self.sample_capacity
                or rows_b % seq_b != 0
            ):
                continue
            per_seq = rows_b // seq_b
            q_ws_p = (
                self.q_kv_sub_buf[0, :rows_b]
                if self.q_kv_sub_buf is not None
                else self.q_buf[:rows_b]
            )
            cu_unif = [per_seq * (j + 1) for j in range(seq_b)]
            skew_first = rows_b - (seq_b - 1)
            cu_skew = [skew_first] + [skew_first + j + 1 for j in range(seq_b - 1)]
            ws_unif = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                q_ws_p,
                k0_3d,
                v0_3d,
                num_heads=self.n_q_per_kv,
                num_key_value_heads=1,
                input_layout="TND",
                scale=self.sm_scale,
                block_table=self.block_table_npu[:seq_b],
                block_size=self.page_block_tokens,
                actual_seq_lengths=cu_unif,
                actual_seq_lengths_kv=[self._fia_decode_max_kv] * seq_b,
                atten_mask=self.fia_causal_mask,
                sparse_mode=3,
            )
            ws_skew = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                q_ws_p,
                k0_3d,
                v0_3d,
                num_heads=self.n_q_per_kv,
                num_key_value_heads=1,
                input_layout="TND",
                scale=self.sm_scale,
                block_table=self.block_table_npu[:seq_b],
                block_size=self.page_block_tokens,
                actual_seq_lengths=cu_skew,
                actual_seq_lengths_kv=[self._fia_decode_max_kv] * seq_b,
                atten_mask=self.fia_causal_mask,
                sparse_mode=3,
            )
            ws_p = ws_skew if ws_skew.numel() >= ws_unif.numel() else ws_unif
            self.prefill_fia_ws[(rows_b, seq_b)] = ws_p

            self.token_ids_npu[:rows_b].zero_()
            self.positions_npu[:rows_b].copy_(
                torch.arange(per_seq, dtype=torch.int32, device=self.device).repeat(seq_b)
            )
            self.req_slots_npu[:seq_b].fill_(self.dummy_slot)
            self.slot_mapping_npu[:rows_b].fill_(-1)
            self.block_table_npu[:seq_b].fill_(self.dummy_kv_page)
            self.qsl_npu[: seq_b + 1].copy_(
                torch.arange(0, rows_b + 1, per_seq, dtype=torch.int32, device=self.device)
            )
            self.tok_to_seq_npu[:rows_b].copy_(
                torch.arange(seq_b, dtype=torch.int32, device=self.device).repeat_interleave(
                    per_seq
                )
            )
            self.sample_rows_npu[:seq_b].copy_(
                torch.arange(per_seq - 1, rows_b, per_seq, dtype=torch.int64, device=self.device)
            )
            fia_cap_kv = min(per_seq, self._fia_decode_max_kv)

            def _run_pf(
                _rows: int = rows_b,
                _seqs: int = seq_b,
                _ws: torch.Tensor = ws_p,
                _cu: list[int] = cu_unif,
                _kv_cap: int = fia_cap_kv,
                _tasks: list[Any] | None = None,
            ) -> None:
                h_out = self._forward_backbone(
                    tokens_npu=self.token_ids_npu[:_rows],
                    positions_npu=self.positions_npu[:_rows],
                    req_slots_npu=self.req_slots_npu[:_seqs],
                    slot_mapping_npu=self.slot_mapping_npu[:_rows],
                    block_table_npu=self.block_table_npu[:_seqs],
                    qsl_npu=self.qsl_npu[: _seqs + 1],
                    tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                    rows=_rows,
                    num_seqs=_seqs,
                    is_decode=False,
                    is_verify=False,
                    is_longctx=False,
                    max_kv_len=self._fia_decode_max_kv,
                    capture_multi_hidden=capture_mh,
                    fia_verify_ws=_ws,
                    fia_verify_tasks=_tasks,
                    fia_verify_cu_q=_cu,
                    fia_verify_kv_len=_kv_cap,
                )
                h_sample = torch.index_select(h_out, 0, self.sample_rows_npu[:_seqs])
                dense_bf16_gemm(h_sample, self.lm_head_w_t, out=self.local_logits_buf[:_seqs])
                self.comm.top2_argmax(
                    self.local_logits_buf[:_seqs],
                    vocab_per_rank=self.vocab_per_rank,
                    out_tokens=self.out_tokens_npu[:_seqs],
                    out_logprobs=self.out_logprobs_npu[:_seqs],
                )

            for _ in range(2):
                _run_pf(_tasks=None)
            torch.npu.synchronize()
            pf_tasks: list[Any] = []
            g_pf = torch.npu.NPUGraph()
            with torch.npu.graph(g_pf, pool=self.graph_pool):
                _run_pf(_tasks=pf_tasks)
            g_pf.replay()
            if pf_tasks:
                self._update_tnd_fia_tasks(pf_tasks, ws_p, cu_unif, [fia_cap_kv] * seq_b)
            torch.npu.synchronize()
            self._pipeline_sync.mark_device_drained()
            self._fia_has_prev = False
            self.prefill_graphs[(rows_b, seq_b)] = g_pf
            if pf_tasks:
                self.prefill_fia_tasks[(rows_b, seq_b)] = pf_tasks

        # Long-context warm-suffix prefill NPUGraphs (Tiled-128 Cube sparse indexer + 1x Gather + BSND FIA)
        _tile_m = QWEN4_LONGCTX_PREFILL_TILE_M
        for rows_b, seq_b in QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS:
            if (
                rows_b > max_cap_rows
                or rows_b % _tile_m != 0
                or seq_b != 1
                or seq_b > self.max_seqs
                or seq_b > self.sample_capacity
            ):
                continue
            n_tiles = rows_b // _tile_m
            if n_tiles > self.sparse_k_buf.shape[0]:
                continue
            if n_tiles not in self.longctx_prefill_fia_ws:
                q_ws_r = (
                    self.q_kv_sub_buf[0, :rows_b]
                    if self.q_kv_sub_buf is not None
                    else self.q_buf[:rows_b]
                )
                q_ws_t = q_ws_r.view(n_tiles, _tile_m, self.n_q_per_kv, self.cfg.head_dim)
                self.longctx_prefill_fia_ws[n_tiles] = (
                    torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_t,
                        self.sparse_k_buf[:n_tiles],
                        self.sparse_v_buf[:n_tiles],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths=[_tile_m] * n_tiles,
                        actual_seq_lengths_kv=[self.sparse_kv_stride] * n_tiles,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                    )
                )
            ws_lcp = self.longctx_prefill_fia_ws[n_tiles]
            can_lcp_apc = (
                self._lcp_apc_meta_npu is not None
                and self._lcp_apc_row_npu is not None
                and self._lcp_apc_dst_npu is not None
                and self._apc_gdn_ssm_states is not None
                and self._apc_gdn_conv_states is not None
                and (
                    self.ple is None
                    or (
                        self._apc_ple_conv_state is not None
                        and self._apc_ple_tok_hist is not None
                    )
                )
                and self.ops.has_gdn_conv1d_prefill_apc
                and self.ops.has_gdn_delta_recurrence_splitv_apc
                and choose_qwen4_gdn_v_splits(
                    1, self.n_v_local, self.ops._aiv_cores, rows=rows_b
                )
                in (2, 4, 8)
                and self.n_v_local <= 32
            )
            if can_lcp_apc and self._lcp_apc_meta_npu is not None:
                self._lcp_apc_meta_npu.fill_(-1)
                self._lcp_apc_staged = (-1, -1)
            for tier in self.longctx_tiers:
                self.token_ids_npu[:rows_b].zero_()
                self.positions_npu[:rows_b].copy_(
                    torch.arange(
                        self.cfg.indexer_budget + 8,
                        self.cfg.indexer_budget + 8 + rows_b,
                        dtype=torch.int32,
                        device=self.device,
                    )
                )
                self.req_slots_npu[:1].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows_b].fill_(-1)
                self.block_table_npu[:1].fill_(self.dummy_kv_page)
                self.qsl_npu[:2].copy_(
                    torch.tensor([0, rows_b], dtype=torch.int32, device=self.device)
                )
                self.tok_to_seq_npu[:rows_b].zero_()
                self.sample_rows_npu[:1].fill_(rows_b - 1)

                def _run_lcp(
                    _rows: int = rows_b,
                    _tier: int = tier,
                    _ws: torch.Tensor = ws_lcp,
                    _tasks: list[Any] | None = None,
                    _apc_row: torch.Tensor | None = (
                        self._lcp_apc_row_npu if can_lcp_apc else None
                    ),
                    _apc_dst: torch.Tensor | None = (
                        self._lcp_apc_dst_npu if can_lcp_apc else None
                    ),
                ) -> None:
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:1],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:1],
                        qsl_npu=self.qsl_npu[:2],
                        tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                        rows=_rows,
                        num_seqs=1,
                        is_decode=False,
                        is_verify=False,
                        is_longctx=True,
                        max_kv_len=_tier,
                        capture_multi_hidden=capture_mh,
                        fia_sparse_tiled_ws=_ws,
                        fia_sparse_tiled_tasks=_tasks,
                        sample_last_row_npu=self.sample_rows_npu[:1],
                        lcp_apc_save_row_npu=_apc_row,
                        lcp_apc_save_dst_npu=_apc_dst,
                    )
                    h_sample = torch.index_select(h_out, 0, self.sample_rows_npu[:1])
                    dense_bf16_gemm(h_sample, self.lm_head_w_t, out=self.local_logits_buf[:1])
                    self.comm.top2_argmax(
                        self.local_logits_buf[:1],
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[:1],
                        out_logprobs=self.out_logprobs_npu[:1],
                    )

                for _ in range(2):
                    _run_lcp(_tasks=None)
                torch.npu.synchronize()
                lcp_tasks: list[Any] = []
                g_lcp = torch.npu.NPUGraph()
                with torch.npu.graph(g_lcp, pool=self.graph_pool):
                    _run_lcp(_tasks=lcp_tasks)
                g_lcp.replay()
                if lcp_tasks:
                    self._update_tiled_sparse_fia_tasks(
                        lcp_tasks,
                        ws_lcp,
                        [_tile_m] * n_tiles,
                        [self.cfg.indexer_budget] * n_tiles,
                    )
                torch.npu.synchronize()
                self._pipeline_sync.mark_device_drained()
                self._fia_has_prev = False
                self.longctx_prefill_graphs[(tier, rows_b, 1)] = g_lcp
                if can_lcp_apc:
                    self._lcp_apc_enabled_keys.add((tier, rows_b, 1))
                if lcp_tasks:
                    self.longctx_prefill_fia_tasks[(tier, rows_b, 1)] = lcp_tasks
        self._zero_dummy_states()

    def _wait_fia_prev_done(self, us: Any) -> None:
        self._pipeline_sync.wait_fia_prev_done(us)

    def _record_fia_prev_done(self) -> None:
        self._pipeline_sync.record_fia_prev_done()
        self._fia_has_prev = self._pipeline_sync.fia_has_prev

    def _update_decode_fia_tasks(
        self,
        tasks: list[
            tuple[
                Any,
                Any,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ],
        ws: torch.Tensor,
        kv_lens: list[int],
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_in, v_in, bt_view, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                if self.use_fia_contig_kv:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_in,
                        v_in,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths_kv=kv_lens,
                        workspace=ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                else:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_in,
                        v_in,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        block_table=bt_view,
                        block_size=self.page_block_tokens,
                        actual_seq_lengths_kv=kv_lens,
                        workspace=ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        self._record_fia_prev_done()

    def _update_bsnd_verify_fia_tasks(
        self,
        tasks: list[
            tuple[
                Any,
                Any,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ],
        ws: torch.Tensor,
        q_lens: list[int],
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_g, v_g, _bt_view, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_g,
                    v_g,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths=q_lens,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=self.fia_causal_mask,
                    sparse_mode=3,
                    workspace=ws,
                    out=[out_4d, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _update_tnd_fia_tasks(
        self,
        tasks: list[
            tuple[
                Any,
                Any,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ],
        ws: torch.Tensor,
        cu_q: list[int],
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_t, k_3d, v_3d, bt_view, out_t in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_t,
                    k_3d,
                    v_3d,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="TND",
                    scale=self.sm_scale,
                    block_table=bt_view,
                    block_size=self.page_block_tokens,
                    actual_seq_lengths=cu_q,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=self.fia_causal_mask,
                    sparse_mode=3,
                    workspace=ws,
                    out=[out_t, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _update_sparse_fia_tasks(
        self,
        tasks: list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ws: torch.Tensor,
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_sp, v_sp, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths_kv=kv_lens,
                    workspace=ws,
                    out=[out_4d, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _update_tiled_sparse_fia_tasks(
        self,
        tasks: list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ws: torch.Tensor,
        q_lens: list[int],
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_sp, v_sp, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths=q_lens,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=self.fia_causal_mask,
                    sparse_mode=3,
                    workspace=ws,
                    out=[out_4d, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _zero_dummy_states(self) -> None:
        self.gdn_ssm_states[:, self.dummy_slot].zero_()
        self.gdn_conv_states[:, self.dummy_slot].zero_()
        self.idx_k_tails[:, self.dummy_slot].zero_()
        self.ple_conv_state[self.dummy_slot].zero_()
        self.ple_tok_hist[self.dummy_slot].fill_(self.cfg.eos_token_id)
        self.k_caches[..., self.dummy_kv_page, :, :].zero_()
        self.v_caches[..., self.dummy_kv_page, :, :].zero_()
        self.idx_k_comp_caches[:, self.dummy_kv_page].zero_()
        torch.npu.synchronize()
        self._pipeline_sync.mark_device_drained()
        self._fia_has_prev = False

    def _apply_stochastic_sampling(
        self,
        plan: StepPlanView,
        logits: torch.Tensor,
        count: int,
        *,
        use_penalty: bool,
        use_logit_mask: bool,
        sample_slots_np: np.ndarray,
    ) -> None:
        if use_penalty and self._penalty_state is None:
            self._penalty_state = SlotPenaltyState(
                self.max_seqs, self.cfg.vocab_size, self.device
            )
        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=logits,
            count=count,
            vocab_size=self.cfg.vocab_size,
            world_size=self.world_size,
            tp_group=self.hccl_group,
            temp_np=self._samp_temp_np,
            top_p_np=self._samp_top_p_np,
            top_k_np=self._samp_top_k_np,
            seed_np=self._samp_seed_np,
            temp_cpu=self._samp_temp_cpu,
            top_p_cpu=self._samp_top_p_cpu,
            top_k_cpu=self._samp_top_k_cpu,
            seed_cpu=self._samp_seed_cpu,
            temp_gpu=self._samp_temp_npu,
            top_p_gpu=self._samp_top_p_npu,
            top_k_gpu=self._samp_top_k_npu,
            seed_gpu=self._samp_seed_npu,
            out_tokens_gpu=self.out_tokens_npu,
            out_logprobs_gpu=self.out_logprobs_npu,
            use_penalty=use_penalty,
            penalty_state=self._penalty_state,
            sample_slots_np=sample_slots_np,
            slots_stage_np=self._samp_slots_np,
            pres_stage_np=self._samp_pres_np,
            freq_stage_np=self._samp_freq_np,
            reset_stage_np=self._samp_reset_np,
            slots_cpu=self._samp_slots_cpu,
            pres_cpu=self._samp_pres_cpu,
            freq_cpu=self._samp_freq_cpu,
            reset_cpu=self._samp_reset_cpu,
            slots_gpu=self._samp_slots_npu,
            pres_gpu=self._samp_pres_npu,
            freq_gpu=self._samp_freq_npu,
            reset_gpu=self._samp_reset_npu,
            use_logit_mask=use_logit_mask,
        )

    @torch.inference_mode()
    def encode_multimodal(self, plan: StepPlanView, header: StepHeader) -> int:
        """Execute `StepOpcode::EncodeMultimodal`: run Qwen4 vision tower for one request slot."""
        req_slot = int(header.num_seqs)
        path_len = int(header.num_encoder_tokens)
        cached_prefix = int(header.num_decoder_rows)
        if path_len == 0:
            self._slot_mm_states.pop(req_slot, None)
            self._slot_mm_fresh.discard(req_slot)
            if 0 <= req_slot < len(self._slot_mrope_deltas_np):
                self._slot_mrope_deltas_np[req_slot] = 0
            return 1
        if self.vision_tower is None:
            raise RuntimeError(
                "received StepOpcode::EncodeMultimodal on a text-only Qwen4AscendStepRunner"
            )
        manifest_path = plan.mm_manifest_path(path_len)
        manifest = load_staged_manifest(manifest_path)
        self._mm_start_event.record()
        state = self.vision_tower.encode_manifest(
            manifest, cached_prefix_tokens=cached_prefix
        )
        self._mm_end_event.record()
        self._mm_end_event.synchronize()
        self._slot_mm_states[req_slot] = state
        self._slot_mm_fresh.add(req_slot)
        if 0 <= req_slot < len(self._slot_mrope_deltas_np):
            self._slot_mrope_deltas_np[req_slot] = int(state.mrope_position_delta)
        return max(1, int(self._mm_start_event.elapsed_time(self._mm_end_event) * 1000.0))

    @torch.inference_mode()
    def launch(
        self, plan: StepPlanView, header: StepHeader
    ) -> _Qwen4AscendLaunchedStep | None:
        total_tokens = int(header.num_encoder_tokens)
        num_seqs = int(header.num_seqs)
        num_sample = int(header.num_sample_rows)
        if total_tokens == 0 or num_seqs == 0:
            return None

        parity = int(header.step_id) & 1
        was_drained = self._pipeline_sync.begin_launch()
        launch_ns = time.perf_counter_ns()
        if self._use_event_timing:
            self.start_events[parity].record()

        flags = int(header.flags)
        is_decode = bool(flags & STEP_FLAG_DECODE_ONLY) and total_tokens == num_seqs
        use_dev_tok = bool(flags & STEP_FLAG_DEVICE_TOKENS) and is_decode
        is_sampling = bool(flags & STEP_FLAG_SAMPLING)
        is_penalty = bool(flags & STEP_FLAG_PENALTY)
        is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
        is_multimodal = bool(flags & STEP_FLAG_MULTIMODAL)
        need_stochastic_path = is_sampling or is_penalty or is_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        seq_lens_np = plan.seq_lens(num_seqs)
        sample_rows_np = plan.sample_row_indices(num_sample)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.max_pages_per_seq]

        is_speculative = (
            int(getattr(header, "is_dspark_verify", 0)) != 0
            or (self.mtp_drafter is not None and num_sample == 0)
        )
        restored_seq_indices: frozenset[int] = frozenset()
        apc_save_ids_np: np.ndarray | None = None
        if self.num_recurrent_checkpoints > 0 and not bool(flags & STEP_FLAG_DECODE_ONLY):
            restore_np = plan.compressor_slot_ids(num_seqs)
            restored_indices = np.flatnonzero(restore_np >= 0)
            if len(restored_indices) > 0:
                restored_seq_indices = frozenset(int(i) for i in restored_indices)
                assert (
                    self._apc_gdn_ssm_states is not None
                    and self._apc_gdn_conv_states is not None
                    and self._apc_idx_k_tails is not None
                    and self._apc_ple_conv_state is not None
                    and self._apc_ple_tok_hist is not None
                    and self._apc_restore_src_cpu is not None
                    and self._apc_restore_src_npu is not None
                    and self._apc_restore_dst_cpu is not None
                    and self._apc_restore_dst_npu is not None
                )
                n_rest = len(restored_indices)
                src_slots_np = restore_np[restored_indices].astype(np.int32, copy=False)
                dst_slots_np = slot_np[q_start_np[restored_indices]].astype(np.int32, copy=False)
                self._apc_restore_src_cpu[:n_rest].numpy()[:] = src_slots_np
                self._apc_restore_dst_cpu[:n_rest].numpy()[:] = dst_slots_np
                self._apc_restore_src_npu[:n_rest].copy_(
                    self._apc_restore_src_cpu[:n_rest], non_blocking=True
                )
                self._apc_restore_dst_npu[:n_rest].copy_(
                    self._apc_restore_dst_cpu[:n_rest], non_blocking=True
                )
                self.ops.batch_rollback_states(
                    self.gdn_ssm_states,
                    self._apc_gdn_ssm_states,
                    self.gdn_conv_states,
                    self._apc_gdn_conv_states,
                    self.idx_k_tails,
                    self._apc_idx_k_tails,
                    self.ple_conv_state,
                    self._apc_ple_conv_state,
                    self.ple_tok_hist,
                    self._apc_ple_tok_hist,
                    self._apc_restore_dst_npu,
                    self._apc_restore_src_npu,
                    num_rb=n_rest,
                )
            raw_save = plan.replay_mask(total_tokens)
            if bool(np.any(raw_save != 0xFF)):
                apc_save_ids_np = np.where(raw_save == 0xFF, -1, raw_save.astype(np.int32))
        max_kv_len = int(seq_lens_np.max()) if num_seqs > 0 else 1
        is_longctx = (not self.disable_sparse_indexer) and (
            max_kv_len > self.cfg.indexer_budget + 3
        )
        lc_tier = (
            next((t for t in self.longctx_tiers if max_kv_len <= t), 0) if is_longctx else 0
        )
        if not is_decode:
            for s_i in range(num_seqs):
                beg = int(q_start_np[s_i])
                if int(pos_np[beg]) == 0:
                    s_slot = int(slot_np[beg])
                    if s_slot in self._slot_mm_fresh:
                        self._slot_mm_fresh.discard(s_slot)
                    elif not is_multimodal:
                        self._slot_mm_states.pop(s_slot, None)
                        self._slot_mrope_deltas_np[s_slot] = 0
        has_mrope_delta = bool(np.any(self._slot_mrope_deltas_np[slot_np] != 0))
        bucket = select_qwen4_decode_bucket(num_seqs, self.max_seqs) if is_decode else 0
        decode_graph: torch.npu.NPUGraph | None = None
        if (
            is_decode
            and not has_mrope_delta
            and self.enable_npugraph
            and num_sample == num_seqs
            and apc_save_ids_np is None
        ):
            if not is_longctx:
                if (not self.use_fia_decode_graph) or (max_kv_len <= self._fia_decode_max_kv):
                    decode_graph = self.decode_graphs.get(bucket)
            elif lc_tier > 0:
                lc_b = next(
                    (
                        b
                        for b in (1, 2, 4, 8, 16, 32, 64, 128)
                        if b >= num_seqs and (lc_tier, b) in self.longctx_decode_graphs
                    ),
                    0,
                )
                if lc_b > 0:
                    bucket = lc_b
                    decode_graph = self.longctx_decode_graphs[(lc_tier, lc_b)]
        use_decode_graph = decode_graph is not None
        fused_verify_mtp_num_seqs = 0
        fused_verify_mtp_k = 0
        fused_verify_is_prefill = False
        fused_seq_slots_np: np.ndarray | None = None
        packed_d2h_len = 0

        if use_decode_graph:
            active_pages = compute_qwen4_active_pages(
                max_kv_len, 0, self.max_pages_per_seq, page_block_tokens=self.page_block_tokens
            )
            max_pos_dec = int(pos_np.max()) if num_seqs > 0 else 0
            active_pages = max(
                active_pages,
                min(self.max_pages_per_seq, max_pos_dec // self.page_block_tokens + 1),
            )
            dec_h2d_layout = (
                compute_qwen4_h2d_pack_layout(
                    total_tokens=num_seqs,
                    copy_rows=bucket,
                    num_seqs=num_seqs,
                    copy_seqs=bucket,
                    active_pages=active_pages,
                    num_sample_pack=0,
                    use_dev_tok=use_dev_tok,
                    has_qsl=False,
                )
                if self.ops.has_packed_step_io
                else None
            )
            if dec_h2d_layout is not None and dec_h2d_layout[7] <= self._h2d_pack_npu.shape[0]:
                (
                    _off_tok,
                    off_pos,
                    off_rs,
                    off_qsl,
                    off_sr,
                    off_bt,
                    bt_pack_stride,
                    total_pack_i32,
                ) = dec_h2d_layout
                pack_np = self._h2d_pack_np[parity]
                if not use_dev_tok:
                    pack_np[:num_seqs] = tok_np
                pack_np[off_pos : off_pos + num_seqs] = pos_np
                pack_np[off_rs : off_rs + num_seqs] = slot_np
                bt_view = pack_np[off_bt : off_bt + num_seqs * bt_pack_stride].reshape(
                    num_seqs, bt_pack_stride
                )
                bt_view[:, :active_pages] = pt_np[slot_np, :active_pages]
                # Entry to launch() has an empty torch_npu TaskQueue whenever no timing
                # event or APC restore ran, so pass cached default_stream_ptr directly.
                entry_s_ptr = (
                    self._default_stream_ptr
                    if (was_drained and not self._use_event_timing and not restored_seq_indices)
                    else 0
                )
                self.ops.unpack_step_inputs(
                    packed_i32=self._h2d_pack_npu,
                    token_ids=self.token_ids_npu,
                    positions=self.positions_npu,
                    req_slots=self.req_slots_npu,
                    slots_i64=self.slots_i64_npu,
                    qsl=self.qsl_npu,
                    tok_to_seq=self.tok_to_seq_npu,
                    block_table=self.block_table_npu,
                    slot_mapping=self.slot_mapping_npu,
                    sample_rows=self.sample_rows_npu,
                    total_tokens=num_seqs,
                    copy_rows=bucket,
                    num_seqs=num_seqs,
                    copy_seqs=bucket,
                    active_pages=active_pages,
                    bt_pack_stride=bt_pack_stride,
                    page_block_tokens=self.page_block_tokens,
                    dummy_slot=self.dummy_slot,
                    dummy_kv_page=self.dummy_kv_page,
                    off_pos=off_pos,
                    off_rs=off_rs,
                    off_qsl=off_qsl,
                    off_sr=off_sr,
                    off_bt=off_bt,
                    num_sample_pack=0,
                    sample_pad_len=0,
                    use_dev_tok=use_dev_tok,
                    write_qsl_tts=False,
                    write_slots_i64=True,
                    host_packed_i32=self._h2d_pack_cpu[parity],
                    host_pack_bytes=total_pack_i32 * 4,
                    stream_ptr=entry_s_ptr,
                )
                if use_dev_tok:
                    torch.index_select(
                        self.slot_last_tok_npu,
                        0,
                        self.slots_i64_npu[:num_seqs],
                        out=self.token_ids_npu[:num_seqs],
                    )
                    if bucket > num_seqs:
                        self.token_ids_npu[num_seqs:bucket].zero_()
            else:
                self.slots_i64_cpu[:num_seqs].numpy()[:] = slot_np.astype(np.int64)
                self.slots_i64_npu[:num_seqs].copy_(
                    self.slots_i64_cpu[:num_seqs], non_blocking=True
                )

                if not use_dev_tok:
                    t_c = self.token_ids_cpu[:bucket].numpy()
                    t_c[:num_seqs] = tok_np
                    if bucket > num_seqs:
                        t_c[num_seqs:bucket] = 0
                    self.token_ids_npu[:bucket].copy_(
                        self.token_ids_cpu[:bucket], non_blocking=True
                    )
                else:
                    torch.index_select(
                        self.slot_last_tok_npu,
                        0,
                        self.slots_i64_npu[:num_seqs],
                        out=self.token_ids_npu[:num_seqs],
                    )
                    if bucket > num_seqs:
                        self.token_ids_npu[num_seqs:bucket].zero_()

                p_c = self.positions_cpu[:bucket].numpy()
                p_c[:num_seqs] = pos_np
                if bucket > num_seqs:
                    p_c[num_seqs:bucket] = 1
                self.positions_npu[:bucket].copy_(self.positions_cpu[:bucket], non_blocking=True)

                rs_c = self.req_slots_cpu[:bucket].numpy()
                rs_c[:num_seqs] = slot_np
                if bucket > num_seqs:
                    rs_c[num_seqs:bucket] = self.dummy_slot
                self.req_slots_npu[:bucket].copy_(self.req_slots_cpu[:bucket], non_blocking=True)

                bt_c = self.block_table_cpu[:bucket, :active_pages].numpy()
                bt_c[:num_seqs] = pt_np[slot_np, :active_pages]
                if bucket > num_seqs:
                    bt_c[num_seqs:bucket] = self.dummy_kv_page
                self.block_table_npu[:bucket, :active_pages].copy_(
                    self.block_table_cpu[:bucket, :active_pages], non_blocking=True
                )

                pos_i64 = pos_np.astype(np.int64)
                p_col = np.clip(pos_i64 // self.page_block_tokens, 0, self.max_pages_per_seq - 1)
                phys_p = pt_np[slot_np, p_col].astype(np.int64)
                sm_c = self.slot_mapping_cpu[:bucket].numpy()
                sm_c[:num_seqs] = phys_p * self.page_block_tokens + (
                    pos_i64 % self.page_block_tokens
                )
                if bucket > num_seqs:
                    sm_c[num_seqs:bucket] = -1
                self.slot_mapping_npu[:bucket].copy_(
                    self.slot_mapping_cpu[:bucket], non_blocking=True
                )

            assert decode_graph is not None
            fia_tasks = None if is_longctx else self.decode_fia_tasks.get(bucket)
            lc_fia_tasks = (
                self.longctx_decode_fia_tasks.get((lc_tier, bucket)) if is_longctx else None
            )
            decode_graph.replay()
            if fia_tasks:
                kv_lens_b = [max(1, int(pos_np[i]) + 1) for i in range(num_seqs)] + [1] * (
                    bucket - num_seqs
                )
                self._update_decode_fia_tasks(fia_tasks, self.decode_fia_ws[bucket], kv_lens_b)
            elif lc_fia_tasks:
                budget_toks = self.topk_blocks * self.cfg.indexer_compress_ratio
                kv_lens_b = [
                    (
                        budget_toks + ((int(pos_np[i]) + 1) & 3)
                        if (int(pos_np[i]) + 1) >= budget_toks + 4
                        else max(1, int(pos_np[i]) + 1)
                    )
                    for i in range(num_seqs)
                ] + [1] * (bucket - num_seqs)
                self._update_sparse_fia_tasks(
                    lc_fia_tasks, self.longctx_decode_fia_ws[bucket], kv_lens_b
                )
            if need_stochastic_path:
                self._apply_stochastic_sampling(
                    plan,
                    self.local_logits_buf[:num_seqs],
                    num_seqs,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=slot_np,
                )
            if self.exec_auditor.enabled:
                self.exec_auditor.record_graph_step(
                    phase="decode", num_tokens=num_seqs, bucket=bucket, used_graph=True
                )

            self.slot_last_tok_npu.index_copy_(
                0,
                self.slots_i64_npu[:num_seqs],
                self.out_tokens_npu[:num_seqs, 0].to(torch.int64),
            )
            if self.is_result_rank or is_speculative:
                self.out_tokens_cpu[parity, :num_seqs].copy_(
                    self.out_tokens_npu[:num_seqs], non_blocking=True
                )
                self.out_logprobs_cpu[parity, :num_seqs].copy_(
                    self.out_logprobs_npu[:num_seqs], non_blocking=True
                )
            sample_slots_out = [int(slot_np[i]) for i in range(num_seqs)]
            num_out = num_seqs
        else:
            seq_slots_np = slot_np[q_start_np[:num_seqs]]
            q_lens = np.diff(q_start_np)
            is_spec_verify = (
                is_speculative
                and not is_decode
                and num_sample == total_tokens
                and total_tokens > num_seqs
            )
            width = self.num_spec_tokens + 1
            width_hi = self.high_batch_spec_tokens + 1 if self.high_batch_spec_tokens > 0 else 0
            verify_graph: torch.npu.NPUGraph | None = None
            verify_width = width
            use_hb_verify = False
            v_bucket = 0
            if (
                is_spec_verify
                and not has_mrope_delta
                and not need_stochastic_path
                and apc_save_ids_np is None
                and is_qwen4_verify_graph_eligible(q_lens, width)
            ):
                if not is_longctx:
                    if (not self.use_fia_decode_graph) or (max_kv_len <= self._fia_decode_max_kv):
                        cand_w, cand_b = select_qwen4_verify_graph_plan(
                            q_lens,
                            num_seqs,
                            low_width=width,
                            low_graphs=self.verify_graphs,
                            high_width=width_hi,
                            high_graphs=self.verify_graphs_high_batch,
                        )
                        if cand_b > 0 and (
                            (not self.use_fia_contig_kv)
                            or all(int(q) == cand_w for q in q_lens[:-1])
                        ):
                            verify_width = cand_w
                            v_bucket = cand_b
                            use_hb_verify = width_hi > 0 and cand_w == width_hi
                            verify_graph = (
                                self.verify_graphs_high_batch[v_bucket]
                                if use_hb_verify
                                else self.verify_graphs[v_bucket]
                            )
                elif lc_tier > 0:
                    lc_low_map = {
                        b: g
                        for (t, b), g in self.longctx_verify_graphs.items()
                        if t == lc_tier
                    }
                    lc_hi_map = {
                        b: g
                        for (t, b), g in self.longctx_verify_graphs_high_batch.items()
                        if t == lc_tier
                    }
                    cand_w, cand_b = select_qwen4_verify_graph_plan(
                        q_lens,
                        num_seqs,
                        low_width=width,
                        low_graphs=lc_low_map,
                        high_width=width_hi,
                        high_graphs=lc_hi_map,
                    )
                    if cand_b > 0 and all(int(q) == cand_w for q in q_lens[:-1]):
                        verify_width = cand_w
                        v_bucket = cand_b
                        use_hb_verify = width_hi > 0 and cand_w == width_hi
                        verify_graph = (
                            lc_hi_map[v_bucket] if use_hb_verify else lc_low_map[v_bucket]
                        )
            use_verify_graph = verify_graph is not None
            prefill_graph: torch.npu.NPUGraph | None = None
            p_short_key: tuple[int, int] | None = None
            p_lc_key: tuple[int, int, int] | None = None
            p_rows_b = 0
            p_seq_b = 0
            lcp_apc_save: tuple[int, int] | None = None
            if (
                not use_verify_graph
                and not is_spec_verify
                and not is_decode
                and self.enable_npugraph
                and not has_mrope_delta
                and not is_multimodal
                and not need_stochastic_path
                and num_sample == num_seqs
                and num_sample > 0
            ):
                if not is_longctx:
                    if apc_save_ids_np is None and max_kv_len <= self._fia_decode_max_kv:
                        p_short_key = select_qwen4_prefill_bucket(
                            total_tokens, num_seqs, self.prefill_graphs
                        )
                        if p_short_key is not None:
                            p_rows_b, p_seq_b = p_short_key
                            prefill_graph = self.prefill_graphs[p_short_key]
                elif lc_tier > 0 and int(pos_np.min()) >= self.cfg.indexer_budget + 4:
                    cand_lc_key = select_qwen4_longctx_prefill_bucket(
                        total_tokens, num_seqs, lc_tier, self.longctx_prefill_graphs
                    )
                    if cand_lc_key is not None:
                        if apc_save_ids_np is None:
                            p_lc_key = cand_lc_key
                            _, p_rows_b, p_seq_b = p_lc_key
                            prefill_graph = self.longctx_prefill_graphs[p_lc_key]
                        elif cand_lc_key in self._lcp_apc_enabled_keys:
                            lcp_apc_save = select_qwen4_lcp_single_apc_save(
                                apc_save_ids_np,
                                num_seqs=num_seqs,
                                total_tokens=total_tokens,
                                num_recurrent_checkpoints=self.num_recurrent_checkpoints,
                                positions=pos_np,
                                compress_ratio=self.cfg.indexer_compress_ratio,
                            )
                            if lcp_apc_save is not None:
                                p_lc_key = cand_lc_key
                                _, p_rows_b, p_seq_b = p_lc_key
                                prefill_graph = self.longctx_prefill_graphs[p_lc_key]
            use_prefill_graph = prefill_graph is not None
            copy_seqs = v_bucket if use_verify_graph else (p_seq_b if use_prefill_graph else num_seqs)
            copy_rows = (
                v_bucket * verify_width
                if use_verify_graph
                else (p_rows_b if use_prefill_graph else total_tokens)
            )

            mtp_full_graph: torch.npu.NPUGraph | None = None
            mtp_full_fia_tasks: list[Any] | None = None
            mtp_full_bucket = 0
            mtp_k = 0
            fused_active_pages = 0
            if (
                use_verify_graph
                and not use_dev_tok
                and self.mtp_drafter is not None
                and self.mtp_drafter.num_draft_tokens > 0
                and self.ops.has_stage_verify_rollback_mtp
                and not restored_seq_indices
                and num_seqs <= self.mtp_drafter.max_batch_size
                and total_tokens <= 1024
                and num_sample == total_tokens
                and bool(
                    np.array_equal(
                        sample_rows_np, np.arange(total_tokens, dtype=sample_rows_np.dtype)
                    )
                )
                and all(
                    int(s) not in self.mtp_drafter._bypassed_slots
                    and int(s) not in self.mtp_drafter._pending_chunk_tail
                    for s in seq_slots_np
                )
            ):
                mtp = self.mtp_drafter
                mtp_k = resolve_qwen4_effective_mtp_k(
                    num_seqs,
                    mtp.num_draft_tokens,
                    self.spec_high_batch_threshold,
                    self.high_batch_spec_tokens,
                )
                use_hb_mtp = (
                    self.high_batch_spec_tokens > 0 and mtp_k == self.high_batch_spec_tokens
                )
                max_ctx = min(
                    int(self.max_model_len),
                    int(self.max_pages_per_seq * self.page_block_tokens),
                )
                min_pos = int(pos_np.min())
                min_last_pos = int(pos_np[q_start_np[:num_seqs]].max())
                max_last_pos_ub = int(pos_np[q_start_np[1:] - 1].max())
                regime = classify_qwen4_fused_verify_mtp_regime(
                    min_pos=min_pos,
                    min_last_pos=min_last_pos,
                    max_last_pos_ub=max_last_pos_ub,
                    num_draft_tokens=mtp_k,
                    max_ctx=max_ctx,
                    indexer_budget=self.cfg.indexer_budget,
                    disable_sparse_indexer=self.disable_sparse_indexer,
                    longctx_tiers=self.longctx_tiers,
                    short_kv_cap=self._fia_contig_kv_cap if self.use_fia_contig_kv else 0,
                )
                if regime is not None and mtp_k <= QWEN4_FUSED_VERIFY_MAX_MTP_K:
                    mtp_is_lc, mtp_lc_tier = regime
                    lc_src_graphs = (
                        mtp.longctx_mtp_full_graphs_high_batch
                        if use_hb_mtp
                        else mtp.longctx_mtp_full_graphs
                    )
                    short_src_graphs = (
                        mtp.mtp_full_graphs_high_batch if use_hb_mtp else mtp.mtp_full_graphs
                    )
                    active_full_graphs = (
                        {
                            b: g
                            for (t, b), g in lc_src_graphs.items()
                            if t == mtp_lc_tier
                        }
                        if mtp_is_lc
                        else short_src_graphs
                    )
                    cand_bucket = select_qwen4_mtp_full_bucket(
                        num_active=num_seqs,
                        max_m=int(q_lens.max()),
                        max_last_pos=max_last_pos_ub,
                        num_draft_tokens=mtp_k,
                        max_ctx=max_ctx,
                        captured_buckets=active_full_graphs,
                    )
                    cand_pages = compute_qwen4_active_pages(
                        max(max_kv_len, max_last_pos_ub),
                        mtp_k + 1,
                        self.max_pages_per_seq,
                        page_block_tokens=self.page_block_tokens,
                    )
                    if (
                        cand_bucket > 0
                        and cand_bucket <= 128
                        and cand_bucket * (mtp_k + 1) <= 1024
                        and cand_pages <= 2048
                    ):
                        mtp_full_bucket = cand_bucket
                        mtp_full_graph = active_full_graphs[cand_bucket]
                        if not mtp_is_lc:
                            mtp_fia_src = (
                                mtp.mtp_full_fia_tasks_high_batch
                                if use_hb_mtp
                                else mtp.mtp_full_fia_tasks
                            )
                            mtp_full_fia_tasks = mtp_fia_src.get(cand_bucket)
                        fused_active_pages = cand_pages
            use_fused_verify_mtp = mtp_full_graph is not None

            # Resolve fused post-prefill MTP before H2D staging so active_pages and
            # sample_rows pack into the single contiguous H2D transfer.
            mtp_pf_graph: torch.npu.NPUGraph | None = None
            mtp_pf_fia_tasks: list[Any] | None = None
            mtp_pf_lcp_fia_tasks: list[Any] | None = None
            mtp_pf_k = 0
            mtp_pf_active_pages = 0
            if (
                use_prefill_graph
                and is_speculative
                and not use_dev_tok
                and self.mtp_drafter is not None
                and self.mtp_drafter.num_draft_tokens > 0
                and num_seqs <= self.mtp_drafter.max_batch_size
                and p_rows_b <= int(self.mtp_drafter.tokens_cpu.shape[0])
                and bool(
                    np.array_equal(
                        sample_rows_np,
                        (q_start_np[1:] - 1).astype(sample_rows_np.dtype),
                    )
                )
            ):
                mtp = self.mtp_drafter
                for s_i in range(num_seqs):
                    if int(pos_np[int(q_start_np[s_i])]) == 0 or s_i in restored_seq_indices:
                        mtp._bypassed_slots.discard(int(seq_slots_np[s_i]))
                if all(
                    int(s) not in mtp._bypassed_slots and int(s) not in mtp._pending_chunk_tail
                    for s in seq_slots_np
                ):
                    cand_k = resolve_qwen4_effective_mtp_k(
                        num_seqs,
                        mtp.num_draft_tokens,
                        self.spec_high_batch_threshold,
                        self.high_batch_spec_tokens,
                    )
                    use_hb_pf_mtp = (
                        self.high_batch_spec_tokens > 0 and cand_k == self.high_batch_spec_tokens
                    )
                    max_ctx = min(
                        int(self.max_model_len),
                        int(self.max_pages_per_seq * self.page_block_tokens),
                    )
                    pf_regime = classify_qwen4_fused_prefill_mtp_regime(
                        min_pos=int(pos_np.min()),
                        max_last_pos=int(pos_np[q_start_np[1:] - 1].max()),
                        num_draft_tokens=cand_k,
                        max_ctx=max_ctx,
                        is_longctx=is_longctx,
                        lc_tier=lc_tier,
                        indexer_budget=self.cfg.indexer_budget,
                        disable_sparse_indexer=self.disable_sparse_indexer,
                        short_kv_cap=self._fia_contig_kv_cap if self.use_fia_contig_kv else 0,
                    )
                    if pf_regime is not None:
                        pf_is_lc, _ = pf_regime
                        if pf_is_lc and p_lc_key is not None:
                            g_map = (
                                mtp.longctx_mtp_prefill_full_graphs_high_batch
                                if use_hb_pf_mtp
                                else mtp.longctx_mtp_prefill_full_graphs
                            )
                            t_map = (
                                mtp.longctx_mtp_prefill_fia_tasks_high_batch
                                if use_hb_pf_mtp
                                else mtp.longctx_mtp_prefill_fia_tasks
                            )
                            cand_g = g_map.get(p_lc_key)
                            if cand_g is not None:
                                mtp_pf_graph = cand_g
                                mtp_pf_lcp_fia_tasks = t_map.get(p_lc_key)
                                mtp_pf_k = cand_k
                        elif not pf_is_lc and p_short_key is not None:
                            g_map = (
                                mtp.mtp_prefill_full_graphs_high_batch
                                if use_hb_pf_mtp
                                else mtp.mtp_prefill_full_graphs
                            )
                            t_map = (
                                mtp.mtp_prefill_fia_tasks_high_batch
                                if use_hb_pf_mtp
                                else mtp.mtp_prefill_fia_tasks
                            )
                            cand_g = g_map.get(p_short_key)
                            if cand_g is not None:
                                mtp_pf_graph = cand_g
                                mtp_pf_fia_tasks = t_map.get(p_short_key)
                                mtp_pf_k = cand_k
                        if mtp_pf_graph is not None:
                            mtp_pf_active_pages = compute_qwen4_active_pages(
                                int(pos_np[q_start_np[1:] - 1].max()),
                                mtp_pf_k + 1,
                                self.max_pages_per_seq,
                                page_block_tokens=self.page_block_tokens,
                            )
            use_fused_prefill_mtp = mtp_pf_graph is not None

            # Stage tokens, positions, req_slots, qsl, tok_to_seq, block_table, slot_mapping
            active_pages = (
                fused_active_pages
                if use_fused_verify_mtp
                else max(
                    compute_qwen4_active_pages(
                        max_kv_len,
                        0,
                        self.max_pages_per_seq,
                        page_block_tokens=self.page_block_tokens,
                    ),
                    mtp_pf_active_pages,
                )
            )
            max_pos_step = int(pos_np.max()) if total_tokens > 0 else 0
            active_pages = max(
                active_pages,
                min(self.max_pages_per_seq, max_pos_step // self.page_block_tokens + 1),
            )
            can_stage_pf_mtp_npu = (
                use_fused_prefill_mtp
                and self.ops.has_packed_step_io
                and p_rows_b <= QWEN4_PACKED_H2D_MAX_ROWS
                and p_seq_b <= QWEN4_PACKED_H2D_MAX_SEQS
                and mtp_pf_k <= QWEN4_PACKED_D2H_MAX_K
                and active_pages <= QWEN4_PACKED_H2D_MAX_PAGES
            )
            pack_sample_rows = use_prefill_graph
            h2d_layout = (
                compute_qwen4_h2d_pack_layout(
                    total_tokens=total_tokens,
                    copy_rows=copy_rows,
                    num_seqs=num_seqs,
                    copy_seqs=copy_seqs,
                    active_pages=active_pages,
                    num_sample_pack=num_sample if pack_sample_rows else 0,
                    use_dev_tok=use_dev_tok,
                    has_qsl=True,
                )
                if (
                    self.ops.has_packed_step_io
                    and not (use_fused_prefill_mtp and not can_stage_pf_mtp_npu)
                )
                else None
            )
            use_packed_h2d = (
                h2d_layout is not None and h2d_layout[7] <= self._h2d_pack_npu.shape[0]
            )
            rope_pos_arg: torch.Tensor | None = None
            if use_packed_h2d:
                assert h2d_layout is not None
                (
                    _off_tok,
                    off_pos,
                    off_rs,
                    off_qsl,
                    off_sr,
                    off_bt,
                    bt_pack_stride,
                    total_pack_i32,
                ) = h2d_layout
                pack_np = self._h2d_pack_np[parity]
                if not use_dev_tok:
                    pack_np[:total_tokens] = tok_np
                pack_np[off_pos : off_pos + total_tokens] = pos_np
                pack_np[off_rs : off_rs + num_seqs] = seq_slots_np
                pack_np[off_qsl : off_qsl + num_seqs + 1] = q_start_np
                if pack_sample_rows:
                    pack_np[off_sr : off_sr + num_sample] = sample_rows_np
                bt_view = pack_np[off_bt : off_bt + num_seqs * bt_pack_stride].reshape(
                    num_seqs, bt_pack_stride
                )
                bt_view[:, :active_pages] = pt_np[seq_slots_np, :active_pages]
                entry_s_ptr = (
                    self._default_stream_ptr
                    if (was_drained and not self._use_event_timing and not restored_seq_indices)
                    else 0
                )
                self.ops.unpack_step_inputs(
                    packed_i32=self._h2d_pack_npu,
                    token_ids=self.token_ids_npu,
                    positions=self.positions_npu,
                    req_slots=self.req_slots_npu,
                    slots_i64=self.slots_i64_npu,
                    qsl=self.qsl_npu,
                    tok_to_seq=self.tok_to_seq_npu,
                    block_table=self.block_table_npu,
                    slot_mapping=self.slot_mapping_npu,
                    sample_rows=self.sample_rows_npu,
                    total_tokens=total_tokens,
                    copy_rows=copy_rows,
                    num_seqs=num_seqs,
                    copy_seqs=copy_seqs,
                    active_pages=active_pages,
                    bt_pack_stride=bt_pack_stride,
                    page_block_tokens=self.page_block_tokens,
                    dummy_slot=self.dummy_slot,
                    dummy_kv_page=self.dummy_kv_page,
                    off_pos=off_pos,
                    off_rs=off_rs,
                    off_qsl=off_qsl,
                    off_sr=off_sr,
                    off_bt=off_bt,
                    num_sample_pack=num_sample if pack_sample_rows else 0,
                    sample_pad_len=p_seq_b if pack_sample_rows else 0,
                    use_dev_tok=use_dev_tok,
                    write_qsl_tts=True,
                    write_slots_i64=use_dev_tok,
                    host_packed_i32=self._h2d_pack_cpu[parity],
                    host_pack_bytes=total_pack_i32 * 4,
                    stream_ptr=entry_s_ptr,
                )
                if use_dev_tok:
                    torch.index_select(
                        self.slot_last_tok_npu,
                        0,
                        self.slots_i64_npu[:num_seqs],
                        out=self.token_ids_npu[:num_seqs],
                    )
                    if copy_rows > total_tokens:
                        self.token_ids_npu[total_tokens:copy_rows].zero_()
                if has_mrope_delta and not use_verify_graph:
                    rp_c = self.rope_positions_cpu[:total_tokens].numpy()
                    rp_c[:] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
                    self.rope_positions_npu[:total_tokens].copy_(
                        self.rope_positions_cpu[:total_tokens], non_blocking=True
                    )
                    rope_pos_arg = self.rope_positions_npu[:total_tokens]
            else:
                if use_dev_tok:
                    self.slots_i64_cpu[:num_seqs].numpy()[:] = slot_np.astype(np.int64)
                    self.slots_i64_npu[:num_seqs].copy_(
                        self.slots_i64_cpu[:num_seqs], non_blocking=True
                    )
                    torch.index_select(
                        self.slot_last_tok_npu,
                        0,
                        self.slots_i64_npu[:num_seqs],
                        out=self.token_ids_npu[:num_seqs],
                    )
                    if copy_rows > total_tokens:
                        self.token_ids_npu[total_tokens:copy_rows].zero_()
                else:
                    t_c = self.token_ids_cpu[:copy_rows].numpy()
                    t_c[:total_tokens] = tok_np
                    if copy_rows > total_tokens:
                        t_c[total_tokens:copy_rows] = 0
                    self.token_ids_npu[:copy_rows].copy_(
                        self.token_ids_cpu[:copy_rows], non_blocking=True
                    )

                p_c = self.positions_cpu[:copy_rows].numpy()
                p_c[:total_tokens] = pos_np
                if copy_rows > total_tokens:
                    p_c[total_tokens:copy_rows] = 1
                self.positions_npu[:copy_rows].copy_(
                    self.positions_cpu[:copy_rows], non_blocking=True
                )
                if has_mrope_delta and not use_verify_graph:
                    rp_c = self.rope_positions_cpu[:total_tokens].numpy()
                    rp_c[:] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
                    self.rope_positions_npu[:total_tokens].copy_(
                        self.rope_positions_cpu[:total_tokens], non_blocking=True
                    )
                    rope_pos_arg = self.rope_positions_npu[:total_tokens]

                rs_c = self.req_slots_cpu[:copy_seqs].numpy()
                rs_c[:num_seqs] = seq_slots_np
                if copy_seqs > num_seqs:
                    rs_c[num_seqs:copy_seqs] = self.dummy_slot
                self.req_slots_npu[:copy_seqs].copy_(
                    self.req_slots_cpu[:copy_seqs], non_blocking=True
                )

                qsl_c = self.qsl_cpu[: copy_seqs + 1].numpy()
                qsl_c[: num_seqs + 1] = q_start_np
                if copy_seqs > num_seqs:
                    qsl_c[num_seqs + 1 : copy_seqs + 1] = total_tokens
                self.qsl_npu[: copy_seqs + 1].copy_(
                    self.qsl_cpu[: copy_seqs + 1], non_blocking=True
                )

                tts_c = self.tok_to_seq_cpu[:copy_rows].numpy()
                tts_c[:total_tokens] = np.repeat(np.arange(num_seqs, dtype=np.int32), q_lens)
                if copy_rows > total_tokens:
                    tts_c[total_tokens:copy_rows] = copy_seqs - 1
                self.tok_to_seq_npu[:copy_rows].copy_(
                    self.tok_to_seq_cpu[:copy_rows], non_blocking=True
                )

                bt_c = self.block_table_cpu[:copy_seqs, :active_pages].numpy()
                bt_c[:num_seqs] = pt_np[seq_slots_np, :active_pages]
                if copy_seqs > num_seqs:
                    bt_c[num_seqs:copy_seqs] = self.dummy_kv_page
                self.block_table_npu[:copy_seqs, :active_pages].copy_(
                    self.block_table_cpu[:copy_seqs, :active_pages], non_blocking=True
                )

                pos_i64 = pos_np.astype(np.int64)
                p_col = np.clip(pos_i64 // self.page_block_tokens, 0, self.max_pages_per_seq - 1)
                phys_p = pt_np[slot_np, p_col].astype(np.int64)
                sm_c = self.slot_mapping_cpu[:copy_rows].numpy()
                sm_c[:total_tokens] = phys_p * self.page_block_tokens + (
                    pos_i64 % self.page_block_tokens
                )
                if copy_rows > total_tokens:
                    sm_c[total_tokens:copy_rows] = -1
                self.slot_mapping_npu[:copy_rows].copy_(
                    self.slot_mapping_cpu[:copy_rows], non_blocking=True
                )

            if use_verify_graph:
                assert verify_graph is not None
                short_kv_map = (
                    self.verify_graphs_short_kv_high_batch
                    if use_hb_verify
                    else self.verify_graphs_short_kv
                )
                use_short_kv_gqa = (
                    not is_longctx
                    and v_bucket == 1
                    and 1 in short_kv_map
                    and select_qwen4_verify_short_kv_gqa_splits(
                        copy_rows, max_kv_len, self.ops._aiv_cores
                    )
                    > 0
                )
                vfia_tasks = (
                    None
                    if (is_longctx or use_short_kv_gqa)
                    else (
                        self.verify_fia_tasks_high_batch.get(v_bucket)
                        if use_hb_verify
                        else self.verify_fia_tasks.get(v_bucket)
                    )
                )
                vlc_fia_tasks = (
                    (
                        self.longctx_verify_fia_tasks_high_batch.get((lc_tier, v_bucket))
                        if use_hb_verify
                        else self.longctx_verify_fia_tasks.get((lc_tier, v_bucket))
                    )
                    if is_longctx
                    else None
                )
                if use_short_kv_gqa:
                    short_kv_map[1].replay()
                else:
                    verify_graph.replay()
                updated_verify_fia = False
                defer_fia_done = bool(use_fused_verify_mtp and mtp_full_fia_tasks)
                if vfia_tasks and self.verify_fia_ws is not None:
                    updated_verify_fia = True
                    if self.use_fia_contig_kv:
                        q_fia = [int(q_lens[i]) for i in range(num_seqs)] + [1] * (
                            v_bucket - num_seqs
                        )
                        kv_fia = [
                            max(int(q_lens[i]), int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                            for i in range(num_seqs)
                        ] + [1] * (v_bucket - num_seqs)
                        self._update_bsnd_verify_fia_tasks(
                            vfia_tasks,
                            self.verify_fia_ws,
                            q_fia,
                            kv_fia,
                            record_done=not defer_fia_done,
                        )
                    else:
                        cu_fia = [int(q_start_np[i + 1]) for i in range(num_seqs)] + [
                            total_tokens + (j + 1) for j in range(v_bucket - num_seqs)
                        ]
                        kv_fia = [
                            max(1, int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                            for i in range(num_seqs)
                        ] + [1] * (v_bucket - num_seqs)
                        self._update_tnd_fia_tasks(
                            vfia_tasks,
                            self.verify_fia_ws,
                            cu_fia,
                            kv_fia,
                            record_done=not defer_fia_done,
                        )
                elif vlc_fia_tasks:
                    budget_toks = self.topk_blocks * self.cfg.indexer_compress_ratio
                    kv_lens_v = [
                        (
                            budget_toks + ((int(pos_np[r]) + 1) & 3)
                            if (int(pos_np[r]) + 1) >= budget_toks + 4
                            else max(1, int(pos_np[r]) + 1)
                        )
                        for r in range(total_tokens)
                    ] + [1] * (copy_rows - total_tokens)
                    self._update_sparse_fia_tasks(
                        vlc_fia_tasks, self.longctx_decode_fia_ws[copy_rows], kv_lens_v
                    )
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="verify", num_tokens=total_tokens, bucket=v_bucket, used_graph=True
                    )
                num_out = total_tokens
                sample_slots_out = [int(slot_np[i]) for i in range(total_tokens)]
                if use_fused_verify_mtp:
                    assert self.mtp_drafter is not None and mtp_full_graph is not None
                    mtp = self.mtp_drafter
                    self.ops.stage_verify_rollback_mtp(
                        out_tokens=self.out_tokens_npu,
                        token_ids=self.token_ids_npu,
                        positions=self.positions_npu,
                        req_slots=self.req_slots_npu,
                        qsl=self.qsl_npu,
                        runner_bt=self.block_table_npu,
                        rb_dst=self.rb_dst_npu,
                        rb_src=self.rb_src_npu,
                        mtp_tokens=mtp.tokens_npu,
                        mtp_positions=mtp.positions_npu,
                        mtp_req_slots=mtp.req_slots_npu,
                        mtp_slot_mapping=mtp.slot_mapping_npu,
                        mtp_row_seq_ids=mtp.row_seq_ids_npu,
                        mtp_accept_src_rows=mtp.accept_src_rows_npu,
                        mtp_qsl=mtp.qsl_npu,
                        mtp_bt=mtp.block_table_npu,
                        mtp_batch_last_rows=mtp.batch_last_rows_npu,
                        mtp_tail_req_slots=mtp.tail_req_slots_npu,
                        mtp_tail_positions=mtp.tail_positions_npu,
                        mtp_tail_slot_mapping=mtp.tail_slot_mapping_npu,
                        num_seqs=num_seqs,
                        mtp_bucket=mtp_full_bucket,
                        total_verify_rows=total_tokens,
                        k_draft=mtp_k,
                        active_pages=active_pages,
                        page_block_tokens=self.page_block_tokens,
                        dummy_slot=mtp.dummy_slot,
                        dummy_kv_page=mtp.dummy_kv_page,
                    )
                    self.ops.batch_rollback_states(
                        self.gdn_ssm_states,
                        self.save_gdn_ssm_states,
                        self.gdn_conv_states,
                        self.save_gdn_conv_states,
                        self.idx_k_tails,
                        self.save_idx_k_tails,
                        self.ple_conv_state,
                        self.save_ple_conv_state,
                        self.ple_tok_hist,
                        self.save_ple_tok_hist,
                        self.rb_dst_npu,
                        self.rb_src_npu,
                        num_rb=num_seqs,
                        save_ssm_deltas=self.save_gdn_ssm_deltas,
                    )
                    mtp_full_graph.replay()
                    if mtp_full_fia_tasks:
                        base_kv = [
                            max(1, int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                            for i in range(num_seqs)
                        ]
                        kv_cap_max = self._fia_contig_kv_cap
                        kv_caps_per_step = [
                            [min(kv_cap_max, kv + step_i) for kv in base_kv]
                            + [2] * (mtp_full_bucket - num_seqs)
                            for step_i in range(mtp_k)
                        ]
                        mtp.update_contig_fia_tasks(
                            mtp_full_fia_tasks,
                            kv_caps_per_step,
                            wait_prev=not updated_verify_fia,
                            record_done=True,
                        )
                    if self.is_result_rank:
                        d2h_len = (
                            compute_qwen4_d2h_pack_len(
                                num_out=num_out, num_seqs=num_seqs, k_draft=mtp_k
                            )
                            if self.ops.has_packed_step_io
                            else None
                        )
                        if d2h_len is not None and d2h_len <= self._d2h_pack_npu.shape[0]:
                            self.ops.pack_step_outputs(
                                out_tokens=self.out_tokens_npu,
                                out_logprobs=self.out_logprobs_npu,
                                draft_tokens=mtp.draft_out_tokens_npu,
                                packed_out=self._d2h_pack_npu,
                                num_out=num_out,
                                num_seqs=num_seqs,
                                k_draft=mtp_k,
                                host_packed_out=self._d2h_pack_cpu[parity],
                            )
                            packed_d2h_len = d2h_len
                        else:
                            self.out_tokens_cpu[parity, :num_out].copy_(
                                self.out_tokens_npu[:num_out], non_blocking=True
                            )
                            self.out_logprobs_cpu[parity, :num_out].copy_(
                                self.out_logprobs_npu[:num_out], non_blocking=True
                            )
                            mtp.draft_out_tokens_cpu[:mtp_k, :num_seqs].copy_(
                                mtp.draft_out_tokens_npu[:mtp_k, :num_seqs], non_blocking=True
                            )
                    fused_verify_mtp_num_seqs = num_seqs
                    fused_verify_mtp_k = mtp_k
                    if self.is_result_rank:
                        fused_seq_slots_np = seq_slots_np.copy()
                elif self.is_result_rank or is_speculative:
                    self.out_tokens_cpu[parity, :num_out].copy_(
                        self.out_tokens_npu[:num_out], non_blocking=True
                    )
                    self.out_logprobs_cpu[parity, :num_out].copy_(
                        self.out_logprobs_npu[:num_out], non_blocking=True
                    )
            elif use_prefill_graph:
                assert prefill_graph is not None
                if not use_packed_h2d:
                    sr_c = self.sample_rows_cpu[:p_seq_b].numpy()
                    sr_c[:num_sample] = sample_rows_np.astype(np.int64)
                    if p_seq_b > num_sample:
                        sr_c[num_sample:p_seq_b] = 0
                    self.sample_rows_npu[:p_seq_b].copy_(
                        self.sample_rows_cpu[:p_seq_b], non_blocking=True
                    )
                pfia_tasks = (
                    self.prefill_fia_tasks.get(p_short_key) if p_short_key is not None else None
                )
                plc_fia_tasks = (
                    self.longctx_prefill_fia_tasks.get(p_lc_key) if p_lc_key is not None else None
                )
                if p_lc_key is not None and p_lc_key in self._lcp_apc_enabled_keys:
                    target_apc = lcp_apc_save if lcp_apc_save is not None else (-1, -1)
                    if target_apc != self._lcp_apc_staged:
                        assert (
                            self._lcp_apc_meta_cpu is not None
                            and self._lcp_apc_meta_npu is not None
                        )
                        meta_c = self._lcp_apc_meta_cpu[parity].numpy()
                        meta_c[0] = target_apc[0]
                        meta_c[1] = target_apc[1]
                        self._lcp_apc_meta_npu.copy_(
                            self._lcp_apc_meta_cpu[parity], non_blocking=True
                        )
                        self._lcp_apc_staged = target_apc
                prefill_graph.replay()
                cu_fia: list[int] | None = None
                kv_fia: list[int] | None = None
                kv_lens_p: list[int] | None = None
                if pfia_tasks and p_short_key is not None:
                    cu_fia = [int(q_start_np[i + 1]) for i in range(num_seqs)] + [
                        total_tokens + (j + 1) for j in range(p_seq_b - num_seqs)
                    ]
                    kv_fia = [
                        max(1, int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                        for i in range(num_seqs)
                    ] + [1] * (p_seq_b - num_seqs)
                    self._update_tnd_fia_tasks(
                        pfia_tasks,
                        self.prefill_fia_ws[p_short_key],
                        cu_fia,
                        kv_fia,
                        wait_prev=True,
                        record_done=not (use_fused_prefill_mtp and bool(mtp_pf_fia_tasks)),
                    )
                elif plc_fia_tasks:
                    budget_toks = self.topk_blocks * self.cfg.indexer_compress_ratio
                    q_lens_tiles, kv_lens_tiles = plan_qwen4_longctx_prefill_tiles(
                        total_tokens,
                        copy_rows,
                        pos_np[:total_tokens],
                        tile_m=QWEN4_LONGCTX_PREFILL_TILE_M,
                        indexer_budget=budget_toks,
                        compress_ratio=self.cfg.indexer_compress_ratio,
                    )
                    self._update_tiled_sparse_fia_tasks(
                        plc_fia_tasks,
                        self.longctx_prefill_fia_ws[copy_rows // QWEN4_LONGCTX_PREFILL_TILE_M],
                        q_lens_tiles,
                        kv_lens_tiles,
                        wait_prev=True,
                        record_done=not (use_fused_prefill_mtp and bool(mtp_pf_lcp_fia_tasks)),
                    )
                    if use_fused_prefill_mtp and bool(mtp_pf_lcp_fia_tasks):
                        kv_lens_p = [
                            (
                                budget_toks + ((int(pos_np[r]) + 1) & 3)
                                if (int(pos_np[r]) + 1) >= budget_toks + 4
                                else max(1, int(pos_np[r]) + 1)
                            )
                            for r in range(total_tokens)
                        ] + [1] * (copy_rows - total_tokens)
                if lcp_apc_save is not None and self.ple is not None:
                    apc_rel, apc_cid = lcp_apc_save
                    if self._apc_ple_tok_hist is not None:
                        self._apc_ple_tok_hist[apc_cid].copy_(
                            self.token_ids_npu[apc_rel - 1 : apc_rel + 1]
                        )
                    if self._apc_ple_conv_state is not None:
                        self._apc_ple_conv_state[apc_cid].copy_(
                            self.ple_gvn_buf[apc_rel - 8 : apc_rel + 1]
                        )
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="prefill", num_tokens=total_tokens, bucket=p_rows_b, used_graph=True
                    )
                num_out = num_sample
                sample_slots_arr = slot_np[sample_rows_np]
                sample_slots_out = [int(x) for x in sample_slots_arr]
                if use_fused_prefill_mtp:
                    assert self.mtp_drafter is not None and mtp_pf_graph is not None
                    mtp = self.mtp_drafter
                    if can_stage_pf_mtp_npu:
                        self.ops.stage_prefill_mtp(
                            out_tokens=self.out_tokens_npu,
                            runner_tokens=self.token_ids_npu,
                            runner_positions=self.positions_npu,
                            runner_req_slots=self.req_slots_npu,
                            runner_slot_mapping=self.slot_mapping_npu,
                            runner_tok_to_seq=self.tok_to_seq_npu,
                            runner_qsl=self.qsl_npu,
                            runner_bt=self.block_table_npu,
                            slot_last_tok=self.slot_last_tok_npu,
                            mtp_tokens=mtp.tokens_npu,
                            mtp_positions=mtp.positions_npu,
                            mtp_req_slots=mtp.req_slots_npu,
                            mtp_slot_mapping=mtp.slot_mapping_npu,
                            mtp_row_seq_ids=mtp.row_seq_ids_npu,
                            mtp_qsl=mtp.qsl_npu,
                            mtp_bt=mtp.block_table_npu,
                            mtp_batch_last_rows=mtp.batch_last_rows_npu,
                            mtp_tail_req_slots=mtp.tail_req_slots_npu,
                            mtp_tail_positions=mtp.tail_positions_npu,
                            mtp_tail_slot_mapping=mtp.tail_slot_mapping_npu,
                            num_seqs=num_seqs,
                            p_seq_b=p_seq_b,
                            total_tokens=total_tokens,
                            p_rows_b=p_rows_b,
                            k_draft=mtp_pf_k,
                            active_pages=mtp_pf_active_pages,
                            page_block_tokens=self.page_block_tokens,
                            dummy_slot=mtp.dummy_slot,
                            dummy_kv_page=mtp.dummy_kv_page,
                        )
                    else:
                        self.slots_i64_cpu[:num_out].numpy()[:] = sample_slots_arr.astype(np.int64)
                        self.slots_i64_npu[:num_out].copy_(
                            self.slots_i64_cpu[:num_out], non_blocking=True
                        )
                        self.slot_last_tok_npu.index_copy_(
                            0,
                            self.slots_i64_npu[:num_out],
                            self.out_tokens_npu[:num_out, 0].to(torch.int64),
                        )
                        blk = self.page_block_tokens
                        max_col_m = mtp_pf_active_pages - 1
                        mtp_tok_c = mtp.tokens_cpu[:p_rows_b].numpy()
                        mtp_pos_c = mtp.positions_cpu[:p_rows_b].numpy()
                        mtp_rs_c = mtp.req_slots_cpu[:p_seq_b].numpy()
                        mtp_sm_c = mtp.slot_mapping_cpu[:p_rows_b].numpy()
                        mtp_rseq_c = mtp.row_seq_ids_cpu[:p_rows_b].numpy()
                        mtp_qsl_c = mtp.qsl_cpu[: p_seq_b + 1].numpy()
                        mtp_bt_c = mtp.block_table_cpu[:p_seq_b, :mtp_pf_active_pages].numpy()
                        mtp_last_c = mtp.batch_last_rows_cpu[:p_seq_b].numpy()
                        mtp_rs_t = mtp.tail_req_slots_cpu[:p_seq_b].numpy()
                        mtp_pos_t = mtp.tail_positions_cpu[
                            : max(1, mtp_pf_k - 1), :p_seq_b
                        ].numpy()
                        mtp_sm_t = mtp.tail_slot_mapping_cpu[
                            : max(1, mtp_pf_k - 1), :p_seq_b
                        ].numpy()

                        mtp_pos_c[:total_tokens] = pos_np
                        mtp_sm_c[:total_tokens] = sm_c[:total_tokens]
                        mtp_rseq_c[:total_tokens] = tts_c[:total_tokens]
                        mtp_rs_c[:num_seqs] = seq_slots_np
                        mtp_rs_t[:num_seqs] = seq_slots_np
                        mtp_qsl_c[: num_seqs + 1] = q_start_np
                        mtp_bt_c[:num_seqs] = pt_np[seq_slots_np, :mtp_pf_active_pages]
                        for idx_s in range(num_seqs):
                            beg = int(q_start_np[idx_s])
                            end = int(q_start_np[idx_s + 1])
                            if end - beg > 1:
                                mtp_tok_c[beg : end - 1] = tok_np[beg + 1 : end]
                            mtp_tok_c[end - 1] = 0
                            mtp_last_c[idx_s] = end - 1
                            last_p = int(pos_np[end - 1])
                            pt_row = pt_np[int(seq_slots_np[idx_s])]
                            for step_i in range(1, mtp_pf_k):
                                tp = last_p + step_i
                                mtp_pos_t[step_i - 1, idx_s] = tp
                                pc = min(tp // blk, max_col_m)
                                mtp_sm_t[step_i - 1, idx_s] = int(pt_row[pc]) * blk + (tp % blk)

                        if num_seqs < p_seq_b:
                            mtp_rs_c[num_seqs:p_seq_b] = mtp.dummy_slot
                            mtp_rs_t[num_seqs:p_seq_b] = mtp.dummy_slot
                            mtp_bt_c[num_seqs:p_seq_b] = mtp.dummy_kv_page
                            mtp_qsl_c[num_seqs + 1 : p_seq_b + 1] = total_tokens
                            mtp_last_c[num_seqs:p_seq_b] = 0
                            if mtp_pf_k > 1:
                                mtp_pos_t[:, num_seqs:p_seq_b] = 1
                                mtp_sm_t[:, num_seqs:p_seq_b] = -1
                        if total_tokens < p_rows_b:
                            mtp_tok_c[total_tokens:p_rows_b] = 0
                            mtp_pos_c[total_tokens:p_rows_b] = 1
                            mtp_sm_c[total_tokens:p_rows_b] = -1
                            mtp_rseq_c[total_tokens:p_rows_b] = p_seq_b - 1

                        mtp.tokens_npu[:p_rows_b].copy_(
                            mtp.tokens_cpu[:p_rows_b], non_blocking=True
                        )
                        mtp.positions_npu[:p_rows_b].copy_(
                            mtp.positions_cpu[:p_rows_b], non_blocking=True
                        )
                        mtp.req_slots_npu[:p_seq_b].copy_(
                            mtp.req_slots_cpu[:p_seq_b], non_blocking=True
                        )
                        mtp.slot_mapping_npu[:p_rows_b].copy_(
                            mtp.slot_mapping_cpu[:p_rows_b], non_blocking=True
                        )
                        mtp.row_seq_ids_npu[:p_rows_b].copy_(
                            mtp.row_seq_ids_cpu[:p_rows_b], non_blocking=True
                        )
                        mtp.qsl_npu[: p_seq_b + 1].copy_(
                            mtp.qsl_cpu[: p_seq_b + 1], non_blocking=True
                        )
                        mtp.block_table_npu[:p_seq_b, :mtp_pf_active_pages].copy_(
                            mtp.block_table_cpu[:p_seq_b, :mtp_pf_active_pages], non_blocking=True
                        )
                        mtp.batch_last_rows_npu[:p_seq_b].copy_(
                            mtp.batch_last_rows_cpu[:p_seq_b], non_blocking=True
                        )
                        if mtp_pf_k > 1:
                            mtp.tail_req_slots_npu[:p_seq_b].copy_(
                                mtp.tail_req_slots_cpu[:p_seq_b], non_blocking=True
                            )
                            mtp.tail_positions_npu[: mtp_pf_k - 1, :p_seq_b].copy_(
                                mtp.tail_positions_cpu[: mtp_pf_k - 1, :p_seq_b], non_blocking=True
                            )
                            mtp.tail_slot_mapping_npu[: mtp_pf_k - 1, :p_seq_b].copy_(
                                mtp.tail_slot_mapping_cpu[: mtp_pf_k - 1, :p_seq_b],
                                non_blocking=True,
                            )

                        # Plug each sequence's freshly sampled first token directly on NPU (zero sync)
                        mtp.tokens_npu.index_copy_(
                            0,
                            mtp.batch_last_rows_npu[:num_seqs],
                            self.out_tokens_npu[:num_seqs, 0].to(torch.int64),
                        )
                    mtp_pf_graph.replay()
                    if (
                        mtp_pf_fia_tasks
                        and p_short_key is not None
                        and cu_fia is not None
                        and kv_fia is not None
                    ):
                        self._update_tnd_fia_tasks(
                            mtp_pf_fia_tasks,
                            self.prefill_fia_ws[p_short_key],
                            cu_fia,
                            kv_fia,
                            wait_prev=not bool(pfia_tasks),
                            record_done=True,
                        )
                    elif mtp_pf_lcp_fia_tasks and kv_lens_p is not None:
                        self._update_sparse_fia_tasks(
                            mtp_pf_lcp_fia_tasks,
                            self.longctx_decode_fia_ws[copy_rows],
                            kv_lens_p,
                            wait_prev=not bool(plc_fia_tasks),
                            record_done=True,
                        )
                    if self.is_result_rank:
                        d2h_len = (
                            compute_qwen4_d2h_pack_len(
                                num_out=num_out, num_seqs=num_seqs, k_draft=mtp_pf_k
                            )
                            if self.ops.has_packed_step_io
                            else None
                        )
                        if d2h_len is not None and d2h_len <= self._d2h_pack_npu.shape[0]:
                            self.ops.pack_step_outputs(
                                out_tokens=self.out_tokens_npu,
                                out_logprobs=self.out_logprobs_npu,
                                draft_tokens=mtp.draft_out_tokens_npu,
                                packed_out=self._d2h_pack_npu,
                                num_out=num_out,
                                num_seqs=num_seqs,
                                k_draft=mtp_pf_k,
                                host_packed_out=self._d2h_pack_cpu[parity],
                            )
                            packed_d2h_len = d2h_len
                        else:
                            self.out_tokens_cpu[parity, :num_out].copy_(
                                self.out_tokens_npu[:num_out], non_blocking=True
                            )
                            self.out_logprobs_cpu[parity, :num_out].copy_(
                                self.out_logprobs_npu[:num_out], non_blocking=True
                            )
                            mtp.draft_out_tokens_cpu[:mtp_pf_k, :num_seqs].copy_(
                                mtp.draft_out_tokens_npu[:mtp_pf_k, :num_seqs], non_blocking=True
                            )
                        fused_seq_slots_np = seq_slots_np.copy()
                    fused_verify_mtp_num_seqs = num_seqs
                    fused_verify_mtp_k = mtp_pf_k
                    fused_verify_is_prefill = True
                else:
                    self.slots_i64_cpu[:num_out].numpy()[:] = sample_slots_arr.astype(np.int64)
                    self.slots_i64_npu[:num_out].copy_(
                        self.slots_i64_cpu[:num_out], non_blocking=True
                    )
                    self.slot_last_tok_npu.index_copy_(
                        0,
                        self.slots_i64_npu[:num_out],
                        self.out_tokens_npu[:num_out, 0].to(torch.int64),
                    )
                    if self.is_result_rank or is_speculative:
                        self.out_tokens_cpu[parity, :num_out].copy_(
                            self.out_tokens_npu[:num_out], non_blocking=True
                        )
                        self.out_logprobs_cpu[parity, :num_out].copy_(
                            self.out_logprobs_npu[:num_out], non_blocking=True
                        )
            else:
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="decode" if is_decode else "prefill",
                        num_tokens=total_tokens,
                        bucket=0,
                        used_graph=False,
                    )
                req_slots_list = [int(x) for x in seq_slots_np]
                q_lens_list = [int(x) for x in q_lens]
                start_pos_list = [int(pos_np[int(q_start_np[i])]) for i in range(num_seqs)]
                cu_q_lens_list = [int(x) for x in q_start_np[1:]]
                kv_lens_list = [int(x) for x in seq_lens_np]

                with self.ops.async_taskq_context(self.comm._p2p_ext):
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:total_tokens],
                        positions_npu=self.positions_npu[:total_tokens],
                        req_slots_npu=self.req_slots_npu[:num_seqs],
                        slot_mapping_npu=self.slot_mapping_npu[:total_tokens],
                        block_table_npu=self.block_table_npu[:num_seqs],
                        qsl_npu=self.qsl_npu[: num_seqs + 1],
                        tok_to_seq_npu=self.tok_to_seq_npu[:total_tokens],
                        rows=total_tokens,
                        num_seqs=num_seqs,
                        is_decode=is_decode,
                        is_verify=is_spec_verify,
                        is_longctx=is_longctx,
                        max_kv_len=max_kv_len,
                        capture_multi_hidden=(self.mtp_drafter is not None),
                        req_slots_list=req_slots_list,
                        q_lens_list=q_lens_list,
                        start_pos_list=start_pos_list,
                        cu_q_lens_list=cu_q_lens_list,
                        kv_lens_list=kv_lens_list,
                        apc_save_ids_np=apc_save_ids_np,
                        q_start_np=q_start_np,
                        slot_np=slot_np,
                        pos_np=pos_np,
                        is_multimodal=is_multimodal,
                        rope_positions_npu=rope_pos_arg,
                    )

                    num_out = num_sample
                    sample_slots_out = []
                    if num_out > 0:
                        if num_out == total_tokens and bool(
                            np.array_equal(
                                sample_rows_np, np.arange(total_tokens, dtype=sample_rows_np.dtype)
                            )
                        ):
                            sample_h = h_out
                            sample_slots_arr = slot_np
                        else:
                            self.sample_rows_cpu[:num_out].numpy()[:] = sample_rows_np.astype(
                                np.int64
                            )
                            self.sample_rows_npu[:num_out].copy_(
                                self.sample_rows_cpu[:num_out], non_blocking=True
                            )
                            sample_h = torch.index_select(h_out, 0, self.sample_rows_npu[:num_out])
                            sample_slots_arr = slot_np[sample_rows_np]
                        sample_slots_out = [int(x) for x in sample_slots_arr]

                        if num_out <= self.sample_capacity:
                            logits_slice = self.local_logits_buf[:num_out]
                            dense_bf16_gemm(sample_h, self.lm_head_w_t, out=logits_slice)
                        else:
                            logits_slice = dense_bf16_gemm(sample_h, self.lm_head_w_t)

                        if need_stochastic_path:
                            self._apply_stochastic_sampling(
                                plan,
                                logits_slice,
                                num_out,
                                use_penalty=is_penalty,
                                use_logit_mask=is_logit_mask,
                                sample_slots_np=sample_slots_arr,
                            )
                        else:
                            self.comm.top2_argmax(
                                logits_slice,
                                vocab_per_rank=self.vocab_per_rank,
                                out_tokens=self.out_tokens_npu[:num_out],
                                out_logprobs=self.out_logprobs_npu[:num_out],
                            )

                        if not is_spec_verify:
                            self.slots_i64_cpu[:num_out].numpy()[:] = sample_slots_arr.astype(
                                np.int64
                            )
                            self.slots_i64_npu[:num_out].copy_(
                                self.slots_i64_cpu[:num_out], non_blocking=True
                            )
                            self.slot_last_tok_npu.index_copy_(
                                0,
                                self.slots_i64_npu[:num_out],
                                self.out_tokens_npu[:num_out, 0].to(torch.int64),
                            )

                        if self.is_result_rank or is_speculative:
                            self.out_tokens_cpu[parity, :num_out].copy_(
                                self.out_tokens_npu[:num_out], non_blocking=True
                            )
                            self.out_logprobs_cpu[parity, :num_out].copy_(
                                self.out_logprobs_npu[:num_out], non_blocking=True
                            )

        self.end_events[parity].record()
        self._pipeline_sync.complete_launch()
        keep_host_spec = is_speculative and (
            fused_verify_mtp_num_seqs == 0 or self.is_result_rank
        )
        return _Qwen4AscendLaunchedStep(
            parity=parity,
            num_out=num_out,
            sample_slots_out=sample_slots_out,
            is_speculative=is_speculative,
            tok_np=tok_np.copy() if keep_host_spec else None,
            pos_np=pos_np.copy() if keep_host_spec and fused_verify_mtp_num_seqs == 0 else None,
            slot_np=slot_np.copy() if keep_host_spec else None,
            q_start_np=q_start_np.copy() if keep_host_spec else None,
            sample_rows_np=sample_rows_np.copy() if keep_host_spec else None,
            pt_np=pt_np.copy() if keep_host_spec and fused_verify_mtp_num_seqs == 0 else None,
            restored_seq_indices=restored_seq_indices,
            fused_verify_mtp_num_seqs=fused_verify_mtp_num_seqs,
            fused_verify_mtp_k=fused_verify_mtp_k,
            fused_verify_is_prefill=fused_verify_is_prefill,
            fused_seq_slots_np=fused_seq_slots_np,
            launch_ns=launch_ns,
            packed_d2h_len=packed_d2h_len,
        )

    def _rollback_recurrent_states(self, verified: list[VerifiedSequence]) -> None:
        dst_list: list[int] = []
        src_list: list[int] = []
        for seq in verified:
            q_len = len(seq.rows)
            n_acc = len(seq.accepted_tokens)
            if q_len > 1 and 1 <= n_acc < q_len:
                dst_list.append(int(seq.req_slot))
                src_list.append(int(seq.batch_index) * 4 + (n_acc - 1))
        num_rb = len(dst_list)
        if num_rb == 0:
            return
        self.rb_dst_cpu[:num_rb].numpy()[:] = dst_list
        self.rb_src_cpu[:num_rb].numpy()[:] = src_list
        self.rb_dst_npu[:num_rb].copy_(self.rb_dst_cpu[:num_rb], non_blocking=True)
        self.rb_src_npu[:num_rb].copy_(self.rb_src_cpu[:num_rb], non_blocking=True)
        self.ops.batch_rollback_states(
            self.gdn_ssm_states,
            self.save_gdn_ssm_states,
            self.gdn_conv_states,
            self.save_gdn_conv_states,
            self.idx_k_tails,
            self.save_idx_k_tails,
            self.ple_conv_state,
            self.save_ple_conv_state,
            self.ple_tok_hist,
            self.save_ple_tok_hist,
            self.rb_dst_npu,
            self.rb_src_npu,
            num_rb=num_rb,
            save_ssm_deltas=self.save_gdn_ssm_deltas,
        )

    @torch.inference_mode()
    def finish(
        self, step: _Qwen4AscendLaunchedStep | None
    ) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        self._pipeline_sync.on_step_finished()
        self._fia_has_prev = self._pipeline_sync.fia_has_prev

        if step.is_speculative:
            if step.fused_verify_mtp_num_seqs > 0:
                outputs_fused: list[SeqResult] = []
                npu_exec_us = (
                    max(1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
                    if self._use_event_timing
                    else max(1, (time.perf_counter_ns() - step.launch_ns) // 1000)
                )
                if self.is_result_rank:
                    assert (
                        self.mtp_drafter is not None
                        and step.tok_np is not None
                        and step.q_start_np is not None
                        and step.fused_seq_slots_np is not None
                    )
                    k = (
                        step.fused_verify_mtp_k
                        if step.fused_verify_mtp_k > 0
                        else self.mtp_drafter.num_draft_tokens
                    )
                    n_seqs = step.fused_verify_mtp_num_seqs
                    if step.packed_d2h_len > 0:
                        pack_mv = memoryview(self._d2h_pack_np[p])
                        preds_seq = pack_mv[: step.num_out]
                        lps_seq = pack_mv[step.num_out : 2 * step.num_out]
                        drafts_flat = pack_mv[
                            2 * step.num_out : 2 * step.num_out + k * n_seqs
                        ]
                    else:
                        preds_seq = memoryview(
                            np.ascontiguousarray(self._out_tokens_np[p][: step.num_out, 0])
                        )
                        lps_seq = memoryview(
                            np.ascontiguousarray(self._out_logprobs_np[p][: step.num_out, 0])
                        )
                        drafts_flat = memoryview(
                            np.ascontiguousarray(
                                self.mtp_drafter.draft_out_tokens_cpu[:k, :n_seqs].numpy()
                            ).reshape(-1)
                        )
                    records, ver_seq_steps, ver_acc = build_qwen4_fused_spec_results(
                        preds_list=preds_seq,
                        lps_list=lps_seq,
                        toks_list=memoryview(step.tok_np),
                        q_start_list=memoryview(step.q_start_np),
                        seq_slots_list=memoryview(step.fused_seq_slots_np),
                        drafts_flat=drafts_flat,
                        num_seqs=n_seqs,
                        k_draft=k,
                        is_prefill_last_only=step.fused_verify_is_prefill,
                    )
                    outputs_fused = [
                        SeqResult(
                            req_slot=req_slot,
                            accepted_token=acc[0],
                            accepted_logprob_bits=lps[0],
                            accepted_tokens=acc,
                            accepted_logprobs_bits=lps,
                            next_draft_tokens=drafts,
                        )
                        for req_slot, acc, lps, drafts in records
                    ]
                    if ver_seq_steps > 0:
                        self._mtp_verify_steps += 1
                        self._mtp_verify_seq_steps += ver_seq_steps
                        self._mtp_accepted_tokens += ver_acc
                        self._mtp_total_us += npu_exec_us
                return outputs_fused, npu_exec_us

            assert (
                step.tok_np is not None
                and step.sample_rows_np is not None
                and step.q_start_np is not None
                and step.slot_np is not None
                and step.pos_np is not None
                and step.pt_np is not None
            )
            toks_np = self._out_tokens_np[p]
            lps_np = self._out_logprobs_np[p]
            verified = verify_batch(
                predictions=toks_np[: step.num_out, 0],
                logprob_bits=lps_np[: step.num_out, 0],
                token_ids=step.tok_np,
                sample_rows=step.sample_rows_np,
                query_start_loc=step.q_start_np,
                req_slot_ids=step.slot_np,
            )
            self._rollback_recurrent_states(verified)
            drafts: dict[int, list[int]] = {}
            if self.mtp_drafter is not None:
                with self.ops.async_taskq_context(self.comm._p2p_ext):
                    drafts = self.mtp_drafter.draft(
                        verified,
                        token_ids=step.tok_np,
                        positions=step.pos_np,
                        req_slot_ids=step.slot_np,
                        query_start_loc=step.q_start_np,
                        page_table_np=step.pt_np,
                        target_multi_hidden=self.target_multi_hidden_buf,
                        apc_restored_seq_indices=step.restored_seq_indices,
                    )
            if drafts:
                done_event = self.mtp_done_event
            else:
                self.end_events[p].record()
                self.end_events[p].synchronize()
                done_event = self.end_events[p]
            outputs = seq_results(verified, drafts) if self.is_result_rank else []
            npu_exec_us = (
                max(1, int(self.start_events[p].elapsed_time(done_event) * 1000.0))
                if self._use_event_timing
                else max(1, (time.perf_counter_ns() - step.launch_ns) // 1000)
            )
            if self.is_result_rank and verified:
                verify_seqs = [s for s in verified if len(s.rows) > 1]
                if verify_seqs:
                    self._mtp_verify_steps += 1
                    self._mtp_verify_seq_steps += len(verify_seqs)
                    self._mtp_accepted_tokens += sum(len(s.accepted_tokens) for s in verify_seqs)
                    self._mtp_total_us += npu_exec_us
            return outputs, npu_exec_us

        outputs: list[SeqResult] = []
        if self.is_result_rank and step.num_out > 0:
            toks_np = self._out_tokens_np[p]
            lps_np = self._out_logprobs_np[p]
            for i in range(step.num_out):
                outputs.append(
                    SeqResult(
                        req_slot=step.sample_slots_out[i],
                        accepted_token=int(toks_np[i, 0]),
                        accepted_logprob_bits=int(lps_np[i, 0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks_np[i, 1]),
                        runner_up_logprob_bits=int(lps_np[i, 1]) & 0xFFFF_FFFF,
                    )
                )
        npu_exec_us = (
            max(1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
            if self._use_event_timing
            else max(1, (time.perf_counter_ns() - step.launch_ns) // 1000)
        )
        return outputs, npu_exec_us

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def signal_abort(self) -> None:
        return None

    def _build_graph_registry(self) -> GraphLifecycleRegistry:
        reg = GraphLifecycleRegistry(owner=self)

        def _reset_lcp_apc_meta() -> None:
            self._lcp_apc_staged = (-1, -1)
            if self._lcp_apc_meta_npu is not None:
                self._lcp_apc_meta_npu.fill_(-1)

        reg.register_auxiliary(
            [
                self.verify_graphs_high_batch,
                self.verify_graphs_short_kv,
                self.verify_graphs_short_kv_high_batch,
                self.longctx_verify_graphs,
                self.longctx_verify_graphs_high_batch,
                self.decode_fia_tasks,
                self.verify_fia_tasks,
                self.verify_fia_tasks_high_batch,
                self.prefill_fia_tasks,
                self.longctx_decode_fia_tasks,
                self.longctx_verify_fia_tasks,
                self.longctx_verify_fia_tasks_high_batch,
                self.longctx_prefill_fia_tasks,
                self._lcp_apc_enabled_keys,
            ],
            on_clear=_reset_lcp_apc_meta,
        )
        reg.register_auxiliary(
            on_clear=lambda: (
                self._apc_gdn_graph_cache.clear()
                if self._apc_gdn_graph_cache is not None
                else None
            )
        )
        reg.register_stage("decode", [self.decode_graphs])
        reg.register_stage("longctx_decode", [self.longctx_decode_graphs])
        reg.register_stage("verify", [self.verify_graphs])
        reg.register_stage("prefill", [self.prefill_graphs])
        reg.register_stage("longctx_prefill", [self.longctx_prefill_graphs])
        mtp_attrs = (
            "mtp_full_graphs",
            "mtp_full_graphs_high_batch",
            "mtp_full_fia_tasks",
            "mtp_full_fia_tasks_high_batch",
            "longctx_mtp_full_graphs",
            "longctx_mtp_full_graphs_high_batch",
            "mtp_tail_graphs",
            "mtp_tail_graphs_high_batch",
            "mtp_tail_fia_tasks",
            "mtp_tail_fia_tasks_high_batch",
            "longctx_mtp_tail_graphs",
            "longctx_mtp_tail_graphs_high_batch",
            "mtp_prefill_full_graphs",
            "mtp_prefill_full_graphs_high_batch",
            "mtp_prefill_fia_tasks",
            "mtp_prefill_fia_tasks_high_batch",
            "longctx_mtp_prefill_full_graphs",
            "longctx_mtp_prefill_full_graphs_high_batch",
            "longctx_mtp_prefill_fia_tasks",
            "longctx_mtp_prefill_fia_tasks_high_batch",
        )
        reg.register_stage(
            "mtp",
            on_clear=lambda: clear_named_graph_dicts(self.mtp_drafter, mtp_attrs),
            is_active=lambda: self.mtp_drafter is not None,
        )
        return reg

    def recapture_graphs(self) -> list[str]:
        """Drop and recapture Ascend NPUGraphs with a fresh NPU graph pool handle."""
        if not self.enable_npugraph:
            return []

        def _alloc_pool() -> None:
            # Freeing all NPUGraphs drops the C++ pool refcount to 0; allocate a fresh pool handle
            # before re-capturing to avoid NPUCachingAllocator `use_count > 0` assertions.
            self.graph_pool = torch.npu.graph_pool_handle()

        def _capture() -> None:
            self._capture_decode_graphs()
            self._capture_prefill_graphs()
            if self._apc_gdn_graph_cache is not None:
                self._apc_gdn_graph_cache.capture(graph_pool=self.graph_pool)
            if self.mtp_drafter is not None:
                self._capture_verify_graphs()
                self.mtp_drafter.capture_graphs()

        barrier = (lambda: dist.barrier()) if dist.is_initialized() else None
        return self._build_graph_registry().recapture(
            sync_fn=lambda: torch.npu.synchronize(self.device),
            barrier_fn=barrier,
            empty_cache_fn=torch.npu.empty_cache,
            pre_capture_fn=_alloc_pool,
            capture_fn=_capture,
            post_barrier_fn=barrier,
        )

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if not abort:
            if self.is_result_rank and self._mtp_verify_steps > 0:
                mean_acc = self._mtp_accepted_tokens / float(max(1, self._mtp_verify_seq_steps))
                eff_tpot_ms = (self._mtp_total_us / 1000.0) / max(1, self._mtp_accepted_tokens)
                eff_tps = (
                    self._mtp_accepted_tokens / (self._mtp_total_us / 1e6)
                    if self._mtp_total_us > 0
                    else 0.0
                )
                print(
                    f"[MTP] summary: verify_steps={self._mtp_verify_steps}, "
                    f"accepted_tokens={self._mtp_accepted_tokens}, "
                    f"mean_accept={mean_acc:.2f}/{self.num_spec_tokens + 1}, "
                    f"eff_tpot={eff_tpot_ms:.2f}ms ({eff_tps:.1f} tok/s)",
                    flush=True,
                )
            self.exec_auditor.flush_json()
        self.comm.close(abort=abort)
        if dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
