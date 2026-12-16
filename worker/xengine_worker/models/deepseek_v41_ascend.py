# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Huawei Ascend 910C (`torch_npu` + Ascend C + HCCL + NPUGraph) runner
for DeepSeek-V4.1-Flash (`deepseek_v41`).

Implements the full 40-layer DeepSeek-V4.1-Flash backbone:
- 4-stream Hyper-Connections (mHC, 20-iter Sinkhorn-Knopp in FP32 + Ascend C fused post-add)
- MLA Q/KV LoRA projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`) with `FRACTAL_NZ` weights
- Unified paged `kv_arena` (`[total_slots, 1, 512]` BF16) + `_SwaPagePool` (128-token SWA)
- Custom Ascend C 48-core Split-K paged sparse MLA (`dsv41_sparse_mla_splitk` / `fwd`)
- Sparse MoE (shared expert + MXFP4/BF16 routed experts with `swiglu_limit=10.0`)
- Full-40-layer `torch.npu.NPUGraph` decode capture with `HCCL_OP_EXPANSION_MODE=AIV`
- Zero `.item()`, `.cpu()`, or host sync on per-step hot paths
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from xengine_worker.ascend_config import (
    build_mega_moe_active_mask_slice,
    is_mxfp8_triton_aligned,
    resolve_w8a8_attn_enabled,
    wrap_guarded_mega_moe,
)
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.kernels_ascend.flash_offload import AscendFlashOffloadEngine
from xengine_worker.kernels_ascend.hccl_collectives import (
    AscendHcclCollectives,
    init_hccl_group,
)
from xengine_worker.kv_dram_tier import (
    KV_TRANSFER_DIR_D2H,
    KV_TRANSFER_DIR_H2D,
    HostDramKvTier,
)
from xengine_worker.models._deepseek_v41_common import (
    can_use_ragged_verify_graph,
    stage_and_sample_stochastic_logits,
)
from xengine_worker.models._deepseek_v41_sail_helpers import (
    _SwaPagePool,
    _build_engram_tables,
    _precompute_cos_sin_np,
)
from xengine_worker.models._fp8_scale_utils import (
    dequant_fp8_float_tensors as _dequant_fp8_float_tensors,
    slice_fp8_scale_safetensor as _slice_fp8_scale_safetensor,
)
from xengine_worker.models.deepseek_v41_ascend_dspark import (
    DeepSeekV41AscendDSparkDrafter,
)
from xengine_worker.multimodal import (
    DeepSeekV41VisionConfig,
    DeepSeekV41VisionTower,
    SlotMultimodalState,
    load_staged_manifest,
    merge_deepseek_multimodal_prefill,
)
from xengine_worker.numa_pin import pin_process_to_device_numa
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.shm_bridge import (
    DECODE_GRAPH_BUCKETS,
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
    select_decode_bucket,
)
from xengine_worker.spec_decode import seq_results, verify_batch


@dataclass
class _AscendCompressorWeights:
    compress_ratio: int
    comp_idx: int
    norm_weight: torch.Tensor
    wkv_weight: torch.Tensor
    wgate_weight: torch.Tensor | None
    wboth_bf16_t: torch.Tensor | None = None


@dataclass
class _AscendIndexerWeights:
    owns_k: bool
    kv_src_idx: int
    compress_ratio: int
    is_candidate_source: bool
    uses_candidates: bool
    wq_b_bf16: torch.Tensor
    weights_proj_bf16: torch.Tensor
    wk_bf16: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    wq_b_mxfp8: torch.Tensor | None = None
    wq_b_mxfp8_sf: torch.Tensor | None = None


@dataclass
class _AscendEngramWeights:
    layer_hash_idx: int
    vocab_start_idx: int
    vocab_end_idx: int
    embed_weight_u8: torch.Tensor
    embed_scale_u8: torch.Tensor
    qk_prod_f32: torch.Tensor
    wkv_bf16: torch.Tensor


@dataclass
class _AscendLayerWeights:
    layer_id: int
    arena_swa_layer_idx: int
    compress_ratio: int
    kv_src_idx: int
    attn_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    hc_attn_fn_f32: torch.Tensor
    hc_attn_base_f32: torch.Tensor
    hc_attn_scale_f32: torch.Tensor
    hc_ffn_fn_f32: torch.Tensor
    hc_ffn_base_f32: torch.Tensor
    hc_ffn_scale_f32: torch.Tensor
    attn_sink_f32: torch.Tensor
    wq_a_bf16: torch.Tensor
    q_norm_weight: torch.Tensor
    wq_b_bf16: torch.Tensor
    wkv_bf16: torch.Tensor
    kv_norm_weight: torch.Tensor
    wo_a_bf16: torch.Tensor
    wo_b_bf16: torch.Tensor
    gate_weight_f32: torch.Tensor
    gate_bias_f32: torch.Tensor
    shared_w13_bf16: torch.Tensor
    shared_w2_bf16: torch.Tensor
    experts_w13_bf16: torch.Tensor | None
    experts_w2_bf16: torch.Tensor | None
    experts_w13_packed: torch.Tensor | None
    experts_w13_scale: torch.Tensor | None
    experts_w2_packed: torch.Tensor | None
    experts_w2_scale: torch.Tensor | None
    top_k: int
    experts_w13_i8: torch.Tensor | None = None
    experts_w13_i8_scale: torch.Tensor | None = None
    experts_w13_i8_scale_f32: torch.Tensor | None = None
    experts_w13_i8_offset: torch.Tensor | None = None
    experts_w2_i8: torch.Tensor | None = None
    experts_w2_i8_scale: torch.Tensor | None = None
    experts_w2_i8_offset: torch.Tensor | None = None
    experts_w13_mxfp4_nz: torch.Tensor | None = None
    experts_w13_mxfp4_sf: torch.Tensor | None = None
    experts_w2_mxfp4_nz: torch.Tensor | None = None
    experts_w2_mxfp4_sf: torch.Tensor | None = None
    mega_moe_w13_list: list[torch.Tensor] | None = None
    mega_moe_w2_list: list[torch.Tensor] | None = None
    mega_moe_w13_sc_i64_list: list[torch.Tensor] | None = None
    mega_moe_w2_sc_i64_list: list[torch.Tensor] | None = None
    mega_moe_b13_list: list[torch.Tensor] | None = None
    mega_moe_b2_list: list[torch.Tensor] | None = None
    cube_moe_w13_nz: torch.Tensor | None = None
    cube_moe_w2_nz: torch.Tensor | None = None
    cube_moe_w13_sc_f32: torch.Tensor | None = None
    cube_moe_w2_sc_f32: torch.Tensor | None = None
    shared_w13_i8: torch.Tensor | None = None
    shared_w13_i8_scale: torch.Tensor | None = None
    shared_w2_i8: torch.Tensor | None = None
    shared_w2_i8_scale: torch.Tensor | None = None
    compressor: _AscendCompressorWeights | None = None
    indexer: _AscendIndexerWeights | None = None
    engram: _AscendEngramWeights | None = None
    wq_kv_t_bf16: torch.Tensor | None = None
    wq_kv_i8: torch.Tensor | None = None
    wq_kv_i8_scale: torch.Tensor | None = None
    wq_kv_mxfp8: torch.Tensor | None = None
    wq_kv_mxfp8_sf: torch.Tensor | None = None
    wq_b_i8: torch.Tensor | None = None
    wq_b_i8_scale: torch.Tensor | None = None
    wq_b_mxfp8: torch.Tensor | None = None
    wq_b_mxfp8_sf: torch.Tensor | None = None
    wo_a_i8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    wo_a_mxfp8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    wo_b_mxfp8: torch.Tensor | None = None
    wo_b_mxfp8_sf: torch.Tensor | None = None
    wo_a_nz_groups: tuple[torch.Tensor, ...] | None = None
    hc_attn_fn_kn_nd: torch.Tensor | None = None
    hc_ffn_fn_kn_nd: torch.Tensor | None = None
    gate_bias_vl_f32: torch.Tensor | None = None
    shared_w13_sp_bf16: torch.Tensor | None = None
    shared_w2_sp_bf16: torch.Tensor | None = None


@dataclass(frozen=True)
class _AscendSpecVerifyContext:
    num_sample: int
    sample_rows_np: np.ndarray
    slot_np: np.ndarray
    tok_np: np.ndarray
    pos_np: np.ndarray
    q_start_np: np.ndarray
    pt_np: np.ndarray
    main_x_out: torch.Tensor | None


@dataclass(frozen=True)
class _AscendLaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    dp_out_indices: list[tuple[int, int]] | None = None
    spec_ctx: _AscendSpecVerifyContext | None = None
    obs_key: str = ""


class DeepSeekV41AscendStepRunner:
    """Native Huawei Ascend 910C execution engine for DeepSeek-V4.1-Flash."""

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
        import torch_npu

        del allreduce_name, allreduce_blocks, allreduce_threads
        t0 = time.monotonic()
        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.geometry = bridge.superblock.geometry
        self.world_size = int(self.geometry.world_size)
        self.runtime_config = (
            WorkerRuntimeConfig.from_env() if runtime_config is None else runtime_config
        )
        self.ascend_cfg = self.runtime_config.ascend
        self.spec_method = self.runtime_config.spec_method
        self.num_spec_tokens = int(self.runtime_config.num_spec_tokens)
        self.spec_high_batch_threshold = int(self.runtime_config.spec_high_batch_threshold)
        self.spec_high_batch_tokens = int(self.runtime_config.spec_high_batch_tokens)
        self._high_batch_verify_width: int = (
            self.spec_high_batch_tokens + 1
            if (
                self.spec_high_batch_threshold > 0
                and 0 < self.spec_high_batch_tokens < self.num_spec_tokens
            )
            else 0
        )
        self.dspark_enabled = self.spec_method == "dspark" and self.num_spec_tokens > 0

        # 16-die Ascend 910C (8 dual-die cards = 1.0 TiB HBM):
        # - Attention, Compressor, Indexer, mHC, and LM Head run DP=2 x TP=8 (default) or
        #   DP=4 x TP=4 (`XENGINE_ASCEND_DP_SIZE=4`, 2x smaller Attention & 4-die TP collectives)
        # - Routed MoE runs full EP=16 (24 full experts/die, zero TP slicing).
        if self.world_size == 16:
            req_dp = int(self.ascend_cfg.dp_size)
            if not self.ascend_cfg.enable_dp_attn or req_dp == 1:
                self.dp_size = 1
                self.tp_size = 16
                self.ep_size = 1
                self.moe_ep_size = 16
            elif req_dp == 4:
                self.dp_size = 4
                self.tp_size = 4
                self.ep_size = 4
                self.moe_ep_size = 16
            else:
                self.dp_size = 2
                self.tp_size = 8
                self.ep_size = 2
                self.moe_ep_size = 16
        elif self.world_size == 8:
            eff_dp = ascend_ops.resolve_ascend_dp_size(
                int(self.ascend_cfg.dp_size),
                world_size=self.world_size,
                enable_dp_attn=self.ascend_cfg.enable_dp_attn,
            )
            if eff_dp == 2:
                self.dp_size = 2
                self.tp_size = 4
                self.ep_size = 2
                self.moe_ep_size = 8
            else:
                self.dp_size = 1
                self.tp_size = 8
                self.ep_size = 1
                self.moe_ep_size = 8
        else:
            self.tp_size = self.world_size
            self.ep_size = 1
            self.dp_size = 1
            self.moe_ep_size = 1
        self.tp_rank = self.rank % self.tp_size
        self.ep_rank = self.rank // self.tp_size
        self.dp_rank = self.ep_rank
        self.moe_ep_rank = self.rank if self.moe_ep_size == self.world_size else self.ep_rank
        self.use_dp_attn: bool = self.dp_size >= 2
        self._sparse_attn_backend: str = ascend_ops.resolve_sparse_attn_backend(
            self.ascend_cfg.sparse_attn_backend
        )
        self.pp_size: int = 1
        self.is_first_pp: bool = True
        self.is_last_pp: bool = True
        self.is_result_rank: bool = self.rank == 0
        self._closed: bool = False
        base_triton_cache = os.environ.get("TRITON_CACHE_DIR", "").strip()
        if not base_triton_cache:
            base_triton_cache = os.path.join(os.path.expanduser("~"), ".triton", "cache")
        rank_cache_suffix = f"rank_{self.rank}"
        if os.path.basename(base_triton_cache.rstrip("/")) != rank_cache_suffix:
            os.environ["TRITON_CACHE_DIR"] = os.path.join(base_triton_cache, rank_cache_suffix)

        import multiprocessing

        # CANN's lazy `tbe.common.repository_manager` calls `mp.Manager()` during
        # first aclop (`npu_format_cast`). Force `spawn` so it never `fork()`s a
        # multi-threaded HCCL/aclrt worker process (which deadlocks on mutexes).
        multiprocessing.set_start_method("spawn", force=True)
        torch.npu.set_device(self.rank)
        torch.npu.set_compile_mode(jit_compile=False)
        self.device = torch.device("npu", self.rank)

        # Build/load custom Ascend C kernels on rank 0 first if enabled.
        ascend_ops.set_ascend_no_aclnn_mode(self.ascend_cfg.no_aclnn)
        if self.ascend_cfg.enable_ascendc_ops and self.rank == 0:
            ascend_ops.get_ascend_ops_extension(aot_ops_lib=self.ascend_cfg.aot_ops_lib)
            self._op_dispatch = ascend_ops.get_ascend_op_dispatch(
                refresh=True, aot_ops_lib=self.ascend_cfg.aot_ops_lib
            )
            from xengine_worker.kernels_ascend.aclrt_runtime import probe_ascend_capabilities

            caps = probe_ascend_capabilities(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib, device_id=self.rank
            )
            print(
                f"DeepSeekV41AscendStepRunner: capabilities {caps.format_summary()} "
                f"dispatch({self._op_dispatch.format_summary()})",
                flush=True,
            )

        self.hccl_group = init_hccl_group(
            rank=self.rank,
            world_size=self.world_size,
            dist_init_file=dist_init_file,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
        )
        if self.world_size > 1 and self.hccl_group is not None:
            dist.barrier(group=self.hccl_group)
        if (
            self.ascend_cfg.enable_ascendc_ops
            and not ascend_ops.is_ascendc_available()
            and not ascend_ops.mega_moe_uses_mxfp4()
        ):
            raise RuntimeError(
                "XENGINE_ASCEND_ENABLE_ASCENDC_OPS is enabled but custom Ascend C kernel library "
                "failed to load; refusing silent FP32 vector fallback "
                "(set XENGINE_ASCEND_ENABLE_ASCENDC_OPS=0 to explicitly opt out)."
            )
        if self.ep_size > 1 and self.hccl_group is not None:
            tp_groups = [
                dist.new_group(ranks=list(range(ep_i * self.tp_size, (ep_i + 1) * self.tp_size)))
                for ep_i in range(self.ep_size)
            ]
            self.tp_group = tp_groups[self.ep_rank]
            dp_groups = [
                dist.new_group(ranks=[ep_i * self.tp_size + t_i for ep_i in range(self.ep_size)])
                for t_i in range(self.tp_size)
            ]
            self.dp_group = dp_groups[self.tp_rank]
            dist.barrier(group=self.hccl_group)
        else:
            self.tp_group = self.hccl_group
            self.dp_group = None
        if self.ascend_cfg.enable_ascendc_ops and self.rank != 0:
            ascend_ops.get_ascend_ops_extension(aot_ops_lib=self.ascend_cfg.aot_ops_lib)
        self._op_dispatch = ascend_ops.get_ascend_op_dispatch(
            refresh=True, aot_ops_lib=self.ascend_cfg.aot_ops_lib
        )

        # Parse DeepSeek-V4.1 config.json
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tcfg: dict[str, Any] = raw_cfg.get("text_config", raw_cfg)
        self.vocab_size = int(tcfg["vocab_size"])
        self.vocab_per_rank = self.vocab_size // self.tp_size
        self.hidden_size = int(tcfg["hidden_size"])
        self.moe_inter_size = int(tcfg["moe_intermediate_size"])
        self.inter_per_rank = self.moe_inter_size // self.tp_size
        self.num_layers = int(tcfg["num_hidden_layers"])
        self.num_heads = int(tcfg["num_attention_heads"])
        self.local_heads = self.num_heads // self.tp_size
        self.head_dim = int(tcfg["head_dim"])
        self.rope_dim = int(tcfg["qk_rope_head_dim"])
        self.q_lora_rank = int(tcfg["q_lora_rank"])
        self.o_groups = int(tcfg.get("o_groups", 8))
        self.o_lora_rank = int(tcfg.get("o_lora_rank", 1024))
        self.window_size = int(tcfg.get("sliding_window", 128))
        self.norm_eps = float(tcfg.get("rms_norm_eps", 1.0e-20))
        self.sm_scale = float(self.head_dim**-0.5)

        self.n_routed_experts = int(tcfg["n_routed_experts"])
        self.local_num_experts = self.n_routed_experts // self.moe_ep_size
        self.expert_start_id = self.moe_ep_rank * self.local_num_experts
        self.expert_end_id = self.expert_start_id + self.local_num_experts
        self.expert_inter_size = (
            self.moe_inter_size
            if self.moe_ep_size == self.world_size and self.moe_ep_size > 1
            else self.inter_per_rank
        )
        self.num_experts_per_tok = int(tcfg["num_experts_per_tok"])
        self.routed_scaling_factor = float(tcfg.get("routed_scaling_factor", 1.5))
        self.swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))
        self.compress_ratios = tuple(
            int(x) for x in tcfg.get("compress_ratios", [0] * self.num_layers)
        )
        self.hc_mult = int(tcfg.get("hc_mult", 4))
        self.hc_sinkhorn_iters = int(tcfg.get("hc_sinkhorn_iters", 20))
        self.hc_eps = float(tcfg.get("hc_eps", 1.0e-6))

        # Compressor + DSA Sparse Indexer + Engram V2 config
        self.kv_source_layers = tuple(int(x) for x in tcfg.get("kv_source_layer_ids", ()))
        self.index_source_layers = tuple(int(x) for x in tcfg.get("index_source_layer_ids", ()))
        self.index_n_heads = int(tcfg.get("index_n_heads", 32))
        self.index_local_heads = max(1, self.index_n_heads // self.tp_size)
        self.index_head_dim = int(tcfg.get("index_head_dim", 128))
        self.index_topk = int(tcfg.get("index_topk", 512))
        self.index_weight_scale = float(self.index_head_dim**-0.5)
        self.candidate_source_layer = int(tcfg.get("candidate_source_layer_id", -1))
        self.candidate_block_size = int(tcfg.get("candidate_block_size", 16))
        self.candidate_topk_blocks = int(tcfg.get("candidate_topk_blocks", 2048))

        self.engram_layer_ids = tuple(int(x) for x in tcfg.get("engram_layer_ids", ()))
        self.engram_num_embeddings = tuple(int(x) for x in tcfg.get("engram_num_embeddings", ()))
        self.engram_max_ngram = int(tcfg.get("engram_max_ngram_size", 4))
        self.engram_n_heads = int(tcfg.get("engram_n_heads", 8))
        self.engram_head_dim = int(tcfg.get("engram_head_dim", 256))
        self.engram_pad_id = int(tcfg.get("engram_pad_token_id", 2))
        self.engram_vocab_size = int(tcfg.get("engram_vocab_size", 16000000))
        self.engram_compressed_vocab = int(tcfg.get("engram_compressed_vocab_size", 99092))
        self.engram_token_map_npu: torch.Tensor | None = None
        self.engram_mult_npu: torch.Tensor | None = None
        self.engram_primes_npu: torch.Tensor | None = None
        self.engram_offsets_npu: torch.Tensor | None = None
        self.engram_pad_comp_id: int = 0

        # Native 3-layer DSpark (`mtp.0..2` + `markov_head`) speculative drafter config
        self.num_mtp_layers: int = 3
        self.dspark_noise_token_id: int = int(tcfg.get("dspark_noise_token_id", 128799))
        self.dspark_target_layers: tuple[int, ...] = tuple(
            int(x) for x in tcfg.get("dspark_target_layer_ids", (37, 38, 39))
        )
        self.dspark_markov_rank: int = int(tcfg.get("dspark_markov_rank", 256))
        self.dspark_n_experts: int = int(tcfg.get("dspark_n_routed_experts", 128))
        self.dspark_top_k: int = int(tcfg.get("dspark_num_experts_per_tok", 3))
        if self.moe_ep_size > 1:
            d_per_ep = self.dspark_n_experts // self.moe_ep_size
            self.dspark_expert_start_id = self.moe_ep_rank * d_per_ep
            self.dspark_expert_end_id = (self.moe_ep_rank + 1) * d_per_ep
        else:
            self.dspark_expert_start_id = 0
            self.dspark_expert_end_id = self.dspark_n_experts
        self.mtp_layers: list[_AscendLayerWeights] = []
        self.mtp_wkv_fused_bf16: torch.Tensor | None = None
        self.mtp_wkv_fused_mxfp8: torch.Tensor | None = None
        self.mtp_wkv_fused_mxfp8_sf: torch.Tensor | None = None
        self.dspark_main_proj_mxfp8: torch.Tensor | None = None
        self.dspark_main_proj_mxfp8_sf: torch.Tensor | None = None
        self.dspark_drafter: DeepSeekV41AscendDSparkDrafter | None = None

        # Geometry & KV sizing
        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        raw_local_step = (
            max(4096, (self.max_step_tokens + self.dp_size - 1) // self.dp_size)
            if (self.use_dp_attn and self.dp_size > 1 and self.max_step_tokens > 4096)
            else self.max_step_tokens
        )
        self.max_graph_bucket = min(self.max_seqs, int(bridge.superblock.max_decode_graph_seqs))
        self._local_max_r: int = ((max(raw_local_step, self.max_graph_bucket, 128) + 15) // 16) * 16
        expected_dp = self.ascend_cfg.scheduler_attention_dp_width
        if expected_dp > 0:
            actual_dp = self.dp_size if self.use_dp_attn else 1
            if actual_dp != expected_dp:
                raise RuntimeError(
                    f"Scheduler/worker DP topology mismatch: scheduler attention_dp_width={expected_dp} "
                    f"!= worker effective dp_size={actual_dp} (use_dp_attn={self.use_dp_attn})"
                )
        self.num_kv_pages = int(num_kv_pages)
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            int(self.geometry.max_pages_per_seq) * 128,
        )
        assert self.max_model_len < (1 << 24), (
            f"max_model_len={self.max_model_len} exceeds float32 exact integer range (2^24) "
            "required for AI Core Sort32 indexer sorting"
        )
        self.bt_width = min(
            int(self.geometry.max_pages_per_seq),
            (self.max_model_len + 127) // 128,
        )

        use_file_p2p_boot = self.world_size > 1 and (
            self.ascend_cfg.p2p_bootstrap_mode == "file"
            or (self.ascend_cfg.p2p_bootstrap_mode == "auto" and self.ascend_cfg.no_aclnn)
        )
        p2p_store_dir = Path(f"{dist_init_file}.p2p_ipc")
        world_p2p_boot = None
        tp_p2p_boot = None
        dp_p2p_boot = None
        if use_file_p2p_boot:
            from xengine_worker.kernels_ascend.aclrt_runtime import FileP2pBootstrap

            world_p2p_boot = FileP2pBootstrap(
                p2p_store_dir, rank=self.rank, world_size=self.world_size, namespace="world"
            )
            if self.ep_size > 1:
                tp_p2p_boot = FileP2pBootstrap(
                    p2p_store_dir,
                    rank=self.tp_rank,
                    world_size=self.tp_size,
                    namespace=f"tp_ep{self.ep_rank}",
                )
                dp_p2p_boot = FileP2pBootstrap(
                    p2p_store_dir,
                    rank=self.dp_rank,
                    world_size=self.dp_size,
                    namespace=f"dp_tp{self.tp_rank}",
                )

        self.comm = AscendHcclCollectives(
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            hccl_group=self.hccl_group,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
            max_top2_rows=max(self._local_max_r, 512),
            p2p_bootstrap=world_p2p_boot,
        )
        if self.ep_size > 1:
            self.tp_comm = AscendHcclCollectives(
                rank=self.tp_rank,
                world_size=self.tp_size,
                device=self.device,
                hccl_group=self.tp_group,
                hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
                max_top2_rows=max(self._local_max_r, 512),
                enable_mc_p2p=True,
                p2p_bootstrap=tp_p2p_boot,
            )
            self.dp_comm = AscendHcclCollectives(
                rank=self.dp_rank,
                world_size=self.dp_size,
                device=self.device,
                hccl_group=self.dp_group,
                hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
                max_top2_rows=max(self._local_max_r, 512),
                p2p_bootstrap=dp_p2p_boot,
            )
        else:
            self.tp_comm = self.comm
            self.dp_comm = self.comm

        # Pre-warm all collective primitives (AllReduce, AllGather, ReduceScatter) on
        # `comm`, `tp_comm`, and `dp_comm` while full HBM is free so HCCL allocates its
        # internal IPC/ring buffers eagerly rather than lazily during NPUGraph capture.
        if self.world_size > 1 and self.hccl_group is not None and self.device.type == "npu":
            from xengine_worker.ascend_config import mxfp8_router_packed_bytes

            _wb = mxfp8_router_packed_bytes(self.hidden_size, self.num_experts_per_tok)
            _w_ar = torch.zeros((64, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            self.comm.all_reduce_bf16(_w_ar, output=_w_ar)
            if self.ep_size > 1:
                self.tp_comm.all_reduce_bf16(_w_ar, output=_w_ar)
                _warm_rows = max(2048, self._local_max_r)
                _warm_chunk = (_warm_rows + self.tp_size - 1) // self.tp_size
                _tp_loc = torch.zeros((_warm_chunk, _wb), dtype=torch.int8, device=self.device)
                _tp_all = torch.zeros(
                    (_warm_chunk * self.tp_size, _wb), dtype=torch.int8, device=self.device
                )
                self.tp_comm.all_gather_bytes(_tp_loc, output=_tp_all)
                _dp_all = torch.zeros(
                    (_warm_chunk * self.tp_size * self.dp_size, _wb),
                    dtype=torch.int8,
                    device=self.device,
                )
                self.dp_comm.all_gather_bytes(_tp_all, output=_dp_all)
                _rs_dp_in = torch.zeros(
                    (_warm_rows * self.dp_size, self.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                _rs_dp_out = torch.zeros(
                    (_warm_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device
                )
                self.dp_comm.reduce_scatter_bf16(_rs_dp_in, output=_rs_dp_out)
                _rs_tp_out = torch.zeros(
                    (_warm_rows // self.tp_size, self.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self.tp_comm.reduce_scatter_bf16(_rs_dp_out, output=_rs_tp_out)
                self.tp_comm.all_gather_bf16(_rs_tp_out, output=_rs_dp_out)
                del _tp_loc, _tp_all, _dp_all, _rs_dp_in, _rs_dp_out, _rs_tp_out
            del _w_ar
            torch.npu.synchronize(self.device)
            torch.npu.empty_cache()

        # Optional CANN 9.2+ 16-Die MegaMoE (single-kernel Dispatch + W8A8 GMM1 +
        # Clipped SwiGLU + Quant + W8A8 GMM2 + Combine). Auto-enabled when
        # `cann_ops_transformer` loads cleanly on 16-Die DP+EP; set
        # XENGINE_ASCEND_MEGA_MOE=0 to disable.
        self._mega_moe_op: Any | None = None
        self._mega_moe_sym_buf: Any | None = None
        self._mega_moe_enabled: bool = False
        self._mega_w4a8_enabled: bool = False
        self._mega_mxfp4_enabled: bool = False
        self._gmm_mxfp4_enabled: bool = False
        self._mega_moe_max_tok_per_die: int = 0
        # Cap per-call MegaMoE tokens/die to 512: CANN 9.3 aclnnMegaMoe allocates >2 GiB
        # workspace (>INT32_MAX) and exceeds 128 MiB HCCL_BUFFSIZE at m_chunk >= 937 (DP>=4 l4k),
        # causing AIV MTE SMMU faults; larger eager prefills sub-batch cleanly in <=512 slices.
        self._mega_moe_call_chunk: int = 512
        self._cube_moe_enabled: bool = False
        self._cube_w4a8_enabled: bool = False
        self._cube_moe_max_slots: int = 128
        self._cube_x_pack_buf: torch.Tensor | None = None
        self._cube_x_ag_buf: torch.Tensor | None = None
        self._cube_slot_eid_buf: torch.Tensor | None = None
        self._cube_slot_cnt_buf: torch.Tensor | None = None
        self._cube_slot_tok_buf: torch.Tensor | None = None
        self._cube_slot_xsc_buf: torch.Tensor | None = None
        self._cube_tok_map_buf: torch.Tensor | None = None
        self._cube_num_act_buf: torch.Tensor | None = None
        self._cube_route_ws_buf: torch.Tensor | None = None
        self._cube_a13_zz_buf: torch.Tensor | None = None
        self._cube_c13_i32_buf: torch.Tensor | None = None
        self._cube_a2_zz_buf: torch.Tensor | None = None
        self._cube_a2_sc_buf: torch.Tensor | None = None
        self._cube_c2_i32_buf: torch.Tensor | None = None
        self._cube_y_all_buf: torch.Tensor | None = None
        self._cube_moe_out_buf: torch.Tensor | None = None
        self._cube_ep_comm: AscendHcclCollectives | None = None
        self._dspark_mega_moe_sym_buf: Any | None = None
        self._dspark_mega_moe_max_tok_per_die: int = 0
        self._mm_x_pad_buf: torch.Tensor | None = None
        self._mm_out_ag_buf: torch.Tensor | None = None
        self._mm_sh_red_buf: torch.Tensor | None = None
        self._mega_active_mask_npu: torch.Tensor | None = None
        self._h2d_mega_active_mask_cpu: list[torch.Tensor] | None = None
        self._last_mega_mask_key: tuple[int, int | None] | None = None
        _cube_ext = (
            ascend_ops.get_ascend_ops_extension() if self.ascend_cfg.enable_ascendc_ops else None
        )
        _want_mega_moe = (
            not self.ascend_cfg.no_aclnn
            and not self.ascend_cfg.enable_cube_moe
            and self.ascend_cfg.enable_mega_moe
            and self.moe_ep_size == self.world_size
            and self.world_size >= 8
            and self.hccl_group is not None
            and self.ascend_cfg.use_nz_weights
        )
        _mega_ops = ascend_ops.load_cann_mega_moe_ops() if _want_mega_moe else None
        _auto_cube_fallback = self.ascend_cfg.no_aclnn or (
            self.ascend_cfg.enable_mega_moe
            and _mega_ops is None
            and not self.ascend_cfg.enable_cube_moe
        )
        if (
            (self.ascend_cfg.enable_cube_moe or _auto_cube_fallback)
            and _cube_ext is not None
            and _cube_ext.has_cube_w8a8_moe()
            and self.moe_ep_size == self.world_size
            and self.world_size >= 8
            and (self.hccl_group is not None or self.comm._p2p_enabled)
            and (self.hidden_size % 256 == 0)
            and (self.moe_inter_size % 256 == 0)
        ):
            max_tok_per_die = max(128, (self._local_max_r + self.tp_size - 1) // self.tp_size)
            max_t_all = max_tok_per_die * self.world_size
            max_slots = self._cube_moe_max_slots
            self._cube_moe_enabled = True
            self._cube_w4a8_enabled = bool(
                (
                    self.ascend_cfg.enable_cube_w4a8_moe
                    or (_auto_cube_fallback and self.ascend_cfg.enable_mega_w4a8)
                )
                and _cube_ext.has_mix_w4a8_moe()
            )
            self._mega_moe_max_tok_per_die = max_tok_per_die
            pad_cap = max_tok_per_die * self.tp_size
            self._mm_x_pad_buf = torch.zeros(
                (pad_cap, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._mm_out_ag_buf = torch.empty(
                (pad_cap, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._mm_sh_red_buf = torch.empty(
                (self._local_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._cube_x_pack_buf = torch.empty(
                (max_tok_per_die, self.hidden_size + 64), dtype=torch.int8, device=self.device
            )
            self._cube_x_ag_buf = torch.empty(
                (max_t_all, self.hidden_size + 64), dtype=torch.int8, device=self.device
            )
            self._cube_slot_eid_buf = torch.empty((256,), dtype=torch.int32, device=self.device)
            self._cube_slot_cnt_buf = torch.empty(
                (max_slots,), dtype=torch.int32, device=self.device
            )
            self._cube_slot_tok_buf = torch.empty(
                (max_slots, 16), dtype=torch.int32, device=self.device
            )
            self._cube_slot_xsc_buf = torch.empty(
                (max_slots, 16), dtype=torch.float32, device=self.device
            )
            self._cube_tok_map_buf = torch.empty(
                (max_t_all, 8), dtype=torch.int32, device=self.device
            )
            self._cube_num_act_buf = torch.empty((8,), dtype=torch.int32, device=self.device)
            self._cube_route_ws_buf = torch.empty(
                (64 + 64 * 2048,), dtype=torch.int32, device=self.device
            )
            self._cube_a13_zz_buf = torch.empty(
                (max_slots, self.hidden_size // 32, 16, 32), dtype=torch.int8, device=self.device
            )
            self._cube_c13_i32_buf = torch.empty(
                (max_slots, 2 * self.moe_inter_size, 16), dtype=torch.int32, device=self.device
            )
            self._cube_a2_zz_buf = torch.empty(
                (max_slots, self.moe_inter_size // 32, 16, 32), dtype=torch.int8, device=self.device
            )
            self._cube_a2_sc_buf = torch.empty(
                (max_slots, 16), dtype=torch.float32, device=self.device
            )
            self._cube_c2_i32_buf = torch.empty(
                (max_slots, self.hidden_size, 16), dtype=torch.int32, device=self.device
            )
            self._cube_y_all_buf = torch.empty(
                (max_t_all, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._cube_moe_out_buf = torch.empty(
                (max_tok_per_die, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._cube_ep_comm = self.comm
            if (
                self.dspark_enabled
                and self.ascend_cfg.enable_mega_moe
                and not self.ascend_cfg.no_aclnn
            ):
                mm_ops = ascend_ops.load_cann_mega_moe_ops()
                if mm_ops is not None:
                    get_sym_buf, mega_moe_fn = mm_ops
                    try:
                        dspark_max_tok = max(32, (256 + self.tp_size - 1) // self.tp_size)
                        self._dspark_mega_moe_sym_buf = get_sym_buf(
                            self.hccl_group,
                            num_experts=self.dspark_n_experts,
                            num_max_tokens_per_rank=dspark_max_tok,
                            num_topk=self.dspark_top_k,
                            hidden=self.hidden_size,
                            intermediate_hidden=self.moe_inter_size,
                            dispatch_quant_mode=2,
                            dispatch_quant_out_dtype=258,
                        )
                        self._mega_moe_op = (
                            mega_moe_fn
                            if self.ascend_cfg.enable_mega_shared_fusion
                            else wrap_guarded_mega_moe(mega_moe_fn, soc_version="Ascend910")
                        )
                        self._dspark_mega_moe_max_tok_per_die = dspark_max_tok
                    except Exception:
                        self._dspark_mega_moe_sym_buf = None
                        self._dspark_mega_moe_max_tok_per_die = 0
        elif _mega_ops is not None:
            mm_ops = _mega_ops
            if mm_ops is not None:
                get_sym_buf, mega_moe_fn = mm_ops
                max_tok_per_die = max(128, (self._local_max_r + self.tp_size - 1) // self.tp_size)
                try:
                    mega_sym_max_tok = min(max_tok_per_die, self._mega_moe_call_chunk)
                    use_mxfp4_mm = ascend_ops.mega_moe_uses_mxfp4()
                    mm_quant_mode = 4 if use_mxfp4_mm else 2
                    mm_quant_dtype: Any = torch.float8_e4m3fn if use_mxfp4_mm else 258
                    self._mega_moe_sym_buf = get_sym_buf(
                        self.hccl_group,
                        num_experts=self.n_routed_experts,
                        num_max_tokens_per_rank=mega_sym_max_tok,
                        num_topk=self.num_experts_per_tok,
                        hidden=self.hidden_size,
                        intermediate_hidden=self.moe_inter_size,
                        dispatch_quant_mode=mm_quant_mode,
                        dispatch_quant_out_dtype=mm_quant_dtype,
                    )
                    self._mega_moe_op = (
                        mega_moe_fn
                        if self.ascend_cfg.enable_mega_shared_fusion
                        else wrap_guarded_mega_moe(mega_moe_fn, soc_version="Ascend910")
                    )
                    self._mega_moe_enabled = True
                    self._mega_mxfp4_enabled = use_mxfp4_mm
                    self._mega_w4a8_enabled = bool(
                        not use_mxfp4_mm
                        and self.ascend_cfg.enable_mega_w4a8
                        and hasattr(torch_npu, "npu_convert_weight_to_int4pack")
                    )
                    self._mega_moe_max_tok_per_die = max_tok_per_die
                    pad_cap = max_tok_per_die * self.tp_size
                    self._mm_x_pad_buf = torch.zeros(
                        (pad_cap, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._mm_out_ag_buf = torch.empty(
                        (pad_cap, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._mm_sh_red_buf = torch.empty(
                        (self._local_max_r, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._mega_active_mask_npu = torch.ones(
                        (max_tok_per_die,), dtype=torch.int8, device=self.device
                    )
                    self._h2d_mega_active_mask_cpu = [
                        torch.ones((max_tok_per_die,), dtype=torch.int8, pin_memory=True)
                        for _ in range(2)
                    ]
                    if self.dspark_enabled:
                        dspark_max_tok = max(32, (256 + self.tp_size - 1) // self.tp_size)
                        self._dspark_mega_moe_sym_buf = get_sym_buf(
                            self.hccl_group,
                            num_experts=self.dspark_n_experts,
                            num_max_tokens_per_rank=dspark_max_tok,
                            num_topk=self.dspark_top_k,
                            hidden=self.hidden_size,
                            intermediate_hidden=self.moe_inter_size,
                            dispatch_quant_mode=mm_quant_mode,
                            dispatch_quant_out_dtype=mm_quant_dtype,
                        )
                        self._dspark_mega_moe_max_tok_per_die = dspark_max_tok
                except Exception as exc:
                    if self.rank == 0:
                        print(
                            f"DeepSeekV41AscendStepRunner: MegaMoE init skipped ({exc!r}); "
                            "falling back to W8A8 GMM + AllReduce",
                            flush=True,
                        )
                    self._mega_moe_op = None
                    self._mega_moe_sym_buf = None
                    self._mega_moe_enabled = False
                    self._mega_mxfp4_enabled = False
                    self._dspark_mega_moe_sym_buf = None
                    self._dspark_mega_moe_max_tok_per_die = 0
        self._gmm_mxfp4_enabled = bool(
            not self._mega_moe_enabled
            and not self._cube_moe_enabled
            and not self.ascend_cfg.no_aclnn
            and self.ascend_cfg.enable_mxfp4_gmm
            and self.moe_ep_size >= 2
            and self.ascend_cfg.use_nz_weights
            and ascend_ops.mega_moe_uses_mxfp4()
        )
        self._mxfp8_dense_enabled: bool = bool(
            self.ascend_cfg.enable_mxfp8_dense
            and not self.ascend_cfg.no_aclnn
            and ascend_ops.mega_moe_uses_mxfp4()
        )
        from xengine_worker.ascend_config import is_mxfp8_triton_aligned
        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        self._ep8_sp_moe_enabled: bool = bool(
            self._gmm_mxfp4_enabled
            and self.ascend_cfg.enable_ep8_sp_moe
            and is_triton_mhc_available()
            and is_mxfp8_triton_aligned(self.hidden_size)
            and self.use_dp_attn
            and self.dp_size == 2
            and self.tp_size == 4
            and self.moe_ep_size == self.world_size
            and self.world_size == 8
            and (self.dp_rank * self.tp_size + self.tp_rank) == self.rank
            and (self.hidden_size % 1024) == 0
        )
        if self._ep8_sp_moe_enabled and self._mm_x_pad_buf is None:
            sp_pad_cap = max(2 * self._local_max_r, 512)
            self._mm_x_pad_buf = torch.zeros(
                (sp_pad_cap, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._mm_out_ag_buf = torch.empty(
                (sp_pad_cap, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        self._ep8_sp_packed_dp2_buf: torch.Tensor | None = None
        self._ep8_sp_rs_tp_buf: torch.Tensor | None = None
        if self._ep8_sp_moe_enabled:
            from xengine_worker.ascend_config import mxfp8_router_packed_bytes

            sp_dp2_rows = max(
                ((self._local_max_r + self.tp_size - 1) // self.tp_size) * self.dp_size,
                128,
            )
            max_sp_top_k = max(
                self.num_experts_per_tok,
                self.dspark_top_k,
                *(m.top_k for m in self.mtp_layers),
            )
            sp_packed_cols = mxfp8_router_packed_bytes(self.hidden_size, max_sp_top_k)
            self._ep8_sp_packed_dp2_buf = torch.zeros(
                (sp_dp2_rows, sp_packed_cols),
                dtype=torch.int8,
                device=self.device,
            )
            self._ep8_sp_rs_tp_buf = torch.zeros(
                (sp_dp2_rows, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )

        # Precompute YaRN RoPE tables
        rope_cfg = tcfg.get("rope_scaling") or {}
        swa_cs_np = _precompute_cos_sin_np(
            self.rope_dim,
            self.max_model_len + 32,
            original_seq_len=0,
            base=float(tcfg.get("rope_theta", 10000.0)),
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        comp_cs_np = _precompute_cos_sin_np(
            self.rope_dim,
            self.max_model_len + 32,
            original_seq_len=int(rope_cfg.get("original_max_position_embeddings", 65536)),
            base=float(tcfg.get("compress_rope_theta", 160000.0)),
            factor=float(rope_cfg.get("factor", 16.0)),
            beta_fast=int(rope_cfg.get("beta_fast", 32)),
            beta_slow=int(rope_cfg.get("beta_slow", 1)),
        )
        self.swa_cos_sin_npu = torch.from_numpy(swa_cs_np).to(self.device)
        self.comp_cos_sin_npu = torch.from_numpy(comp_cs_np).to(self.device)
        # Pre-expanded interleaved [max_pos, 64] BF16 cos/sin tables for CANN npu_rotary_mul
        # (`rows >= 48`, 2-3x faster than custom Ascend C RoPE at B=32..64).
        self.swa_cos_interleave_npu = (
            torch.stack((self.swa_cos_sin_npu[:, 0::2], self.swa_cos_sin_npu[:, 0::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.swa_sin_interleave_npu = (
            torch.stack((self.swa_cos_sin_npu[:, 1::2], self.swa_cos_sin_npu[:, 1::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.comp_cos_interleave_npu = (
            torch.stack((self.comp_cos_sin_npu[:, 0::2], self.comp_cos_sin_npu[:, 0::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.comp_sin_interleave_npu = (
            torch.stack((self.comp_cos_sin_npu[:, 1::2], self.comp_cos_sin_npu[:, 1::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )

        # Load real safetensors weights or explicit synthetic benchmark weights
        self.vision_cfg: DeepSeekV41VisionConfig | None = (
            None
            if self.runtime_config.disable_vision
            else DeepSeekV41VisionConfig.from_model_dir(self.model_dir)
        )
        self.image_token_id: int = (
            self.vision_cfg.image_token_id if self.vision_cfg is not None else -1
        )
        self.is_synthetic_weights: bool = False
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            self._load_safetensors_weights(idx_path)
        elif self.ascend_cfg.allow_synthetic_weights:
            self.is_synthetic_weights = True
            self._init_synthetic_weights()
        else:
            raise FileNotFoundError(
                f"model.safetensors.index.json not found in {self.model_dir} "
                "(set XENGINE_ASCEND_ALLOW_SYNTHETIC_WEIGHTS=1 only for explicit synthetic tests)"
            )

        self.vision_tower: DeepSeekV41VisionTower | None = (
            DeepSeekV41VisionTower.load_from_model_dir(
                self.model_dir,
                self.vision_cfg,
                device=self.device,
                dtype=torch.bfloat16,
            )
            if (self.vision_cfg is not None and not self.is_synthetic_weights)
            else None
        )
        self._slot_mm_states: dict[int, SlotMultimodalState] = {}
        self._slot_mm_fresh: set[int] = set()

        gc.collect()
        torch.npu.empty_cache()

        self._allocate_kv_and_workspaces()
        if self.dspark_enabled and self.mtp_layers:
            self.dspark_drafter = DeepSeekV41AscendDSparkDrafter(self)

        # Capture full-40-layer NPUGraphs for decode buckets (tiered by context length for real weights!)
        self.decode_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.decode_graphs_by_tier: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.verify_graphs_by_tier: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.verify_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.prefill_graphs_by_spec: dict[tuple[int, int, int], torch.npu.NPUGraph] = {}
        self._captured_prefill_specs: tuple[tuple[int, int, int], ...] = ()
        self.mixed_graphs_by_spec: dict[tuple[int, int, int, int], torch.npu.NPUGraph] = {}
        self._captured_mixed_specs: tuple[tuple[int, int, int, int], ...] = ()
        self.decode_graph_tiers: tuple[int, ...] = ()
        self._npugraph_in_flight: bool = False
        if self._kv_fp8_enabled and self.has_mla_compressor:
            self._warmup_fp8_sfa_kernels()
        self._warmup_per_row_kv_gather_kernels()
        if self.ascend_cfg.enable_npugraph and not self._has_cpu_engram:
            self._capture_decode_graphs()

        self._penalty_state: SlotPenaltyState | None = None
        self.start_events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        self._mm_start_event = torch.npu.Event(enable_timing=True)
        self._mm_end_event = torch.npu.Event(enable_timing=True)
        self._obs_path: Path | None = (
            Path(self.ascend_cfg.observe_path)
            if self.rank == 0 and self.ascend_cfg.observe_path
            else None
        )
        self._obs_steps: int = 0
        self._obs_counts: dict[str, int] = {}
        self._obs_us_sum: dict[str, int] = {}
        self._obs_spec_draft_tokens: int = 0
        self._obs_spec_accepted_tokens: int = 0
        self._obs_spec_verify_steps: int = 0

        torch.npu.synchronize(self.device)
        if self.world_size > 1 and self.hccl_group is not None:
            dist.barrier(group=self.hccl_group)
        if self.rank == 0:
            free_b, tot_b = torch.npu.mem_get_info(self.device)
            n_dec = len(self.decode_graphs) + len(self.decode_graphs_by_tier)
            n_ver = len(self.verify_graphs_by_tier)
            print(
                f"DeepSeekV41AscendStepRunner ready in {time.monotonic() - t0:.2f}s "
                f"(world={self.world_size}, tp={self.tp_size}, ep={self.ep_size}, "
                f"dp_attn={int(self.use_dp_attn)}, hccl={self.ascend_cfg.hccl_op_expansion_mode}, "
                f"dspark={int(self.dspark_enabled)}, "
                f"layers={self.num_layers}, ascendc={ascend_ops.is_ascendc_available()}, "
                f"megamoe={int(self._mega_moe_enabled)}, "
                f"megaw4a8={int(self._mega_w4a8_enabled)}, "
                f"megamxfp4={int(self._mega_mxfp4_enabled)}, "
                f"gmmmxfp4={int(self._gmm_mxfp4_enabled)}, "
                f"ep8sp={int(self._ep8_sp_moe_enabled)}, "
                f"cubemoe={int(self._cube_moe_enabled)}, "
                f"mixmla={int(self._mix_mla_enabled)}, "
                f"mixsparse={int(self._mix_sparse_prefill_enabled)}, "
                f"idxtopk={int(self._indexer_topk_enabled)}, "
                f"dram_kv={self.runtime_config.dram_kv_blocks}, "
                f"flash_hot={self.flash_offload.hot_hbm_pages if self.flash_offload is not None else 0}, "
                f"npugraph={n_dec + n_ver} [dec={n_dec}, ver={n_ver}], "
                f"tiers={','.join(str(t) for t in self.decode_graph_tiers) or 'none'}, "
                f"buckets={','.join(str(b) for b in getattr(self, '_captured_buckets', ())) or 'none'}, "
                f"v_buckets={','.join(str(b) for b in getattr(self, '_captured_verify_buckets', ())) or 'none'}, "
                f"vision={int(self.vision_tower is not None)}, "
                f"kv_fp8={int(self._kv_fp8_enabled)}, "
                f"synthetic={self.is_synthetic_weights}, "
                f"HBM free={free_b / (1024**3):.2f}/{tot_b / (1024**3):.2f} GiB)",
                flush=True,
            )

    def _init_synthetic_weights(self) -> None:
        """Explicit synthetic BF16/MXFP4 weight initialization for architecture benchmarking."""
        gen = torch.Generator(device="cpu")
        gen.manual_seed(2026 + self.rank)
        nz = self.ascend_cfg.use_nz_weights and not self.ascend_cfg.no_aclnn

        def _randn_bf16(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
            return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
                dtype=torch.bfloat16, device=self.device
            )

        self.embed_weight = _randn_bf16((self.vocab_size, self.hidden_size))
        self.final_norm_weight = torch.ones(
            self.hidden_size, dtype=torch.bfloat16, device=self.device
        )
        _lm_nd = _randn_bf16((self.vocab_per_rank, self.hidden_size))
        self.lm_head_weight = ascend_ops.cast_weight_nz(_lm_nd, enable=nz)
        self.dspark_lm_head_i8: torch.Tensor | None = None
        self.dspark_lm_head_i8_scale: torch.Tensor | None = None
        self.dspark_lm_head_mxfp8: torch.Tensor | None = None
        self.dspark_lm_head_mxfp8_sf: torch.Tensor | None = None
        if (
            self.dspark_enabled
            and self._mxfp8_dense_enabled
            and (self.hidden_size % 64) == 0
            and (self.vocab_per_rank % 32) == 0
        ):
            (
                self.dspark_lm_head_mxfp8,
                self.dspark_lm_head_mxfp8_sf,
            ) = ascend_ops.pack_mxfp8_dense_weight(_lm_nd)
        del _lm_nd

        # Keep MXFP4 packed experts in HBM so 40 layers fit easily in 64 GiB per die even at world_size=1
        self.layers: list[_AscendLayerWeights] = []
        o_lora_local = self.o_lora_rank
        local_q_dim = self.local_heads * self.head_dim
        shared_inter = max(self.inter_per_rank, 128)
        for lid in range(self.num_layers):
            hc_base = torch.zeros(24, dtype=torch.float32, device=self.device)
            hc_base[8:24] = torch.eye(4, dtype=torch.float32, device=self.device).reshape(-1)
            hc_scale = torch.full((3,), 0.01, dtype=torch.float32, device=self.device)

            w13_p = torch.randint(
                0,
                256,
                (self.n_routed_experts, 2 * self.inter_per_rank, self.hidden_size // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            w13_s = torch.full(
                (self.n_routed_experts, 2 * self.inter_per_rank, self.hidden_size // 32),
                122,
                dtype=torch.uint8,
                device=self.device,
            )
            w2_p = torch.randint(
                0,
                256,
                (self.n_routed_experts, self.hidden_size, self.inter_per_rank // 2),
                dtype=torch.uint8,
                device=self.device,
            )
            w2_s = torch.full(
                (self.n_routed_experts, self.hidden_size, self.inter_per_rank // 32),
                122,
                dtype=torch.uint8,
                device=self.device,
            )
            w13_mxfp4_nz: torch.Tensor | None = None
            w13_mxfp4_sf: torch.Tensor | None = None
            w2_mxfp4_nz: torch.Tensor | None = None
            w2_mxfp4_sf: torch.Tensor | None = None
            if self._gmm_mxfp4_enabled:
                ep_per_rank = max(self.n_routed_experts // max(self.moe_ep_size, 1), 1)
                ep_lo = (self.moe_ep_rank * ep_per_rank) if self.moe_ep_size >= 2 else 0
                ep_hi = min(ep_lo + ep_per_rank, self.n_routed_experts)
                w13_mxfp4_nz, w13_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                    w13_p[ep_lo:ep_hi], w13_s[ep_lo:ep_hi]
                )
                w2_mxfp4_nz, w2_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                    w2_p[ep_lo:ep_hi], w2_s[ep_lo:ep_hi]
                )

            self.layers.append(
                _AscendLayerWeights(
                    layer_id=lid,
                    arena_swa_layer_idx=lid,
                    compress_ratio=self.compress_ratios[lid],
                    kv_src_idx=-1,
                    attn_norm_weight=torch.ones(
                        self.hidden_size, dtype=torch.bfloat16, device=self.device
                    ),
                    ffn_norm_weight=torch.ones(
                        self.hidden_size, dtype=torch.bfloat16, device=self.device
                    ),
                    hc_attn_fn_f32=(
                        torch.randn(
                            (24, self.hc_mult * self.hidden_size),
                            generator=gen,
                            dtype=torch.float32,
                        )
                        * 0.01
                    ).to(self.device),
                    hc_attn_base_f32=hc_base.clone(),
                    hc_attn_scale_f32=hc_scale.clone(),
                    hc_ffn_fn_f32=(
                        torch.randn(
                            (24, self.hc_mult * self.hidden_size),
                            generator=gen,
                            dtype=torch.float32,
                        )
                        * 0.01
                    ).to(self.device),
                    hc_ffn_base_f32=hc_base.clone(),
                    hc_ffn_scale_f32=hc_scale.clone(),
                    attn_sink_f32=torch.zeros(
                        self.local_heads, dtype=torch.float32, device=self.device
                    ),
                    wq_a_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((self.q_lora_rank, self.hidden_size)), enable=nz
                    ),
                    q_norm_weight=torch.ones(
                        self.q_lora_rank, dtype=torch.bfloat16, device=self.device
                    ),
                    wq_b_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((local_q_dim, self.q_lora_rank)), enable=nz
                    ),
                    wkv_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((self.head_dim, self.hidden_size)), enable=nz
                    ),
                    kv_norm_weight=torch.ones(
                        self.head_dim, dtype=torch.bfloat16, device=self.device
                    ),
                    wo_a_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((o_lora_local, local_q_dim)), enable=nz
                    ),
                    wo_b_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((self.hidden_size, o_lora_local)), enable=nz
                    ),
                    gate_weight_f32=(
                        torch.randn(
                            (self.n_routed_experts, self.hidden_size),
                            generator=gen,
                            dtype=torch.float32,
                        )
                        * 0.01
                    ).to(self.device),
                    gate_bias_f32=torch.zeros(
                        self.n_routed_experts, dtype=torch.float32, device=self.device
                    ),
                    shared_w13_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((2 * shared_inter, self.hidden_size)), enable=nz
                    ),
                    shared_w2_bf16=ascend_ops.cast_weight_nz(
                        _randn_bf16((self.hidden_size, shared_inter)), enable=nz
                    ),
                    shared_w13_sp_bf16=(
                        ascend_ops.cast_weight_nz(
                            _randn_bf16((self.hidden_size, 2 * self.moe_inter_size)),
                            enable=nz,
                        )
                        if self._ep8_sp_moe_enabled
                        else None
                    ),
                    shared_w2_sp_bf16=(
                        ascend_ops.cast_weight_nz(
                            _randn_bf16((self.moe_inter_size, self.hidden_size)),
                            enable=nz,
                        )
                        if self._ep8_sp_moe_enabled
                        else None
                    ),
                    experts_w13_bf16=None,
                    experts_w2_bf16=None,
                    experts_w13_packed=w13_p,
                    experts_w13_scale=w13_s,
                    experts_w2_packed=w2_p,
                    experts_w2_scale=w2_s,
                    experts_w13_mxfp4_nz=w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=w2_mxfp4_sf,
                    top_k=self.num_experts_per_tok,
                )
            )

    def _load_safetensors_weights(self, idx_path: Path) -> None:
        """Load real DeepSeek-V4.1-Flash safetensors weights onto this NPU rank."""
        from safetensors import safe_open

        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        r = self.tp_rank
        vpr = self.vocab_per_rank
        ipr = self.inter_per_rank
        local_q_dim = self.local_heads * self.head_dim
        nz = self.ascend_cfg.use_nz_weights and not self.ascend_cfg.no_aclnn

        shards: dict[str, Any] = {}

        def _get_tensor(
            key: str,
            *,
            row_slice: tuple[int, int] | None = None,
            col_slice: tuple[int, int] | None = None,
        ) -> torch.Tensor:
            sh = weight_map[key]
            f = shards.get(sh)
            if f is None:
                f = safe_open(str(self.model_dir / sh), framework="pt", device="cpu")
                shards[sh] = f
            sl = f.get_slice(key)
            if row_slice is not None:
                return sl[row_slice[0] : row_slice[1]]
            if col_slice is not None:
                return sl[:, col_slice[0] : col_slice[1]]
            return f.get_tensor(key)

        def _load_linear_bf16(
            base_key: str,
            *,
            row_slice: tuple[int, int] | None = None,
            col_slice: tuple[int, int] | None = None,
            full_rows: int = 0,
            full_cols: int = 0,
            pre_transpose: bool = False,
            use_nz: bool | None = None,
        ) -> torch.Tensor:
            w_key = f"{base_key}.weight"
            w_sh = weight_map[w_key]
            wf = shards.get(w_sh)
            if wf is None:
                wf = safe_open(str(self.model_dir / w_sh), framework="pt", device="cpu")
                shards[w_sh] = wf
            w_sl = wf.get_slice(w_key)
            w_full_shape = tuple(int(d) for d in w_sl.get_shape())
            eff_full_rows = full_rows if full_rows > 0 else w_full_shape[0]
            eff_full_cols = full_cols if full_cols > 0 else w_full_shape[1]
            if row_slice is not None:
                w = w_sl[row_slice[0] : row_slice[1]]
            elif col_slice is not None:
                w = w_sl[:, col_slice[0] : col_slice[1]]
            else:
                w = wf.get_tensor(w_key)

            scale_key = f"{base_key}.scale"
            if scale_key in weight_map:
                sh = weight_map[scale_key]
                f = shards.get(sh)
                if f is None:
                    f = safe_open(str(self.model_dir / sh), framework="pt", device="cpu")
                    shards[sh] = f
                sc_sl = f.get_slice(scale_key)
                if row_slice is not None:
                    sc = _slice_fp8_scale_safetensor(
                        sc_sl,
                        key=scale_key,
                        kind="scale_row_slice",
                        lo=row_slice[0],
                        hi=row_slice[1],
                        full_out_features=eff_full_rows,
                        full_in_features=eff_full_cols,
                    )
                elif col_slice is not None:
                    sc = _slice_fp8_scale_safetensor(
                        sc_sl,
                        key=scale_key,
                        kind="scale_col_slice",
                        lo=col_slice[0],
                        hi=col_slice[1],
                        full_out_features=eff_full_rows,
                        full_in_features=eff_full_cols,
                    )
                else:
                    sc = f.get_tensor(scale_key)
                w = _dequant_fp8_float_tensors(
                    w.float(),
                    sc.float(),
                    out_f=int(w.shape[0]),
                    in_f=int(w.shape[1]),
                    output_dtype=torch.bfloat16,
                    name=base_key,
                )
            else:
                w = w.to(torch.bfloat16)
            w_dev = w.to(self.device)
            if pre_transpose:
                w_dev = w_dev.t().contiguous()
            eff_nz = nz if use_nz is None else use_nz
            return ascend_ops.cast_weight_nz(w_dev, enable=eff_nz)

        try:
            self.embed_weight = _get_tensor("embed.weight").to(torch.bfloat16).to(self.device)
            self.final_norm_weight = _get_tensor("norm.weight").to(torch.bfloat16).to(self.device)
            # Keep target backbone LM head in exact BF16 ND (Split-K Cube, lossless target logits);
            # quantize a separate W8A8 NZ copy solely for DSpark draft base logits (verified by
            # exact target, zero target quality impact).
            self.lm_head_weight = (
                _get_tensor("head.weight", row_slice=(r * vpr, (r + 1) * vpr))
                .to(torch.bfloat16)
                .contiguous()
                .to(self.device)
            )
            self.dspark_lm_head_i8 = None
            self.dspark_lm_head_i8_scale = None
            self.dspark_lm_head_mxfp8 = None
            self.dspark_lm_head_mxfp8_sf = None
            if (
                self.dspark_enabled
                and self._mxfp8_dense_enabled
                and (self.hidden_size % 64) == 0
                and (vpr % 32) == 0
            ):
                (
                    self.dspark_lm_head_mxfp8,
                    self.dspark_lm_head_mxfp8_sf,
                ) = ascend_ops.pack_mxfp8_dense_weight(self.lm_head_weight)
            elif (
                self.dspark_enabled
                and (self._mega_moe_enabled or self._cube_moe_enabled)
                and (self.hidden_size % 64) == 0
                and (vpr % 32) == 0
            ):
                lm_f = self.lm_head_weight.float()
                sc_lm = lm_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                q_lm = torch.round(lm_f / sc_lm).clamp(-127.0, 127.0).to(torch.int8).contiguous()
                self.dspark_lm_head_i8 = ascend_ops.cast_weight_nz(q_lm, enable=nz).t()
                self.dspark_lm_head_i8_scale = sc_lm.squeeze(-1).to(torch.bfloat16).contiguous()
                del lm_f, sc_lm, q_lm

            full_q_dim = self.num_heads * self.head_dim
            full_o_lora = self.o_groups * self.o_lora_rank
            o_group_dim = (self.num_heads // self.o_groups) * self.head_dim
            kv_src_map = {lid: i for i, lid in enumerate(self.kv_source_layers)}
            comp_idx_map: dict[int, int] = {}
            cr2_counter = 0
            for lid in self.kv_source_layers:
                if self.compress_ratios[lid] > 1:
                    comp_idx_map[lid] = cr2_counter
                    cr2_counter += 1
                else:
                    comp_idx_map[lid] = -1

            if self.engram_layer_ids and (self.model_dir / "tokenizer.json").is_file():
                (
                    tok_map_np,
                    mult_np,
                    primes_np,
                    offsets_np,
                    self.engram_pad_comp_id,
                ) = _build_engram_tables(
                    self.model_dir,
                    layer_ids=self.engram_layer_ids,
                    max_ngram_size=self.engram_max_ngram,
                    engram_vocab_size=self.engram_vocab_size,
                    n_heads=self.engram_n_heads,
                    pad_token_id=self.engram_pad_id,
                    expected_compressed_vocab=self.engram_compressed_vocab,
                )
                self.engram_token_map_cpu = torch.from_numpy(tok_map_np)
                if 0 <= self.image_token_id < self.engram_token_map_cpu.shape[0]:
                    self.engram_token_map_cpu[self.image_token_id] = -1
                self.engram_mult_cpu = torch.from_numpy(mult_np)
                self.engram_primes_cpu = torch.from_numpy(primes_np)
                self.engram_offsets_cpu = torch.from_numpy(offsets_np)
                self.engram_token_map_npu = self.engram_token_map_cpu.to(self.device)
                self.engram_mult_npu = self.engram_mult_cpu.to(self.device)
                self.engram_primes_npu = self.engram_primes_cpu.to(self.device)
                self.engram_offsets_npu = self.engram_offsets_cpu.to(self.device)

            ext_load = (
                ascend_ops.get_ascend_ops_extension()
                if self.ascend_cfg.enable_ascendc_ops
                else None
            )
            # Enable zero-dynQ W8A8 wq_b / wo_a where CANN 9.3 W8A8 GEMMs + fused AIV quant
            # beat BF16 NZ end-to-end: on bandwidth-bound 40-AIV 9362 (TP <= 4) W8A8 wins and
            # frees ~1.07 GiB/die HBM, while on full-clock 24-AIC/48-AIV 9392 (192 MB L2) BF16 NZ
            # beats W8A8 across rows=5..1024 (-0.5..1.15 ms/step on verify). Override via
            # XENGINE_ASCEND_W8A8_ATTN=1/0.
            _aiv_cores_load = (
                ascend_ops.get_npu_vector_core_num() if self.device.type == "npu" else 0
            )
            _allow_w8a8_attn = resolve_w8a8_attn_enabled(
                self.ascend_cfg.w8a8_attn, aiv_cores=_aiv_cores_load
            )
            can_w8a8_wq_b = (
                _allow_w8a8_attn
                and (self._mega_moe_enabled or self._cube_moe_enabled)
                and ext_load is not None
                and ext_load.has_qkv_norm_rope_scatter_v2()
                and local_q_dim >= 8192
                and (self.q_lora_rank % 64) == 0
                and self.q_lora_rank <= 2048
                and self.head_dim == 512
            )
            can_w8a8_wo_a = (
                _allow_w8a8_attn
                and (self._mega_moe_enabled or self._cube_moe_enabled)
                and ext_load is not None
                and ext_load.has_mla_sink_inv_rope_quant()
                and ext_load.has_inv_rope_quant()
                and self.tp_size < self.o_groups
                and self.local_heads <= 16
                and (self.local_heads % 8) == 0
                and (self.local_heads // (self.o_groups // self.tp_size)) == 8
                and self.head_dim == 512
            )
            can_w8a8_wq_kv_base = (
                (self._mega_moe_enabled or self._cube_moe_enabled)
                and self.tp_size > 1
                and self._mm_x_pad_buf is not None
                and self._mm_out_ag_buf is not None
                and self.ascend_cfg.enable_ascendc_ops
                and self.tp_comm.has_p2p_qx_sx
                and self.hidden_size <= 5120
                and (self.hidden_size % 64) == 0
            )
            self.layers = []
            for lid in range(self.num_layers):
                p = f"layers.{lid}"
                cr = self.compress_ratios[lid]
                cur_kv_src = -1
                if cr > 0:
                    for src_i, src_lid in enumerate(self.kv_source_layers):
                        if src_lid <= lid and self.compress_ratios[src_lid] == cr:
                            cur_kv_src = src_i

                comp_w: _AscendCompressorWeights | None = None
                if lid in kv_src_map and f"{p}.attn.compressor.wkv.weight" in weight_map:
                    cn = (
                        _get_tensor(f"{p}.attn.compressor.norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device)
                    )
                    wboth_t: torch.Tensor | None = None
                    if cr > 1:
                        cwkv = (
                            _get_tensor(f"{p}.attn.compressor.wkv.weight")
                            .to(torch.bfloat16)
                            .to(self.device)
                        )
                        cwgate = (
                            _get_tensor(f"{p}.attn.compressor.wgate.weight")
                            .to(torch.bfloat16)
                            .to(self.device)
                        )
                        wboth_cat = torch.cat((cwkv.t(), cwgate.t()), dim=1)
                        if cwgate.shape[0] == 1:
                            wboth_cat = F.pad(wboth_cat, (0, 15))
                        wboth_t = ascend_ops.cast_weight_nz(
                            wboth_cat.contiguous(),
                            enable=nz,
                        )
                    else:
                        cwkv = ascend_ops.cast_weight_nz(
                            _get_tensor(f"{p}.attn.compressor.wkv.weight")
                            .to(torch.bfloat16)
                            .to(self.device),
                            enable=nz,
                        )
                        cwgate = None
                    comp_w = _AscendCompressorWeights(
                        compress_ratio=cr,
                        comp_idx=comp_idx_map[lid],
                        norm_weight=cn,
                        wkv_weight=cwkv,
                        wgate_weight=cwgate,
                        wboth_bf16_t=wboth_t,
                    )

                idx_w: _AscendIndexerWeights | None = None
                if (
                    lid in self.index_source_layers
                    and f"{p}.attn.indexer.wq_b.weight" in weight_map
                ):
                    owns_k = lid in kv_src_map
                    idx_q_local = self.index_local_heads * self.index_head_dim
                    idx_q_full = self.index_n_heads * self.index_head_dim
                    iwq = _load_linear_bf16(
                        f"{p}.attn.indexer.wq_b",
                        row_slice=(r * idx_q_local, (r + 1) * idx_q_local),
                        full_rows=idx_q_full,
                        full_cols=self.q_lora_rank,
                        use_nz=not self._mxfp8_dense_enabled,
                    )
                    iwq_mxfp8: torch.Tensor | None = None
                    iwq_mxfp8_sf: torch.Tensor | None = None
                    if self._mxfp8_dense_enabled and (self.q_lora_rank % 64) == 0:
                        iwq_mxfp8, iwq_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(iwq)
                        iwq = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    iwp = ascend_ops.cast_weight_nz(
                        _get_tensor(
                            f"{p}.attn.indexer.weights_proj.weight",
                            row_slice=(
                                r * self.index_local_heads,
                                (r + 1) * self.index_local_heads,
                            ),
                        )
                        .to(torch.bfloat16)
                        .to(self.device),
                        enable=nz,
                    )
                    iwk = (
                        ascend_ops.cast_weight_nz(
                            _get_tensor(f"{p}.attn.indexer.wk.weight")
                            .to(torch.bfloat16)
                            .t()
                            .contiguous()
                            .to(self.device),
                            enable=nz,
                        )
                        if owns_k
                        else None
                    )
                    ikn = (
                        _get_tensor(f"{p}.attn.indexer.k_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device)
                        if owns_k
                        else None
                    )
                    idx_w = _AscendIndexerWeights(
                        owns_k=owns_k,
                        kv_src_idx=cur_kv_src,
                        compress_ratio=cr,
                        is_candidate_source=(lid == self.candidate_source_layer),
                        uses_candidates=(0 <= self.candidate_source_layer < lid),
                        wq_b_bf16=iwq,
                        weights_proj_bf16=iwp,
                        wk_bf16=iwk,
                        k_norm_weight=ikn,
                        wq_b_mxfp8=iwq_mxfp8,
                        wq_b_mxfp8_sf=iwq_mxfp8_sf,
                    )

                eng_w: _AscendEngramWeights | None = None
                if (
                    lid in self.engram_layer_ids
                    and f"{p}.engram.embed.weight" in weight_map
                    and self.engram_token_map_npu is not None
                ):
                    eh_idx = self.engram_layer_ids.index(lid)
                    tot_rows = self.engram_num_embeddings[eh_idx]
                    part_rows = (tot_rows + self.world_size - 1) // self.world_size
                    lo_e = self.rank * part_rows
                    hi_e = min(tot_rows, lo_e + part_rows)
                    ew_u8 = (
                        _get_tensor(f"{p}.engram.embed.weight", row_slice=(lo_e, hi_e))
                        .view(torch.uint8)
                        .contiguous()
                    )
                    es_u8 = (
                        _get_tensor(f"{p}.engram.embed.scale", row_slice=(lo_e, hi_e))
                        .view(torch.uint8)
                        .contiguous()
                    )
                    # At 16-die TP8xEP2, 1/16 Engram (~12.3 GiB/die) + 192 experts (~17 GiB/die)
                    # fits 100% in 64 GiB HBM. At 8-die Ascend 950PR (80 GiB HBM) with native
                    # MXFP4 MoE (~24 GiB routed MoE vs ~45 GiB W8A8), 1/8 Engram (~48M rows/table,
                    # ~23.6 GiB total/die) also fits in HBM and unlocks full 40-layer NPUGraph!
                    max_hbm_engram_rows = (
                        0
                        if self.ascend_cfg.enable_engram_cpu_offload
                        else (
                            60_000_000
                            if (
                                self.world_size >= 8
                                and (self._mega_mxfp4_enabled or self._gmm_mxfp4_enabled)
                            )
                            else (30_000_000 if self.world_size >= 16 else 10_000_000)
                        )
                    )
                    if (hi_e - lo_e) <= max_hbm_engram_rows:
                        ew_u8 = ew_u8.to(self.device)
                        es_u8 = es_u8.to(self.device)
                    qw = _get_tensor(f"{p}.engram.q_weight").to(torch.float32).to(self.device)
                    kw = _get_tensor(f"{p}.engram.k_weight").to(torch.float32).to(self.device)
                    ewkv = _load_linear_bf16(f"{p}.engram.wkv")
                    eng_w = _AscendEngramWeights(
                        layer_hash_idx=eh_idx,
                        vocab_start_idx=lo_e,
                        vocab_end_idx=hi_e,
                        embed_weight_u8=ew_u8,
                        embed_scale_u8=es_u8,
                        qk_prod_f32=(qw * kw).contiguous(),
                        wkv_bf16=ewkv,
                    )
                exp_ipr = self.expert_inter_size
                full_ep_experts = self.moe_ep_size == self.world_size and self.moe_ep_size > 1
                w13_p = torch.zeros(
                    (self.local_num_experts, 2 * exp_ipr, self.hidden_size // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                w13_s = torch.zeros(
                    (self.local_num_experts, 2 * exp_ipr, self.hidden_size // 32),
                    dtype=torch.uint8,
                    device=self.device,
                )
                w2_p = torch.zeros(
                    (self.local_num_experts, self.hidden_size, exp_ipr // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                w2_s = torch.zeros(
                    (self.local_num_experts, self.hidden_size, exp_ipr // 32),
                    dtype=torch.uint8,
                    device=self.device,
                )
                exp_row_sl = None if full_ep_experts else (r * exp_ipr, (r + 1) * exp_ipr)
                exp_w2_col_sl = (
                    None if full_ep_experts else (r * (exp_ipr // 2), (r + 1) * (exp_ipr // 2))
                )
                exp_w2s_col_sl = (
                    None if full_ep_experts else (r * (exp_ipr // 32), (r + 1) * (exp_ipr // 32))
                )
                for local_eid in range(self.local_num_experts):
                    global_eid = self.expert_start_id + local_eid
                    ep = f"{p}.ffn.experts.{global_eid}"
                    if f"{ep}.w1.weight" in weight_map:
                        w1_p = _get_tensor(f"{ep}.w1.weight", row_slice=exp_row_sl)
                        w3_p = _get_tensor(f"{ep}.w3.weight", row_slice=exp_row_sl)
                        w13_p[local_eid, :exp_ipr].copy_(w1_p.view(torch.uint8).to(self.device))
                        w13_p[local_eid, exp_ipr:].copy_(w3_p.view(torch.uint8).to(self.device))
                        if f"{ep}.w1.scale" in weight_map:
                            w1_s = _get_tensor(f"{ep}.w1.scale", row_slice=exp_row_sl)
                            w3_s = _get_tensor(f"{ep}.w3.scale", row_slice=exp_row_sl)
                            w13_s[local_eid, :exp_ipr].copy_(w1_s.view(torch.uint8).to(self.device))
                            w13_s[local_eid, exp_ipr:].copy_(w3_s.view(torch.uint8).to(self.device))
                        w2_t = _get_tensor(f"{ep}.w2.weight", col_slice=exp_w2_col_sl)
                        w2_p[local_eid].copy_(w2_t.view(torch.uint8).to(self.device))
                        if f"{ep}.w2.scale" in weight_map:
                            w2_st = _get_tensor(f"{ep}.w2.scale", col_slice=exp_w2s_col_sl)
                            w2_s[local_eid].copy_(w2_st.view(torch.uint8).to(self.device))

                # On 16-die (TP=8 Attn + EP=16 MoE), convert 24 full local MXFP4 experts to
                # per-channel W8A16 int8 (cos_sim >= 0.99993 vs MXFP4) so runtime executes on
                # native CANN Cube npu_grouped_matmul (~52.9ms/40L at B=64, 100% NPUGraph-safe!).
                w13_i8: torch.Tensor | None = None
                w13_i8_sc: torch.Tensor | None = None
                w13_i8_sc_f32: torch.Tensor | None = None
                w13_i8_off: torch.Tensor | None = None
                w2_i8: torch.Tensor | None = None
                w2_i8_sc: torch.Tensor | None = None
                w2_i8_off: torch.Tensor | None = None
                w13_mxfp4_nz: torch.Tensor | None = None
                w13_mxfp4_sf: torch.Tensor | None = None
                w2_mxfp4_nz: torch.Tensor | None = None
                w2_mxfp4_sf: torch.Tensor | None = None
                mm_w13_list: list[torch.Tensor] | None = None
                mm_w2_list: list[torch.Tensor] | None = None
                mm_w13_sc_i64: list[torch.Tensor] | None = None
                mm_w2_sc_i64: list[torch.Tensor] | None = None
                mm_b13_list: list[torch.Tensor] | None = None
                mm_b2_list: list[torch.Tensor] | None = None
                cube_w13_nz: torch.Tensor | None = None
                cube_w2_nz: torch.Tensor | None = None
                cube_w13_sc_f32: torch.Tensor | None = None
                cube_w2_sc_f32: torch.Tensor | None = None
                keep_w13_p: torch.Tensor | None = w13_p
                keep_w13_s: torch.Tensor | None = w13_s
                keep_w2_p: torch.Tensor | None = w2_p
                keep_w2_s: torch.Tensor | None = w2_s
                if self.moe_ep_size >= 2 and self._mega_mxfp4_enabled:
                    n_loc = self.local_num_experts
                    mm_w13_list = []
                    mm_w2_list = []
                    mm_w13_sc_i64 = []
                    mm_w2_sc_i64 = []
                    for e in range(n_loc):
                        w13_nz, sf13 = ascend_ops.pack_mega_moe_mxfp4_expert(w13_p[e], w13_s[e])
                        w2_nz, sf2 = ascend_ops.pack_mega_moe_mxfp4_expert(w2_p[e], w2_s[e])
                        mm_w13_list.append(w13_nz)
                        mm_w13_sc_i64.append(sf13)
                        mm_w2_list.append(w2_nz)
                        mm_w2_sc_i64.append(sf2)
                    del w13_p, w13_s, w2_p, w2_s
                    keep_w13_p = keep_w13_s = keep_w2_p = keep_w2_s = None
                elif self.moe_ep_size >= 2 and self._gmm_mxfp4_enabled:
                    w13_mxfp4_nz, w13_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(w13_p, w13_s)
                    w2_mxfp4_nz, w2_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(w2_p, w2_s)
                    del w13_p, w13_s, w2_p, w2_s
                    keep_w13_p = keep_w13_s = keep_w2_p = keep_w2_s = None
                elif self.moe_ep_size >= 2:
                    ext = (
                        ascend_ops.get_ascend_ops_extension()
                        if self.ascend_cfg.enable_ascendc_ops
                        else None
                    )
                    n_loc = self.local_num_experts
                    if self._cube_moe_enabled:
                        if self._cube_w4a8_enabled:
                            cube_w13_nz = torch.empty(
                                (
                                    n_loc,
                                    (2 * exp_ipr) // 256,
                                    self.hidden_size // 256,
                                    16,
                                    4,
                                    16,
                                    32,
                                ),
                                dtype=torch.int8,
                                device=self.device,
                            )
                            cube_w2_nz = torch.empty(
                                (n_loc, self.hidden_size // 256, exp_ipr // 256, 16, 4, 16, 32),
                                dtype=torch.int8,
                                device=self.device,
                            )
                        else:
                            cube_w13_nz = torch.empty(
                                (
                                    n_loc,
                                    (2 * exp_ipr) // 256,
                                    self.hidden_size // 256,
                                    4,
                                    4,
                                    8,
                                    16,
                                    32,
                                ),
                                dtype=torch.int8,
                                device=self.device,
                            )
                            cube_w2_nz = torch.empty(
                                (n_loc, self.hidden_size // 256, exp_ipr // 256, 4, 4, 8, 16, 32),
                                dtype=torch.int8,
                                device=self.device,
                            )
                        cube_w13_sc_f32 = torch.empty(
                            (n_loc, 2 * exp_ipr), dtype=torch.float32, device=self.device
                        )
                        cube_w2_sc_f32 = torch.empty(
                            (n_loc, self.hidden_size), dtype=torch.float32, device=self.device
                        )
                    elif self._mega_w4a8_enabled:
                        mm_w13_list = []
                        mm_w2_list = []
                        mm_w13_sc_i64 = []
                        mm_w2_sc_i64 = []
                        mm_b13_list = []
                        mm_b2_list = []
                    else:
                        w13_i8 = torch.empty(
                            (n_loc, self.hidden_size, 2 * exp_ipr),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        w13_i8_sc = torch.empty(
                            (n_loc, 2 * exp_ipr), dtype=torch.bfloat16, device=self.device
                        )
                        w13_i8_sc_f32 = torch.empty(
                            (n_loc, 2 * exp_ipr), dtype=torch.float32, device=self.device
                        )
                        w13_i8_off = torch.zeros(
                            (n_loc, 2 * exp_ipr), dtype=torch.bfloat16, device=self.device
                        )
                        w2_i8 = torch.empty(
                            (n_loc, exp_ipr, self.hidden_size),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        w2_i8_sc = torch.empty(
                            (n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                        )
                        w2_i8_sc_f32 = (
                            torch.empty(
                                (n_loc, self.hidden_size),
                                dtype=torch.float32,
                                device=self.device,
                            )
                            if self._mega_moe_enabled
                            else None
                        )
                        w2_i8_off = torch.zeros(
                            (n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                        )
                    chunk_e = 4 if full_ep_experts else 16
                    tmp13 = torch.empty(
                        (chunk_e, 2 * exp_ipr, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    tmp2 = torch.empty(
                        (chunk_e, self.hidden_size, exp_ipr),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    for e0 in range(0, n_loc, chunk_e):
                        e1 = min(n_loc, e0 + chunk_e)
                        cnt = e1 - e0
                        eids_c = torch.arange(e0, e1, dtype=torch.int32, device=self.device)
                        if ext is not None:
                            ext.mxfp4_gather_dequant(w13_p, w13_s, eids_c, tmp13[:cnt])
                            ext.mxfp4_gather_dequant(w2_p, w2_s, eids_c, tmp2[:cnt])
                            d13 = tmp13[:cnt]
                            d2 = tmp2[:cnt]
                        else:
                            d13 = ascend_ops.dequant_mxfp4_to_bf16(w13_p[e0:e1], w13_s[e0:e1])
                            d2 = ascend_ops.dequant_mxfp4_to_bf16(w2_p[e0:e1], w2_s[e0:e1])
                        d13_f = d13.float()
                        sc13 = d13_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                        q13 = torch.round(d13_f / sc13).clamp(-127.0, 127.0).to(torch.int8)
                        sc13_2d = sc13.squeeze(-1)

                        d2_f = d2.float()
                        sc2 = d2_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                        q2 = torch.round(d2_f / sc2).clamp(-127.0, 127.0).to(torch.int8)
                        sc2_2d = sc2.squeeze(-1)

                        if self._cube_moe_enabled:
                            assert (
                                cube_w13_nz is not None
                                and cube_w2_nz is not None
                                and cube_w13_sc_f32 is not None
                                and cube_w2_sc_f32 is not None
                            )
                            if self._cube_w4a8_enabled:
                                q13_s4, sc13_s4 = ascend_ops.quant_per_row_mse_s4(d13_f)
                                q2_s4, sc2_s4 = ascend_ops.quant_per_row_mse_s4(d2_f)
                                cube_w13_nz[e0:e1].copy_(ascend_ops.pack_cube_w4a8_nz(q13_s4))
                                cube_w13_sc_f32[e0:e1].copy_(sc13_s4)
                                cube_w2_nz[e0:e1].copy_(ascend_ops.pack_cube_w4a8_nz(q2_s4))
                                cube_w2_sc_f32[e0:e1].copy_(sc2_s4)
                            else:
                                cube_w13_nz[e0:e1].copy_(ascend_ops.pack_cube_w8a8_nz(q13))
                                cube_w13_sc_f32[e0:e1].copy_(sc13_2d)
                                cube_w2_nz[e0:e1].copy_(ascend_ops.pack_cube_w8a8_nz(q2))
                                cube_w2_sc_f32[e0:e1].copy_(sc2_2d)
                        elif self._mega_w4a8_enabled:
                            assert (
                                mm_w13_list is not None
                                and mm_w2_list is not None
                                and mm_w13_sc_i64 is not None
                                and mm_w2_sc_i64 is not None
                                and mm_b13_list is not None
                                and mm_b2_list is not None
                            )
                            q13_s4, sc13_s4 = ascend_ops.quant_per_row_mse_s4(d13_f)
                            q2_s4, sc2_s4 = ascend_ops.quant_per_row_mse_s4(d2_f)
                            for c_i in range(cnt):
                                w13_pk, sc13_i64, b13_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                    q13_s4[c_i], sc13_s4[c_i]
                                )
                                mm_w13_list.append(w13_pk)
                                mm_w13_sc_i64.append(sc13_i64)
                                mm_b13_list.append(b13_f)

                                w2_pk, sc2_i64, b2_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                    q2_s4[c_i], sc2_s4[c_i]
                                )
                                mm_w2_list.append(w2_pk)
                                mm_w2_sc_i64.append(sc2_i64)
                                mm_b2_list.append(b2_f)
                        else:
                            assert (
                                w13_i8 is not None
                                and w13_i8_sc is not None
                                and w13_i8_sc_f32 is not None
                                and w2_i8 is not None
                                and w2_i8_sc is not None
                            )
                            w13_i8[e0:e1].copy_(q13.transpose(1, 2).contiguous())
                            w13_i8_sc[e0:e1].copy_(sc13_2d.to(torch.bfloat16))
                            w13_i8_sc_f32[e0:e1].copy_(sc13_2d)
                            w2_i8[e0:e1].copy_(q2.transpose(1, 2).contiguous())
                            w2_i8_sc[e0:e1].copy_(sc2_2d.to(torch.bfloat16))
                            if w2_i8_sc_f32 is not None:
                                w2_i8_sc_f32[e0:e1].copy_(sc2_2d)
                    if self._cube_moe_enabled or self._mega_w4a8_enabled:
                        pass
                    elif self._mega_moe_enabled and w2_i8_sc_f32 is not None:
                        mm_w13_list = [
                            ascend_ops.cast_weight_nz(w13_i8[e].clone(), enable=True)
                            for e in range(n_loc)
                        ]
                        del w13_i8
                        w13_i8 = None
                        mm_w2_list = [
                            ascend_ops.cast_weight_nz(w2_i8[e].clone(), enable=True)
                            for e in range(n_loc)
                        ]
                        del w2_i8
                        w2_i8 = None
                        mm_w13_sc_i64 = [
                            w13_i8_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                            for e in range(n_loc)
                        ]
                        mm_w2_sc_i64 = [
                            w2_i8_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                            for e in range(n_loc)
                        ]
                        del w13_i8_sc, w2_i8_sc, w13_i8_sc_f32, w2_i8_sc_f32
                        del w13_i8_off, w2_i8_off
                        w13_i8_sc = w2_i8_sc = w13_i8_sc_f32 = None
                        w13_i8_off = w2_i8_off = None
                    else:
                        w13_i8 = ascend_ops.cast_weight_nz(w13_i8, enable=nz)
                        w2_i8 = ascend_ops.cast_weight_nz(w2_i8, enable=nz)
                        if not nz:
                            w13_i8_sc_f32 = None
                    del tmp13, tmp2, w13_p, w13_s, w2_p, w2_s
                    keep_w13_p = keep_w13_s = keep_w2_p = keep_w2_s = None

                shared_w13_i8: torch.Tensor | None = None
                shared_w13_i8_sc: torch.Tensor | None = None
                shared_w2_i8: torch.Tensor | None = None
                shared_w2_i8_sc: torch.Tensor | None = None
                gate_w_raw = _get_tensor(f"{p}.ffn.gate.weight").to(torch.bfloat16).to(self.device)
                gate_w_nz = ascend_ops.cast_weight_nz(gate_w_raw.contiguous(), enable=nz).t()
                shared_w13_sp: torch.Tensor | None = None
                shared_w2_sp: torch.Tensor | None = None
                if self._mega_moe_enabled or self._cube_moe_enabled:
                    # Quantize unsharded native-FP8 shared_experts (w13, w2) to per-channel W8A8:
                    # w13 as ND NT (50.5us vs 60.3us NZ), w2 as NZ.T (36.3/38.4us vs 37.7/40.4us NZ),
                    # while keeping native-BF16 router gate.weight exact BF16 NZ.T (16.6us vs 18.3us)!
                    sh_w1_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w1", use_nz=False)
                    sh_w3_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w3", use_nz=False)
                    sh_w13_f = torch.cat((sh_w1_full, sh_w3_full), dim=0).float()
                    sc13_sh = sh_w13_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    q13_sh = (
                        torch.round(sh_w13_f / sc13_sh)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    shared_w13_i8 = q13_sh.t()
                    shared_w13_i8_sc = sc13_sh.squeeze(-1).to(torch.bfloat16).contiguous()
                    del sh_w1_full, sh_w3_full, sh_w13_f, sc13_sh, q13_sh
                    sh_w2_full = _load_linear_bf16(
                        f"{p}.ffn.shared_experts.w2", use_nz=False
                    ).float()
                    sc2_sh = sh_w2_full.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    q2_sh = (
                        torch.round(sh_w2_full / sc2_sh)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    shared_w2_i8 = ascend_ops.cast_weight_nz(q2_sh, enable=nz).t()
                    shared_w2_i8_sc = sc2_sh.squeeze(-1).to(torch.bfloat16).contiguous()
                    del sh_w2_full, sc2_sh, q2_sh
                    shared_w13 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    shared_w2 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                elif self._ep8_sp_moe_enabled:
                    sh_w1_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w1", use_nz=False)
                    sh_w3_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w3", use_nz=False)
                    sh_w2_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w2", use_nz=False)
                    shared_w13 = ascend_ops.cast_weight_nz(
                        torch.cat(
                            (
                                sh_w1_full[r * ipr : (r + 1) * ipr],
                                sh_w3_full[r * ipr : (r + 1) * ipr],
                            ),
                            dim=0,
                        )
                        .t()
                        .contiguous(),
                        enable=nz,
                    )
                    shared_w2 = ascend_ops.cast_weight_nz(
                        sh_w2_full[:, r * ipr : (r + 1) * ipr].t().contiguous(),
                        enable=nz,
                    )
                    shared_w13_sp = ascend_ops.cast_weight_nz(
                        torch.cat((sh_w1_full, sh_w3_full), dim=0).t().contiguous(),
                        enable=nz,
                    )
                    shared_w2_sp = ascend_ops.cast_weight_nz(
                        sh_w2_full.t().contiguous(),
                        enable=nz,
                    )
                    del sh_w1_full, sh_w3_full, sh_w2_full
                else:
                    sh_w1 = _load_linear_bf16(
                        f"{p}.ffn.shared_experts.w1",
                        row_slice=(r * ipr, (r + 1) * ipr),
                        use_nz=False,
                    )
                    sh_w3 = _load_linear_bf16(
                        f"{p}.ffn.shared_experts.w3",
                        row_slice=(r * ipr, (r + 1) * ipr),
                        use_nz=False,
                    )
                    shared_w13 = ascend_ops.cast_weight_nz(
                        torch.cat((sh_w1, sh_w3), dim=0).t().contiguous(), enable=nz
                    )
                    shared_w2 = _load_linear_bf16(
                        f"{p}.ffn.shared_experts.w2",
                        col_slice=(r * ipr, (r + 1) * ipr),
                        pre_transpose=True,
                    )
                del gate_w_raw

                empty_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                wo_a_nz_groups: tuple[torch.Tensor, ...] | None = None
                wo_a_i8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
                wo_a_mxfp8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
                wo_b_mxfp8: torch.Tensor | None = None
                wo_b_mxfp8_sf: torch.Tensor | None = None
                if self.tp_size == self.o_groups:
                    if can_w8a8_wo_a:
                        wo_a_raw = _load_linear_bf16(
                            f"{p}.attn.wo_a",
                            row_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                            use_nz=False,
                        )
                        wo_a_f = wo_a_raw.float()
                        sc_woa = wo_a_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        q_woa = (
                            torch.round(wo_a_f / sc_woa)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .contiguous()
                        )
                        wo_a_i8_groups = (
                            (
                                ascend_ops.cast_weight_nz(q_woa, enable=nz).t(),
                                sc_woa.squeeze(-1).to(torch.bfloat16).contiguous(),
                            ),
                        )
                        wo_a_w = empty_bf16
                        del wo_a_raw, wo_a_f, sc_woa, q_woa
                    elif self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                        wo_a_raw = _load_linear_bf16(
                            f"{p}.attn.wo_a",
                            row_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                            use_nz=False,
                        )
                        wo_a_mxfp8_groups = (
                            ascend_ops.pack_mxfp8_dense_weight(wo_a_raw.contiguous()),
                        )
                        wo_a_w = empty_bf16
                        del wo_a_raw
                    else:
                        wo_a_w = _load_linear_bf16(
                            f"{p}.attn.wo_a",
                            row_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                            pre_transpose=True,
                        )
                    wo_b_raw = _load_linear_bf16(
                        f"{p}.attn.wo_b",
                        col_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=self.hidden_size,
                        full_cols=full_o_lora,
                        use_nz=False,
                    )
                    if self._mxfp8_dense_enabled and (wo_b_raw.shape[1] % 64) == 0:
                        wo_b_mxfp8, wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                            wo_b_raw.contiguous()
                        )
                        wo_b_w = empty_bf16
                    else:
                        wo_b_w = wo_b_raw.t()
                    del wo_b_raw
                elif self.tp_size < self.o_groups:
                    local_og = self.o_groups // self.tp_size
                    wo_a_raw = _load_linear_bf16(
                        f"{p}.attn.wo_a",
                        row_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                        use_nz=False,
                    )
                    wo_a_3d = wo_a_raw.view(local_og, self.o_lora_rank, o_group_dim)
                    if can_w8a8_wo_a:
                        grp_i8: list[tuple[torch.Tensor, torch.Tensor]] = []
                        for g in range(local_og):
                            wf = wo_a_3d[g].float()
                            sc_g = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                            q_g = (
                                torch.round(wf / sc_g)
                                .clamp(-127.0, 127.0)
                                .to(torch.int8)
                                .contiguous()
                            )
                            grp_i8.append(
                                (
                                    ascend_ops.cast_weight_nz(q_g, enable=nz).t(),
                                    sc_g.squeeze(-1).to(torch.bfloat16).contiguous(),
                                )
                            )
                            del wf, sc_g, q_g
                        wo_a_i8_groups = tuple(grp_i8)
                        wo_a_w = empty_bf16
                    elif self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                        if local_og <= 2:
                            wo_a_bd = torch.zeros(
                                (local_og * self.o_lora_rank, local_og * o_group_dim),
                                dtype=wo_a_3d.dtype,
                                device=self.device,
                            )
                            for g in range(local_og):
                                r0 = g * self.o_lora_rank
                                c0 = g * o_group_dim
                                wo_a_bd[r0 : r0 + self.o_lora_rank, c0 : c0 + o_group_dim].copy_(
                                    wo_a_3d[g]
                                )
                            wo_a_mxfp8_groups = (ascend_ops.pack_mxfp8_dense_weight(wo_a_bd),)
                            del wo_a_bd
                        else:
                            wo_a_mxfp8_groups = tuple(
                                ascend_ops.pack_mxfp8_dense_weight(wo_a_3d[g].contiguous())
                                for g in range(local_og)
                            )
                        wo_a_w = empty_bf16
                    else:
                        wo_a_nz_groups = tuple(
                            ascend_ops.cast_weight_nz(wo_a_3d[g].t().contiguous(), enable=nz)
                            for g in range(local_og)
                        )
                        wo_a_w = wo_a_nz_groups[0]
                    del wo_a_raw, wo_a_3d
                    wo_b_raw = _load_linear_bf16(
                        f"{p}.attn.wo_b",
                        col_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=self.hidden_size,
                        full_cols=full_o_lora,
                        use_nz=False,
                    )
                    if self._mxfp8_dense_enabled and (wo_b_raw.shape[1] % 64) == 0:
                        wo_b_mxfp8, wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                            wo_b_raw.contiguous()
                        )
                        wo_b_w = empty_bf16
                    else:
                        wo_b_w = wo_b_raw.t()
                    del wo_b_raw
                else:
                    sub_per_group = self.tp_size // self.o_groups
                    og = r // sub_per_group
                    osub = r % sub_per_group
                    wo_a_full_g = _load_linear_bf16(
                        f"{p}.attn.wo_a",
                        row_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                    )
                    wo_a_w = ascend_ops.cast_weight_nz(
                        wo_a_full_g[:, osub * local_q_dim : (osub + 1) * local_q_dim]
                        .t()
                        .contiguous(),
                        enable=nz,
                    )
                    wo_b_w = _load_linear_bf16(
                        f"{p}.attn.wo_b",
                        col_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                        full_rows=self.hidden_size,
                        full_cols=full_o_lora,
                        use_nz=False,
                    ).t()

                can_w8a8_wq_kv = (
                    can_w8a8_wq_kv_base and lid >= 1 and comp_w is None and eng_w is None
                )
                wq_a_raw = _load_linear_bf16(f"{p}.attn.wq_a", use_nz=False)
                wkv_raw = _load_linear_bf16(f"{p}.attn.wkv", use_nz=False)
                wq_kv_cat = torch.cat((wq_a_raw, wkv_raw), dim=0)
                del wq_a_raw, wkv_raw
                wq_kv_t: torch.Tensor | None = None
                wq_kv_i8: torch.Tensor | None = None
                wq_kv_i8_sc: torch.Tensor | None = None
                wq_kv_mxfp8: torch.Tensor | None = None
                wq_kv_mxfp8_sf: torch.Tensor | None = None
                if can_w8a8_wq_kv:
                    wq_kv_f = wq_kv_cat.float()
                    sc_qkv = wq_kv_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    q_qkv = (
                        torch.round(wq_kv_f / sc_qkv)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    wq_kv_i8 = q_qkv.t()
                    wq_kv_i8_sc = sc_qkv.squeeze(-1).to(torch.bfloat16).contiguous()
                    del wq_kv_f, sc_qkv, q_qkv
                elif self._mxfp8_dense_enabled and (self.hidden_size % 64) == 0:
                    wq_kv_mxfp8, wq_kv_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(wq_kv_cat)
                else:
                    wq_kv_t = ascend_ops.cast_weight_nz(
                        wq_kv_cat.t().contiguous(),
                        enable=nz,
                    )
                del wq_kv_cat
                wq_b_i8: torch.Tensor | None = None
                wq_b_i8_sc: torch.Tensor | None = None
                wq_b_mxfp8: torch.Tensor | None = None
                wq_b_mxfp8_sf: torch.Tensor | None = None
                if can_w8a8_wq_b:
                    wq_b_raw = _load_linear_bf16(
                        f"{p}.attn.wq_b",
                        row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                        full_rows=full_q_dim,
                        full_cols=self.q_lora_rank,
                        use_nz=False,
                    )
                    wq_b_f = wq_b_raw.float()
                    sc_wqb = wq_b_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    q_wqb = (
                        torch.round(wq_b_f / sc_wqb)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    wq_b_i8 = ascend_ops.cast_weight_nz(q_wqb, enable=nz).t()
                    wq_b_i8_sc = sc_wqb.squeeze(-1).to(torch.bfloat16).contiguous()
                    wq_b_w = empty_bf16
                    del wq_b_raw, wq_b_f, sc_wqb, q_wqb
                elif self._mxfp8_dense_enabled and (self.q_lora_rank % 64) == 0:
                    wq_b_raw = _load_linear_bf16(
                        f"{p}.attn.wq_b",
                        row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                        full_rows=full_q_dim,
                        full_cols=self.q_lora_rank,
                        use_nz=False,
                    )
                    wq_b_mxfp8, wq_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(wq_b_raw)
                    wq_b_w = empty_bf16
                    del wq_b_raw
                else:
                    wq_b_w = _load_linear_bf16(
                        f"{p}.attn.wq_b",
                        row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                        full_rows=full_q_dim,
                        full_cols=self.q_lora_rank,
                        pre_transpose=True,
                    )

                self.layers.append(
                    _AscendLayerWeights(
                        layer_id=lid,
                        arena_swa_layer_idx=lid,
                        compress_ratio=cr,
                        kv_src_idx=cur_kv_src,
                        attn_norm_weight=_get_tensor(f"{p}.attn_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        ffn_norm_weight=_get_tensor(f"{p}.ffn_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        hc_attn_fn_f32=(
                            _get_tensor(f"{p}.hc_attn_fn")
                            .to(torch.bfloat16)
                            .contiguous()
                            .to(self.device)
                            if (
                                self.ascend_cfg.enable_ascendc_ops
                                and (self.hc_mult * self.hidden_size) % 1024 == 0
                            )
                            else F.pad(
                                _get_tensor(f"{p}.hc_attn_fn").to(torch.bfloat16).t(),
                                (0, 8),
                            )
                            .contiguous()
                            .to(self.device)
                        ),
                        hc_attn_base_f32=_get_tensor(f"{p}.hc_attn_base")
                        .to(torch.float32)
                        .to(self.device),
                        hc_attn_scale_f32=_get_tensor(f"{p}.hc_attn_scale")
                        .to(torch.float32)
                        .to(self.device),
                        hc_ffn_fn_f32=(
                            _get_tensor(f"{p}.hc_ffn_fn")
                            .to(torch.bfloat16)
                            .contiguous()
                            .to(self.device)
                            if (
                                self.ascend_cfg.enable_ascendc_ops
                                and (self.hc_mult * self.hidden_size) % 1024 == 0
                            )
                            else F.pad(
                                _get_tensor(f"{p}.hc_ffn_fn").to(torch.bfloat16).t(),
                                (0, 8),
                            )
                            .contiguous()
                            .to(self.device)
                        ),
                        hc_ffn_base_f32=_get_tensor(f"{p}.hc_ffn_base")
                        .to(torch.float32)
                        .to(self.device),
                        hc_ffn_scale_f32=_get_tensor(f"{p}.hc_ffn_scale")
                        .to(torch.float32)
                        .to(self.device),
                        hc_attn_fn_kn_nd=F.pad(
                            _get_tensor(f"{p}.hc_attn_fn").to(torch.bfloat16).t(),
                            (0, 8),
                        )
                        .contiguous()
                        .to(self.device),
                        hc_ffn_fn_kn_nd=F.pad(
                            _get_tensor(f"{p}.hc_ffn_fn").to(torch.bfloat16).t(),
                            (0, 8),
                        )
                        .contiguous()
                        .to(self.device),
                        attn_sink_f32=_get_tensor(
                            f"{p}.attn.attn_sink",
                            row_slice=(r * self.local_heads, (r + 1) * self.local_heads),
                        )
                        .to(torch.float32)
                        .to(self.device),
                        wq_a_bf16=empty_bf16,
                        q_norm_weight=_get_tensor(f"{p}.attn.q_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        wq_b_bf16=wq_b_w,
                        wq_b_i8=wq_b_i8,
                        wq_b_i8_scale=wq_b_i8_sc,
                        wq_b_mxfp8=wq_b_mxfp8,
                        wq_b_mxfp8_sf=wq_b_mxfp8_sf,
                        wkv_bf16=empty_bf16,
                        wq_kv_t_bf16=wq_kv_t,
                        wq_kv_i8=wq_kv_i8,
                        wq_kv_i8_scale=wq_kv_i8_sc,
                        wq_kv_mxfp8=wq_kv_mxfp8,
                        wq_kv_mxfp8_sf=wq_kv_mxfp8_sf,
                        kv_norm_weight=_get_tensor(f"{p}.attn.kv_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        wo_a_bf16=wo_a_w,
                        wo_b_bf16=wo_b_w,
                        wo_a_i8_groups=wo_a_i8_groups,
                        wo_a_mxfp8_groups=wo_a_mxfp8_groups,
                        wo_b_mxfp8=wo_b_mxfp8,
                        wo_b_mxfp8_sf=wo_b_mxfp8_sf,
                        wo_a_nz_groups=wo_a_nz_groups,
                        gate_weight_f32=gate_w_nz,
                        gate_bias_f32=_get_tensor(f"{p}.ffn.gate.bias")
                        .to(torch.float32)
                        .to(self.device),
                        gate_bias_vl_f32=(
                            _get_tensor(f"{p}.ffn.gate.bias_vl").to(torch.float32).to(self.device)
                            if f"{p}.ffn.gate.bias_vl" in weight_map
                            else None
                        ),
                        shared_w13_bf16=shared_w13,
                        shared_w2_bf16=shared_w2,
                        shared_w13_sp_bf16=shared_w13_sp,
                        shared_w2_sp_bf16=shared_w2_sp,
                        experts_w13_bf16=None,
                        experts_w2_bf16=None,
                        experts_w13_packed=keep_w13_p,
                        experts_w13_scale=keep_w13_s,
                        experts_w2_packed=keep_w2_p,
                        experts_w2_scale=keep_w2_s,
                        top_k=self.num_experts_per_tok,
                        experts_w13_i8=w13_i8,
                        experts_w13_i8_scale=w13_i8_sc,
                        experts_w13_i8_scale_f32=w13_i8_sc_f32,
                        experts_w13_i8_offset=w13_i8_off,
                        experts_w2_i8=w2_i8,
                        experts_w2_i8_scale=w2_i8_sc,
                        experts_w2_i8_offset=w2_i8_off,
                        experts_w13_mxfp4_nz=w13_mxfp4_nz,
                        experts_w13_mxfp4_sf=w13_mxfp4_sf,
                        experts_w2_mxfp4_nz=w2_mxfp4_nz,
                        experts_w2_mxfp4_sf=w2_mxfp4_sf,
                        mega_moe_w13_list=mm_w13_list,
                        mega_moe_w2_list=mm_w2_list,
                        mega_moe_w13_sc_i64_list=mm_w13_sc_i64,
                        mega_moe_w2_sc_i64_list=mm_w2_sc_i64,
                        mega_moe_b13_list=mm_b13_list,
                        mega_moe_b2_list=mm_b2_list,
                        cube_moe_w13_nz=cube_w13_nz,
                        cube_moe_w2_nz=cube_w2_nz,
                        cube_moe_w13_sc_f32=cube_w13_sc_f32,
                        cube_moe_w2_sc_f32=cube_w2_sc_f32,
                        shared_w13_i8=shared_w13_i8,
                        shared_w13_i8_scale=shared_w13_i8_sc,
                        shared_w2_i8=shared_w2_i8,
                        shared_w2_i8_scale=shared_w2_i8_sc,
                        compressor=comp_w,
                        indexer=idx_w,
                        engram=eng_w,
                    )
                )

            if self.dspark_enabled and "mtp.0.main_proj.weight" in weight_map:
                d_exp_lo = self.dspark_expert_start_id
                d_exp_hi = self.dspark_expert_end_id
                d_n_loc = d_exp_hi - d_exp_lo
                d_exp_ipr = exp_ipr
                for stg in range(self.num_mtp_layers):
                    mp = f"mtp.{stg}"
                    ew13_p_list = []
                    ew13_s_list = []
                    ew2_p_list = []
                    ew2_s_list = []
                    for eid in range(d_exp_lo, d_exp_hi):
                        ep = f"{mp}.ffn.experts.{eid}"
                        if full_ep_experts:
                            ew1_w = _get_tensor(f"{ep}.w1.weight")
                            ew1_s = _get_tensor(f"{ep}.w1.scale")
                            ew3_w = _get_tensor(f"{ep}.w3.weight")
                            ew3_s = _get_tensor(f"{ep}.w3.scale")
                            ew2_w = _get_tensor(f"{ep}.w2.weight")
                            ew2_s = _get_tensor(f"{ep}.w2.scale")
                        else:
                            ew1_w = _get_tensor(
                                f"{ep}.w1.weight", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew1_s = _get_tensor(
                                f"{ep}.w1.scale", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew3_w = _get_tensor(
                                f"{ep}.w3.weight", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew3_s = _get_tensor(
                                f"{ep}.w3.scale", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew2_w = _get_tensor(
                                f"{ep}.w2.weight", col_slice=(r * (ipr // 2), (r + 1) * (ipr // 2))
                            )
                            ew2_s = _get_tensor(
                                f"{ep}.w2.scale", col_slice=(r * (ipr // 32), (r + 1) * (ipr // 32))
                            )
                        ew13_p_list.append(torch.cat((ew1_w, ew3_w), dim=0))
                        ew13_s_list.append(torch.cat((ew1_s, ew3_s), dim=0))
                        ew2_p_list.append(ew2_w)
                        ew2_s_list.append(ew2_s)
                    dw13_p = torch.stack(ew13_p_list, dim=0).to(self.device)
                    dw13_s = torch.stack(ew13_s_list, dim=0).to(self.device)
                    dw2_p = torch.stack(ew2_p_list, dim=0).to(self.device)
                    dw2_s = torch.stack(ew2_s_list, dim=0).to(self.device)
                    dw13_p_u8 = dw13_p.view(torch.uint8).contiguous()
                    dw13_s_u8 = dw13_s.view(torch.uint8).contiguous()
                    dw2_p_u8 = dw2_p.view(torch.uint8).contiguous()
                    dw2_s_u8 = dw2_s.view(torch.uint8).contiguous()
                    d_mm_w13_list: list[torch.Tensor] | None = None
                    d_mm_w2_list: list[torch.Tensor] | None = None
                    d_mm_w13_sc_i64: list[torch.Tensor] | None = None
                    d_mm_w2_sc_i64: list[torch.Tensor] | None = None
                    d_mm_b13_list: list[torch.Tensor] | None = None
                    d_mm_b2_list: list[torch.Tensor] | None = None
                    dw13_i8: torch.Tensor | None = None
                    dw13_sc: torch.Tensor | None = None
                    dw13_i8_sc_f32: torch.Tensor | None = None
                    dw13_of: torch.Tensor | None = None
                    dw2_i8: torch.Tensor | None = None
                    dw2_sc: torch.Tensor | None = None
                    dw2_of: torch.Tensor | None = None
                    dw13_mxfp4_nz: torch.Tensor | None = None
                    dw13_mxfp4_sf: torch.Tensor | None = None
                    dw2_mxfp4_nz: torch.Tensor | None = None
                    dw2_mxfp4_sf: torch.Tensor | None = None
                    if self._dspark_mega_moe_sym_buf is not None and self._mega_mxfp4_enabled:
                        d_mm_w13_list = []
                        d_mm_w2_list = []
                        d_mm_w13_sc_i64 = []
                        d_mm_w2_sc_i64 = []
                        for e in range(d_n_loc):
                            w13_nz, sf13 = ascend_ops.pack_mega_moe_mxfp4_expert(
                                dw13_p_u8[e], dw13_s_u8[e]
                            )
                            w2_nz, sf2 = ascend_ops.pack_mega_moe_mxfp4_expert(
                                dw2_p_u8[e], dw2_s_u8[e]
                            )
                            d_mm_w13_list.append(w13_nz)
                            d_mm_w13_sc_i64.append(sf13)
                            d_mm_w2_list.append(w2_nz)
                            d_mm_w2_sc_i64.append(sf2)
                        del dw13_p, dw13_s, dw2_p, dw2_s, dw13_p_u8, dw13_s_u8, dw2_p_u8, dw2_s_u8
                    elif self._gmm_mxfp4_enabled:
                        dw13_mxfp4_nz, dw13_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                            dw13_p_u8, dw13_s_u8
                        )
                        dw2_mxfp4_nz, dw2_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                            dw2_p_u8, dw2_s_u8
                        )
                        del dw13_p, dw13_s, dw2_p, dw2_s, dw13_p_u8, dw13_s_u8, dw2_p_u8, dw2_s_u8
                    else:
                        dw13_i8 = torch.empty(
                            (d_n_loc, self.hidden_size, 2 * d_exp_ipr),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        dw13_sc = torch.empty(
                            (d_n_loc, 2 * d_exp_ipr), dtype=torch.bfloat16, device=self.device
                        )
                        dw13_sc_f32 = torch.empty(
                            (d_n_loc, 2 * d_exp_ipr), dtype=torch.float32, device=self.device
                        )
                        dw13_of = torch.zeros(
                            (d_n_loc, 2 * d_exp_ipr), dtype=torch.bfloat16, device=self.device
                        )
                        dw2_i8 = torch.empty(
                            (d_n_loc, d_exp_ipr, self.hidden_size),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        dw2_sc = torch.empty(
                            (d_n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                        )
                        dw2_of = torch.zeros(
                            (d_n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                        )
                        ext = (
                            ascend_ops.get_ascend_ops_extension()
                            if self.ascend_cfg.enable_ascendc_ops
                            else None
                        )
                        eids_all = torch.arange(d_n_loc, dtype=torch.int32, device=self.device)
                        if ext is not None:
                            tmp13 = torch.empty(
                                (d_n_loc, 2 * d_exp_ipr, self.hidden_size),
                                dtype=torch.bfloat16,
                                device=self.device,
                            )
                            tmp2 = torch.empty(
                                (d_n_loc, self.hidden_size, d_exp_ipr),
                                dtype=torch.bfloat16,
                                device=self.device,
                            )
                            ext.mxfp4_gather_dequant(dw13_p_u8, dw13_s_u8, eids_all, tmp13)
                            ext.mxfp4_gather_dequant(dw2_p_u8, dw2_s_u8, eids_all, tmp2)
                            d13 = tmp13.float()
                            d2 = tmp2.float()
                            del tmp13, tmp2
                        else:
                            d13 = ascend_ops.dequant_mxfp4_to_bf16(dw13_p_u8, dw13_s_u8).float()
                            d2 = ascend_ops.dequant_mxfp4_to_bf16(dw2_p_u8, dw2_s_u8).float()
                        dw13_i8_sc_f32 = dw13_sc_f32
                        if self._dspark_mega_moe_sym_buf is not None and self._mega_w4a8_enabled:
                            del dw13_i8, dw2_i8, dw13_sc, dw2_sc, dw13_sc_f32, dw13_of, dw2_of
                            dw13_i8 = dw2_i8 = dw13_sc = dw2_sc = dw13_i8_sc_f32 = None
                            dw13_of = dw2_of = None
                            dq13_s4, dsc13_s4 = ascend_ops.quant_per_row_mse_s4(d13)
                            dq2_s4, dsc2_s4 = ascend_ops.quant_per_row_mse_s4(d2)
                            d_mm_w13_list = []
                            d_mm_w2_list = []
                            d_mm_w13_sc_i64 = []
                            d_mm_w2_sc_i64 = []
                            d_mm_b13_list = []
                            d_mm_b2_list = []
                            for e in range(d_n_loc):
                                w13_pk, sc13_i64, b13_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                    dq13_s4[e], dsc13_s4[e]
                                )
                                d_mm_w13_list.append(w13_pk)
                                d_mm_w13_sc_i64.append(sc13_i64)
                                d_mm_b13_list.append(b13_f)
                                w2_pk, sc2_i64, b2_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                    dq2_s4[e], dsc2_s4[e]
                                )
                                d_mm_w2_list.append(w2_pk)
                                d_mm_w2_sc_i64.append(sc2_i64)
                                d_mm_b2_list.append(b2_f)
                            del dq13_s4, dsc13_s4, dq2_s4, dsc2_s4
                        else:
                            sc13 = d13.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                            dw13_i8.copy_(
                                torch.round(d13 / sc13)
                                .clamp(-127.0, 127.0)
                                .to(torch.int8)
                                .transpose(1, 2)
                                .contiguous()
                            )
                            dw13_sc.copy_(sc13.squeeze(-1).to(torch.bfloat16))
                            dw13_sc_f32.copy_(sc13.squeeze(-1))
                            sc2 = d2.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                            dw2_sc_f32: torch.Tensor | None = (
                                torch.empty(
                                    (d_n_loc, self.hidden_size),
                                    dtype=torch.float32,
                                    device=self.device,
                                )
                                if self._dspark_mega_moe_sym_buf is not None
                                else None
                            )
                            dw2_i8.copy_(
                                torch.round(d2 / sc2)
                                .clamp(-127.0, 127.0)
                                .to(torch.int8)
                                .transpose(1, 2)
                                .contiguous()
                            )
                            dw2_sc.copy_(sc2.squeeze(-1).to(torch.bfloat16))
                            if dw2_sc_f32 is not None:
                                dw2_sc_f32.copy_(sc2.squeeze(-1))
                            if self._dspark_mega_moe_sym_buf is not None and dw2_sc_f32 is not None:
                                d_mm_w13_list = [
                                    ascend_ops.cast_weight_nz(dw13_i8[e].clone(), enable=True)
                                    for e in range(d_n_loc)
                                ]
                                d_mm_w2_list = [
                                    ascend_ops.cast_weight_nz(dw2_i8[e].clone(), enable=True)
                                    for e in range(d_n_loc)
                                ]
                                d_mm_w13_sc_i64 = [
                                    dw13_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                                    for e in range(d_n_loc)
                                ]
                                d_mm_w2_sc_i64 = [
                                    dw2_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                                    for e in range(d_n_loc)
                                ]
                                del (
                                    dw13_i8,
                                    dw2_i8,
                                    dw13_sc,
                                    dw2_sc,
                                    dw13_sc_f32,
                                    dw2_sc_f32,
                                    dw13_of,
                                    dw2_of,
                                )
                                dw13_i8 = dw2_i8 = dw13_sc = dw2_sc = dw13_i8_sc_f32 = None
                                dw13_of = dw2_of = None
                            else:
                                dw13_i8 = ascend_ops.cast_weight_nz(dw13_i8, enable=nz)
                                dw2_i8 = ascend_ops.cast_weight_nz(dw2_i8, enable=nz)
                                if not nz or self._cube_moe_enabled:
                                    dw13_i8_sc_f32 = None
                        del (
                            dw13_p,
                            dw13_s,
                            dw2_p,
                            dw2_s,
                            dw13_p_u8,
                            dw13_s_u8,
                            dw2_p_u8,
                            dw2_s_u8,
                            d13,
                            d2,
                        )

                    m_sh_w13_i8: torch.Tensor | None = None
                    m_sh_w13_i8_sc: torch.Tensor | None = None
                    m_sh_w2_i8: torch.Tensor | None = None
                    m_sh_w2_i8_sc: torch.Tensor | None = None
                    m_gate_raw = (
                        _get_tensor(f"{mp}.ffn.gate.weight").to(torch.bfloat16).to(self.device)
                    )
                    m_gate_nz = ascend_ops.cast_weight_nz(m_gate_raw.contiguous(), enable=nz).t()
                    m_sh_w13_sp: torch.Tensor | None = None
                    m_sh_w2_sp: torch.Tensor | None = None
                    if self._dspark_mega_moe_sym_buf is not None:
                        m_sh_w1_full = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w1", use_nz=False
                        )
                        m_sh_w3_full = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w3", use_nz=False
                        )
                        m_w13_f = torch.cat((m_sh_w1_full, m_sh_w3_full), dim=0).float()
                        m_sc13 = m_w13_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        m_q13 = (
                            torch.round(m_w13_f / m_sc13)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .contiguous()
                        )
                        m_sh_w13_i8 = m_q13.t()
                        m_sh_w13_i8_sc = m_sc13.squeeze(-1).to(torch.bfloat16).contiguous()
                        del m_sh_w1_full, m_sh_w3_full, m_w13_f, m_sc13, m_q13
                        m_sh_w2_f = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w2", use_nz=False
                        ).float()
                        m_sc2 = m_sh_w2_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        m_q2 = (
                            torch.round(m_sh_w2_f / m_sc2)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .contiguous()
                        )
                        m_sh_w2_i8 = ascend_ops.cast_weight_nz(m_q2, enable=nz).t()
                        m_sh_w2_i8_sc = m_sc2.squeeze(-1).to(torch.bfloat16).contiguous()
                        del m_sh_w2_f, m_sc2, m_q2
                        m_sh_w13 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        m_sh_w2 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    elif self._ep8_sp_moe_enabled:
                        m_sh_w1_full = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w1", use_nz=False
                        )
                        m_sh_w3_full = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w3", use_nz=False
                        )
                        m_sh_w2_full = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w2", use_nz=False
                        )
                        m_sh_w13 = ascend_ops.cast_weight_nz(
                            torch.cat(
                                (
                                    m_sh_w1_full[r * ipr : (r + 1) * ipr],
                                    m_sh_w3_full[r * ipr : (r + 1) * ipr],
                                ),
                                dim=0,
                            )
                            .t()
                            .contiguous(),
                            enable=nz,
                        )
                        m_sh_w2 = ascend_ops.cast_weight_nz(
                            m_sh_w2_full[:, r * ipr : (r + 1) * ipr].t().contiguous(),
                            enable=nz,
                        )
                        m_sh_w13_sp = ascend_ops.cast_weight_nz(
                            torch.cat((m_sh_w1_full, m_sh_w3_full), dim=0).t().contiguous(),
                            enable=nz,
                        )
                        m_sh_w2_sp = ascend_ops.cast_weight_nz(
                            m_sh_w2_full.t().contiguous(),
                            enable=nz,
                        )
                        del m_sh_w1_full, m_sh_w3_full, m_sh_w2_full
                    else:
                        m_sh_w1 = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w1",
                            row_slice=(r * ipr, (r + 1) * ipr),
                            use_nz=False,
                        )
                        m_sh_w3 = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w3",
                            row_slice=(r * ipr, (r + 1) * ipr),
                            use_nz=False,
                        )
                        m_sh_w13 = ascend_ops.cast_weight_nz(
                            torch.cat((m_sh_w1, m_sh_w3), dim=0).t().contiguous(), enable=nz
                        )
                        m_sh_w2 = _load_linear_bf16(
                            f"{mp}.ffn.shared_experts.w2",
                            col_slice=(r * ipr, (r + 1) * ipr),
                            pre_transpose=True,
                        )
                    del m_gate_raw
                    m_wo_a_nz_groups: tuple[torch.Tensor, ...] | None = None
                    m_wo_a_i8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
                    m_wo_a_mxfp8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
                    m_wo_b_mxfp8: torch.Tensor | None = None
                    m_wo_b_mxfp8_sf: torch.Tensor | None = None
                    if self.tp_size == self.o_groups:
                        if self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                            m_wo_a_raw = _load_linear_bf16(
                                f"{mp}.attn.wo_a",
                                row_slice=(
                                    r * (full_o_lora // self.tp_size),
                                    (r + 1) * (full_o_lora // self.tp_size),
                                ),
                                full_rows=full_o_lora,
                                full_cols=o_group_dim,
                                use_nz=False,
                            )
                            m_wo_a_mxfp8_groups = (
                                ascend_ops.pack_mxfp8_dense_weight(m_wo_a_raw.contiguous()),
                            )
                            m_wo_a = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                            del m_wo_a_raw
                        else:
                            m_wo_a = _load_linear_bf16(
                                f"{mp}.attn.wo_a",
                                row_slice=(
                                    r * (full_o_lora // self.tp_size),
                                    (r + 1) * (full_o_lora // self.tp_size),
                                ),
                                full_rows=full_o_lora,
                                full_cols=o_group_dim,
                                pre_transpose=True,
                            )
                        m_wo_b_raw = _load_linear_bf16(
                            f"{mp}.attn.wo_b",
                            col_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=self.hidden_size,
                            full_cols=full_o_lora,
                            use_nz=False,
                        )
                        if self._mxfp8_dense_enabled and (m_wo_b_raw.shape[1] % 64) == 0:
                            m_wo_b_mxfp8, m_wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                                m_wo_b_raw.contiguous()
                            )
                            m_wo_b = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        else:
                            m_wo_b = m_wo_b_raw.t()
                        del m_wo_b_raw
                    elif self.tp_size < self.o_groups:
                        local_og = self.o_groups // self.tp_size
                        m_wo_a_raw = _load_linear_bf16(
                            f"{mp}.attn.wo_a",
                            row_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                            use_nz=False,
                        )
                        m_wo_a_3d = m_wo_a_raw.view(local_og, self.o_lora_rank, o_group_dim)
                        if can_w8a8_wo_a:
                            m_grp_i8: list[tuple[torch.Tensor, torch.Tensor]] = []
                            for g in range(local_og):
                                m_wf = m_wo_a_3d[g].float()
                                m_scg = (
                                    m_wf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                                )
                                m_qg = (
                                    torch.round(m_wf / m_scg)
                                    .clamp(-127.0, 127.0)
                                    .to(torch.int8)
                                    .contiguous()
                                )
                                m_grp_i8.append(
                                    (
                                        ascend_ops.cast_weight_nz(m_qg, enable=nz).t(),
                                        m_scg.squeeze(-1).to(torch.bfloat16).contiguous(),
                                    )
                                )
                                del m_wf, m_scg, m_qg
                            m_wo_a_i8_groups = tuple(m_grp_i8)
                            m_wo_a = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        elif self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                            if local_og <= 2:
                                m_wo_a_bd = torch.zeros(
                                    (local_og * self.o_lora_rank, local_og * o_group_dim),
                                    dtype=m_wo_a_3d.dtype,
                                    device=self.device,
                                )
                                for g in range(local_og):
                                    r0 = g * self.o_lora_rank
                                    c0 = g * o_group_dim
                                    m_wo_a_bd[
                                        r0 : r0 + self.o_lora_rank, c0 : c0 + o_group_dim
                                    ].copy_(m_wo_a_3d[g])
                                m_wo_a_mxfp8_groups = (
                                    ascend_ops.pack_mxfp8_dense_weight(m_wo_a_bd),
                                )
                                del m_wo_a_bd
                            else:
                                m_wo_a_mxfp8_groups = tuple(
                                    ascend_ops.pack_mxfp8_dense_weight(m_wo_a_3d[g].contiguous())
                                    for g in range(local_og)
                                )
                            m_wo_a = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        else:
                            m_wo_a = m_wo_a_3d.transpose(1, 2).contiguous()
                            if nz:
                                m_wo_a_nz_groups = tuple(
                                    ascend_ops.cast_weight_nz(m_wo_a[g].clone(), enable=True)
                                    for g in range(local_og)
                                )
                        del m_wo_a_raw, m_wo_a_3d
                        m_wo_b_raw = _load_linear_bf16(
                            f"{mp}.attn.wo_b",
                            col_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=self.hidden_size,
                            full_cols=full_o_lora,
                            use_nz=False,
                        )
                        if self._mxfp8_dense_enabled and (m_wo_b_raw.shape[1] % 64) == 0:
                            m_wo_b_mxfp8, m_wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                                m_wo_b_raw.contiguous()
                            )
                            m_wo_b = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        else:
                            m_wo_b = m_wo_b_raw.t()
                        del m_wo_b_raw
                    else:
                        sub_per_group = self.tp_size // self.o_groups
                        og = r // sub_per_group
                        osub = r % sub_per_group
                        m_wo_a_g = _load_linear_bf16(
                            f"{mp}.attn.wo_a",
                            row_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                        )
                        m_wo_a = ascend_ops.cast_weight_nz(
                            m_wo_a_g[:, osub * local_q_dim : (osub + 1) * local_q_dim]
                            .t()
                            .contiguous(),
                            enable=nz,
                        )
                        m_wo_b = _load_linear_bf16(
                            f"{mp}.attn.wo_b",
                            col_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                            full_rows=self.hidden_size,
                            full_cols=full_o_lora,
                            use_nz=False,
                        ).t()
                    m_wq_a_raw = _load_linear_bf16(f"{mp}.attn.wq_a", use_nz=False)
                    m_wkv_raw = _load_linear_bf16(f"{mp}.attn.wkv", use_nz=False)
                    m_wq_kv_cat = torch.cat((m_wq_a_raw, m_wkv_raw), dim=0)
                    m_wq_kv_t: torch.Tensor | None = None
                    m_wq_kv_i8: torch.Tensor | None = None
                    m_wq_kv_i8_sc: torch.Tensor | None = None
                    m_wq_kv_mxfp8: torch.Tensor | None = None
                    m_wq_kv_mxfp8_sf: torch.Tensor | None = None
                    if stg >= 1 and can_w8a8_wq_kv_base:
                        m_qkv_f = m_wq_kv_cat.float()
                        m_sc_qkv = (
                            m_qkv_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        )
                        m_q_qkv = (
                            torch.round(m_qkv_f / m_sc_qkv)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .contiguous()
                        )
                        m_wq_kv_i8 = m_q_qkv.t()
                        m_wq_kv_i8_sc = m_sc_qkv.squeeze(-1).to(torch.bfloat16).contiguous()
                        del m_qkv_f, m_sc_qkv, m_q_qkv
                    elif self._mxfp8_dense_enabled and (self.hidden_size % 64) == 0:
                        m_wq_kv_mxfp8, m_wq_kv_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                            m_wq_kv_cat.contiguous()
                        )
                    else:
                        m_wq_kv_t = ascend_ops.cast_weight_nz(
                            m_wq_kv_cat.t().contiguous(),
                            enable=nz,
                        )
                    m_wkv_t = ascend_ops.cast_weight_nz(m_wkv_raw.t().contiguous(), enable=nz)
                    del m_wq_a_raw, m_wkv_raw, m_wq_kv_cat
                    m_wq_b_i8: torch.Tensor | None = None
                    m_wq_b_i8_sc: torch.Tensor | None = None
                    m_wq_b_mxfp8: torch.Tensor | None = None
                    m_wq_b_mxfp8_sf: torch.Tensor | None = None
                    if can_w8a8_wq_b:
                        m_wqb_raw = _load_linear_bf16(
                            f"{mp}.attn.wq_b",
                            row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                            full_rows=full_q_dim,
                            full_cols=self.q_lora_rank,
                            use_nz=False,
                        )
                        m_wqb_f = m_wqb_raw.float()
                        m_sc_wqb = (
                            m_wqb_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        )
                        m_q_wqb = (
                            torch.round(m_wqb_f / m_sc_wqb)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .contiguous()
                        )
                        m_wq_b_i8 = ascend_ops.cast_weight_nz(m_q_wqb, enable=nz).t()
                        m_wq_b_i8_sc = m_sc_wqb.squeeze(-1).to(torch.bfloat16).contiguous()
                        m_wq_b_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        del m_wqb_raw, m_wqb_f, m_sc_wqb, m_q_wqb
                    elif self._mxfp8_dense_enabled and (self.q_lora_rank % 64) == 0:
                        m_wqb_raw = _load_linear_bf16(
                            f"{mp}.attn.wq_b",
                            row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                            full_rows=full_q_dim,
                            full_cols=self.q_lora_rank,
                            use_nz=False,
                        )
                        m_wq_b_mxfp8, m_wq_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                            m_wqb_raw.contiguous()
                        )
                        m_wq_b_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        del m_wqb_raw
                    else:
                        m_wq_b_bf16 = _load_linear_bf16(
                            f"{mp}.attn.wq_b",
                            row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                            full_rows=full_q_dim,
                            full_cols=self.q_lora_rank,
                            pre_transpose=True,
                        )
                    self.mtp_layers.append(
                        _AscendLayerWeights(
                            layer_id=self.num_layers + stg,
                            arena_swa_layer_idx=self.num_layers + stg,
                            compress_ratio=0,
                            kv_src_idx=-1,
                            attn_norm_weight=_get_tensor(f"{mp}.attn_norm.weight")
                            .to(torch.bfloat16)
                            .to(self.device),
                            ffn_norm_weight=_get_tensor(f"{mp}.ffn_norm.weight")
                            .to(torch.bfloat16)
                            .to(self.device),
                            hc_attn_fn_f32=(
                                _get_tensor(f"{mp}.hc_attn_fn")
                                .to(torch.bfloat16)
                                .contiguous()
                                .to(self.device)
                                if (
                                    self.ascend_cfg.enable_ascendc_ops
                                    and (self.hc_mult * self.hidden_size) % 1024 == 0
                                )
                                else F.pad(
                                    _get_tensor(f"{mp}.hc_attn_fn").to(torch.bfloat16).t(),
                                    (0, 8),
                                )
                                .contiguous()
                                .to(self.device)
                            ),
                            hc_attn_base_f32=_get_tensor(f"{mp}.hc_attn_base")
                            .to(torch.float32)
                            .to(self.device),
                            hc_attn_scale_f32=_get_tensor(f"{mp}.hc_attn_scale")
                            .to(torch.float32)
                            .to(self.device),
                            hc_ffn_fn_f32=(
                                _get_tensor(f"{mp}.hc_ffn_fn")
                                .to(torch.bfloat16)
                                .contiguous()
                                .to(self.device)
                                if (
                                    self.ascend_cfg.enable_ascendc_ops
                                    and (self.hc_mult * self.hidden_size) % 1024 == 0
                                )
                                else F.pad(
                                    _get_tensor(f"{mp}.hc_ffn_fn").to(torch.bfloat16).t(),
                                    (0, 8),
                                )
                                .contiguous()
                                .to(self.device)
                            ),
                            hc_ffn_base_f32=_get_tensor(f"{mp}.hc_ffn_base")
                            .to(torch.float32)
                            .to(self.device),
                            hc_ffn_scale_f32=_get_tensor(f"{mp}.hc_ffn_scale")
                            .to(torch.float32)
                            .to(self.device),
                            hc_attn_fn_kn_nd=F.pad(
                                _get_tensor(f"{mp}.hc_attn_fn").to(torch.bfloat16).t(),
                                (0, 8),
                            )
                            .contiguous()
                            .to(self.device),
                            hc_ffn_fn_kn_nd=F.pad(
                                _get_tensor(f"{mp}.hc_ffn_fn").to(torch.bfloat16).t(),
                                (0, 8),
                            )
                            .contiguous()
                            .to(self.device),
                            attn_sink_f32=_get_tensor(
                                f"{mp}.attn.attn_sink",
                                row_slice=(r * self.local_heads, (r + 1) * self.local_heads),
                            )
                            .to(torch.float32)
                            .to(self.device),
                            wq_a_bf16=torch.empty((0,), dtype=torch.bfloat16, device=self.device),
                            q_norm_weight=_get_tensor(f"{mp}.attn.q_norm.weight")
                            .to(torch.bfloat16)
                            .to(self.device),
                            wq_b_bf16=m_wq_b_bf16,
                            wkv_bf16=m_wkv_t,
                            kv_norm_weight=_get_tensor(f"{mp}.attn.kv_norm.weight")
                            .to(torch.bfloat16)
                            .to(self.device),
                            wo_a_bf16=m_wo_a,
                            wo_b_bf16=m_wo_b,
                            wq_kv_t_bf16=m_wq_kv_t,
                            wq_kv_i8=m_wq_kv_i8,
                            wq_kv_i8_scale=m_wq_kv_i8_sc,
                            wq_kv_mxfp8=m_wq_kv_mxfp8,
                            wq_kv_mxfp8_sf=m_wq_kv_mxfp8_sf,
                            wq_b_i8=m_wq_b_i8,
                            wq_b_i8_scale=m_wq_b_i8_sc,
                            wq_b_mxfp8=m_wq_b_mxfp8,
                            wq_b_mxfp8_sf=m_wq_b_mxfp8_sf,
                            wo_a_i8_groups=m_wo_a_i8_groups,
                            wo_a_mxfp8_groups=m_wo_a_mxfp8_groups,
                            wo_b_mxfp8=m_wo_b_mxfp8,
                            wo_b_mxfp8_sf=m_wo_b_mxfp8_sf,
                            wo_a_nz_groups=m_wo_a_nz_groups,
                            gate_weight_f32=m_gate_nz,
                            gate_bias_f32=_get_tensor(f"{mp}.ffn.gate.bias")
                            .to(torch.float32)
                            .to(self.device),
                            shared_w13_bf16=m_sh_w13,
                            shared_w2_bf16=m_sh_w2,
                            shared_w13_sp_bf16=m_sh_w13_sp,
                            shared_w2_sp_bf16=m_sh_w2_sp,
                            shared_w13_i8=m_sh_w13_i8,
                            shared_w13_i8_scale=m_sh_w13_i8_sc,
                            shared_w2_i8=m_sh_w2_i8,
                            shared_w2_i8_scale=m_sh_w2_i8_sc,
                            experts_w13_bf16=None,
                            experts_w2_bf16=None,
                            experts_w13_packed=None,
                            experts_w13_scale=None,
                            experts_w2_packed=None,
                            experts_w2_scale=None,
                            top_k=self.dspark_top_k,
                            experts_w13_i8=dw13_i8,
                            experts_w13_i8_scale=dw13_sc,
                            experts_w13_i8_scale_f32=dw13_i8_sc_f32,
                            experts_w13_i8_offset=dw13_of,
                            experts_w2_i8=dw2_i8,
                            experts_w2_i8_scale=dw2_sc,
                            experts_w2_i8_offset=dw2_of,
                            experts_w13_mxfp4_nz=dw13_mxfp4_nz,
                            experts_w13_mxfp4_sf=dw13_mxfp4_sf,
                            experts_w2_mxfp4_nz=dw2_mxfp4_nz,
                            experts_w2_mxfp4_sf=dw2_mxfp4_sf,
                            mega_moe_w13_list=d_mm_w13_list,
                            mega_moe_w2_list=d_mm_w2_list,
                            mega_moe_w13_sc_i64_list=d_mm_w13_sc_i64,
                            mega_moe_w2_sc_i64_list=d_mm_w2_sc_i64,
                            mega_moe_b13_list=d_mm_b13_list,
                            mega_moe_b2_list=d_mm_b2_list,
                        )
                    )
                if self.mtp_layers:
                    wkv_cat_nk = torch.cat(
                        [
                            _load_linear_bf16(f"mtp.{s}.attn.wkv", use_nz=False)
                            for s in range(len(self.mtp_layers))
                        ],
                        dim=0,
                    )
                    if (
                        self._mxfp8_dense_enabled
                        and (int(wkv_cat_nk.shape[0]) % 32) == 0
                        and (int(wkv_cat_nk.shape[1]) % 64) == 0
                    ):
                        (
                            self.mtp_wkv_fused_mxfp8,
                            self.mtp_wkv_fused_mxfp8_sf,
                        ) = ascend_ops.pack_mxfp8_dense_weight(wkv_cat_nk)
                        self.mtp_wkv_fused_bf16 = None
                    else:
                        self.mtp_wkv_fused_bf16 = ascend_ops.cast_weight_nz(
                            wkv_cat_nk.t().contiguous(),
                            enable=nz,
                        )
                    del wkv_cat_nk
                if (
                    self._mxfp8_dense_enabled
                    and (self.hidden_size % 32) == 0
                    and ((len(self.dspark_target_layers) * self.hidden_size) % 64) == 0
                ):
                    main_proj_nk = _load_linear_bf16("mtp.0.main_proj", use_nz=False)
                    (
                        self.dspark_main_proj_mxfp8,
                        self.dspark_main_proj_mxfp8_sf,
                    ) = ascend_ops.pack_mxfp8_dense_weight(main_proj_nk)
                    del main_proj_nk
                    self.dspark_main_proj_bf16 = torch.empty(
                        (0, 0), dtype=torch.bfloat16, device=self.device
                    )
                else:
                    self.dspark_main_proj_bf16 = _load_linear_bf16(
                        "mtp.0.main_proj", pre_transpose=True
                    )
                self.dspark_main_norm_weight = (
                    _get_tensor("mtp.0.main_norm.weight").to(torch.bfloat16).to(self.device)
                )
                last_m = f"mtp.{self.num_mtp_layers - 1}"
                self.dspark_final_norm_weight = (
                    _get_tensor(f"{last_m}.norm.weight").to(torch.bfloat16).to(self.device)
                )
                self.dspark_markov_embed_bf16 = (
                    _get_tensor(f"{last_m}.markov_head.embed.weight")
                    .to(torch.bfloat16)
                    .to(self.device)
                )
                self.dspark_markov_head_bf16_t = (
                    _get_tensor(
                        f"{last_m}.markov_head.head.weight",
                        row_slice=(r * self.vocab_per_rank, (r + 1) * self.vocab_per_rank),
                    )
                    .to(torch.bfloat16)
                    .contiguous()
                    .to(self.device)
                    .t()
                )
        finally:
            shards.clear()

    def _allocate_kv_and_workspaces(self) -> None:
        max_r = self._local_max_r
        eff_local_seqs = max(1, (self.max_seqs + self.dp_size - 1) // self.dp_size)
        self.total_128_blocks: int = self.num_kv_pages + 2
        if self.runtime_config.dram_kv_blocks > 0:
            if self.runtime_config.swa_kv_pages > 0:
                raise ValueError("XENGINE_SWA_KV_PAGES cannot be combined with dram_kv_blocks > 0")
            self.num_swa_pages = self.num_kv_pages
            self.swa_pool: _SwaPagePool | None = None
        else:
            self.num_swa_pages = max(
                self.runtime_config.swa_kv_pages or (eff_local_seqs * 2 + 32), 64
            )
            self.swa_pool = _SwaPagePool(
                num_swa_pages=self.num_swa_pages,
                mla_dummy_vb=self.num_kv_pages + 1,
            )
        self.has_mla_compressor = any(lw.compressor is not None for lw in self.layers)
        self.has_engram = any(lw.engram is not None for lw in self.layers)
        slots_per_swa_layer = (self.num_swa_pages + 2) * 128
        n_swa_layers = self.num_layers + (len(self.mtp_layers) if self.dspark_enabled else 0)
        self.swa_arena_base = [lid * slots_per_swa_layer for lid in range(n_swa_layers)]
        total_slots = n_swa_layers * slots_per_swa_layer
        self.dspark_scratch_arena_base: list[int] = []
        if self.dspark_enabled and self.mtp_layers:
            scratch_per_stage = ((max(self.max_seqs, 64) * 8 + 63) // 64) * 64
            for _ in range(len(self.mtp_layers)):
                self.dspark_scratch_arena_base.append(total_slots)
                total_slots += scratch_per_stage
            self.dspark_aux_cat_buf: torch.Tensor | None = torch.zeros(
                (max_r, len(self.dspark_target_layers) * self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.dspark_main_x_buf: torch.Tensor | None = torch.zeros(
                (max_r, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        else:
            self.dspark_aux_cat_buf = None
            self.dspark_main_x_buf = None
        mixed_p_cap = max(32, eff_local_seqs)
        self._mixed_p_sample_cpu: list[torch.Tensor] = [
            torch.zeros(mixed_p_cap, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._mixed_p_sample_npu: torch.Tensor = torch.zeros(
            mixed_p_cap, dtype=torch.int64, device=self.device
        )

        self.mla_lat_per_page: list[int] = []
        self.mla_arena_base: list[int] = []
        self.indexer_k_cache: list[torch.Tensor] = []
        self.comp_even_state: torch.Tensor | None = None
        req_flash_hot = int(self.ascend_cfg.flash_offload_hot_pages)
        if req_flash_hot > 0 and self.runtime_config.dram_kv_blocks > 0:
            raise ValueError(
                "XENGINE_ASCEND_FLASH_HOT_PAGES cannot be combined with --dram-kv-blocks > 0"
            )
        use_flash_offload = (
            req_flash_hot > 0 and self.has_mla_compressor and self.device.type == "npu"
        )
        eff_mla_hbm_pages = (
            min(req_flash_hot, self.num_kv_pages) if use_flash_offload else self.num_kv_pages
        )
        self._eff_mla_hbm_pages: int = eff_mla_hbm_pages
        if self.has_mla_compressor:
            num_cr2 = 0
            for lid in self.kv_source_layers:
                cr = max(1, self.compress_ratios[lid])
                lat_pp = 128 // cr
                total_slots = ((total_slots + 63) // 64) * 64
                self.mla_lat_per_page.append(lat_pp)
                self.mla_arena_base.append(total_slots)
                total_slots += (eff_mla_hbm_pages + 2) * lat_pp
                self.indexer_k_cache.append(
                    torch.zeros(
                        (self.num_kv_pages + 2, lat_pp, self.index_head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
                if cr > 1:
                    num_cr2 += 1
            if num_cr2 > 0:
                self.comp_even_state = torch.zeros(
                    (num_cr2, self.max_seqs + 1, 8, 2, self.head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )

        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        ext_kv_probe = (
            ascend_ops.get_ascend_ops_extension() if self.ascend_cfg.enable_ascendc_ops else None
        )
        if (
            self.ascend_cfg.enable_kv_fp8
            and self.runtime_config.dram_kv_blocks > 0
            and self.runtime_config.kv_dram_codec.strip().lower() not in ("", "none")
        ):
            raise ValueError(
                f"XENGINE_ASCEND_KV_FP8 cannot be combined with kv_dram_codec={self.runtime_config.kv_dram_codec!r}"
            )
        self._kv_fp8_enabled: bool = bool(
            self.ascend_cfg.enable_kv_fp8
            and not use_flash_offload
            and self.device.type == "npu"
            and hasattr(torch, "float8_e4m3fn")
            and self.head_dim == 512
            and ext_kv_probe is None
            and is_triton_mhc_available()
        )
        if self._kv_fp8_enabled:
            self.kv_arena = torch.zeros(
                (total_slots, 1, self.head_dim), dtype=torch.uint8, device=self.device
            ).view(torch.float8_e4m3fn)
            self.kv_arena_scale: torch.Tensor | None = torch.ones(
                (total_slots,), dtype=torch.float32, device=self.device
            )
        else:
            self.kv_arena = torch.zeros(
                (total_slots, 1, self.head_dim), dtype=torch.bfloat16, device=self.device
            )
            self.kv_arena_scale = None

        self.flash_offload: AscendFlashOffloadEngine | None = None
        self._flash_page_hits_npu: torch.Tensor | None = None
        self._flash_page_hits_cpu: torch.Tensor | None = None
        self._flash_has_prev_hits: bool = False
        if use_flash_offload:
            try:
                _ = pin_process_to_device_numa(int(self.device.index)).numa_node
            except Exception:
                _ = -1
            mla_views = [
                self.kv_arena[
                    self.mla_arena_base[m_i] : self.mla_arena_base[m_i]
                    + (eff_mla_hbm_pages + 2) * lat_pp
                ].view(eff_mla_hbm_pages + 2, lat_pp, self.head_dim)
                for m_i, lat_pp in enumerate(self.mla_lat_per_page)
            ]
            self.flash_offload = AscendFlashOffloadEngine(
                mla_views,
                num_logical_pages=self.num_kv_pages,
                hot_hbm_pages=eff_mla_hbm_pages,
                device=self.device,
            )
            self._flash_page_hits_npu = torch.zeros(
                (self.total_128_blocks,), dtype=torch.float32, device=self.device
            )
            self._flash_page_hits_cpu = torch.zeros(
                (self.total_128_blocks,), dtype=torch.float32, pin_memory=True
            )

        self._paged_kv_raw_buffers: list[torch.Tensor] = []
        self.dram_kv_tier: HostDramKvTier | None = None
        self._dp_page_valid_mask: np.ndarray | None = None
        self._dp_kv_flat_views: list[torch.Tensor] = []
        self._dp_kv_sync_i32: torch.Tensor | None = None
        if self.swa_pool is None:
            for lid in range(n_swa_layers):
                s0 = self.swa_arena_base[lid]
                s1 = s0 + self.total_128_blocks * 128
                self._paged_kv_raw_buffers.append(
                    self.kv_arena[s0:s1].view(self.total_128_blocks, 128, self.head_dim)
                )
                if self.kv_arena_scale is not None:
                    self._paged_kv_raw_buffers.append(
                        self.kv_arena_scale[s0:s1].view(self.total_128_blocks, 128, 1)
                    )
            for m_idx, lat_pp in enumerate(self.mla_lat_per_page):
                m0 = self.mla_arena_base[m_idx]
                m1 = m0 + self.total_128_blocks * lat_pp
                self._paged_kv_raw_buffers.append(
                    self.kv_arena[m0:m1].view(self.total_128_blocks, lat_pp, self.head_dim)
                )
                if self.kv_arena_scale is not None:
                    self._paged_kv_raw_buffers.append(
                        self.kv_arena_scale[m0:m1].view(self.total_128_blocks, lat_pp, 1)
                    )
            for idx_buf in self.indexer_k_cache:
                self._paged_kv_raw_buffers.append(idx_buf)
        if self.runtime_config.dram_kv_blocks > 0:
            # Pin CPU affinity BEFORE `HostDramKvTier` allocates `aclrtMallocHost` SVM pages
            # so Linux first-touch places host pages on the NPU's local NUMA node without `mbind`.
            try:
                numa_node = pin_process_to_device_numa(int(self.device.index)).numa_node
            except Exception:
                numa_node = -1
            self.dram_kv_tier = HostDramKvTier(
                self._paged_kv_raw_buffers,
                total_hbm_blocks=self.total_128_blocks,
                num_dram_blocks=self.runtime_config.dram_kv_blocks,
                device=self.device,
                numa_node=numa_node,
                enable_driver_batch_memcpy=self.runtime_config.enable_driver_batch_memcpy,
                codec=self.runtime_config.kv_dram_codec,
            )
            if self.use_dp_attn and self.dp_group is not None:
                self._dp_page_valid_mask = np.zeros(self.total_128_blocks, dtype=np.uint8)
                self._dp_kv_flat_views = [
                    b.view(torch.uint8).view(self.total_128_blocks, -1)
                    for b in self._paged_kv_raw_buffers
                ]
                sync_i32_len = (self.dram_kv_tier.bytes_per_block + 3) // 4
                self._dp_kv_sync_i32 = torch.zeros(
                    (sync_i32_len,), dtype=torch.int32, device=self.device
                )

        # Static step staging buffers (NPUGraph-safe)
        self.token_ids_npu = torch.zeros(max_r, dtype=torch.int32, device=self.device)
        self.positions_npu = torch.zeros(max_r, dtype=torch.int32, device=self.device)
        self.row_seq_ids_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.row_rel_pos_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.row_comp_slots_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.swa_write_slots_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.mla_write_pages_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.swa_bt_npu = torch.zeros(
            (self.max_seqs, self.bt_width), dtype=torch.int32, device=self.device
        )
        self.mla_bt_npu = torch.zeros(
            (self.max_seqs, self.bt_width), dtype=torch.int32, device=self.device
        )
        self.lookback_npu = torch.full(
            (self.max_seqs, 3), -1, dtype=torch.int32, device=self.device
        )
        self._w_offs_128 = torch.arange(128, dtype=torch.int32, device=self.device)
        self._comp_arange_npu = torch.arange(
            max(self.max_model_len + 128, 2048), dtype=torch.int32, device=self.device
        )
        self.swa_topk_buf = torch.full((max_r, 128), -1, dtype=torch.int32, device=self.device)
        self.shared_full_topk_buf = torch.full(
            (max_r, 128 + self.index_topk), -1, dtype=torch.int32, device=self.device
        )
        dp_max_r = max_r * self.dp_size
        self.engram_local_buf = (
            torch.zeros((dp_max_r, 6144), dtype=torch.bfloat16, device=self.device)
            if self.has_engram
            else None
        )
        self.engram_red_buf = (
            torch.zeros((dp_max_r, 6144), dtype=torch.bfloat16, device=self.device)
            if self.has_engram
            else None
        )
        self.engram_kv_buf = (
            torch.zeros((max_r, 5 * self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if self.has_engram
            else None
        )
        self.idx_q_buf = (
            torch.zeros(
                (max_r, self.index_local_heads, self.index_head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.has_mla_compressor
            else None
        )
        self.idx_weights_buf = (
            torch.zeros((max_r, self.index_local_heads), dtype=torch.bfloat16, device=self.device)
            if self.has_mla_compressor
            else None
        )

        # Activation workspaces
        self.h_stream_buf = [
            torch.zeros(
                (max_r, self.hc_mult, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(2)
        ]
        self.pre_mix_buf = [
            torch.zeros((max_r, self.hc_mult), dtype=torch.float32, device=self.device)
            for _ in range(2)
        ]
        self.tmp_pre_buf = torch.zeros(
            (max_r, self.hc_mult), dtype=torch.float32, device=self.device
        )
        self.tmp_mhc_rstd_buf = torch.zeros((max_r, 8), dtype=torch.float32, device=self.device)
        self.tmp_mhc_proj_buf = torch.zeros((max_r, 32), dtype=torch.bfloat16, device=self.device)
        self.tmp_post_buf = torch.zeros(
            (max_r, self.hc_mult), dtype=torch.float32, device=self.device
        )
        self.tmp_comb_buf = torch.zeros(
            (max_r, self.hc_mult, self.hc_mult), dtype=torch.float32, device=self.device
        )
        self.normed_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self._ffn_qx_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.int8, device=self.device
        )
        self._ffn_sx_buf = torch.zeros((max_r,), dtype=torch.float32, device=self.device)
        ag_cap = max(
            max_r,
            int(self._mm_out_ag_buf.shape[0]) if self._mm_out_ag_buf is not None else max_r,
        )
        self._attn_qx_ag_buf = torch.zeros(
            (ag_cap, self.hidden_size), dtype=torch.int8, device=self.device
        )
        self._attn_sx_ag_buf = torch.zeros((ag_cap,), dtype=torch.float32, device=self.device)
        self._sh_qa_buf = torch.zeros(
            (max_r, self.moe_inter_size), dtype=torch.int8, device=self.device
        )
        self._sh_sa_buf = torch.zeros((max_r,), dtype=torch.float32, device=self.device)
        self._sh_topk_w_buf = torch.zeros(
            (max_r, self.num_experts_per_tok),
            dtype=torch.float32,
            device=self.device,
        )
        self._sh_topk_ids_buf = torch.zeros(
            (max_r, self.num_experts_per_tok),
            dtype=torch.int32,
            device=self.device,
        )
        self._dspark_sh_topk_w_buf = torch.zeros(
            (max_r, self.dspark_top_k),
            dtype=torch.float32,
            device=self.device,
        )
        self._dspark_sh_topk_ids_buf = torch.zeros(
            (max_r, self.dspark_top_k),
            dtype=torch.int32,
            device=self.device,
        )
        self._mtp_kv3_buf = (
            torch.zeros(
                (max_r, len(self.mtp_layers) * self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.dspark_enabled and self.mtp_layers
            else None
        )
        self.qr_buf = torch.zeros(
            (max_r, self.q_lora_rank), dtype=torch.bfloat16, device=self.device
        )
        self._qr_i8_buf = torch.zeros(
            (max_r, self.q_lora_rank), dtype=torch.int8, device=self.device
        )
        self._qr_sc_buf = torch.zeros((max_r,), dtype=torch.float32, device=self.device)
        self.kv_buf = torch.zeros((max_r, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.comp_lat_buf = torch.zeros(
            (max_r, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.q_buf = torch.zeros(
            (max_r, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.attn_out_buf = torch.zeros(
            (max_r, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        n_o_groups_local = max(1, self.local_heads // 8)
        o_grp_heads = min(8, self.local_heads)
        self._attn_o_i8_buf = torch.zeros(
            (n_o_groups_local, max_r, o_grp_heads * self.head_dim),
            dtype=torch.int8,
            device=self.device,
        )
        self._attn_o_sc_buf = torch.zeros(
            (n_o_groups_local, max_r), dtype=torch.float32, device=self.device
        )
        local_o_lora_dim = (
            self.o_lora_rank * (self.o_groups // self.tp_size)
            if self.tp_size < self.o_groups
            else self.o_lora_rank
        )
        self.o_lora_buf = torch.zeros(
            (max_r, local_o_lora_dim), dtype=torch.bfloat16, device=self.device
        )
        self._wo_a_grp_bufs: tuple[torch.Tensor, ...] | None = (
            tuple(
                torch.zeros((max_r, self.o_lora_rank), dtype=torch.bfloat16, device=self.device)
                for _ in range(self.o_groups // self.tp_size)
            )
            if self.tp_size < self.o_groups
            else None
        )
        self.sub_local_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.sub_red_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        # Skip eager allocation of legacy non-MegaMoE DP MoE scratch (~440-880 MiB/die)
        # when native MegaMoE owns the hot path; allocate lazily only if fallback is entered.
        self._dp_max_r: int = dp_max_r
        alloc_legacy_dp_moe = self.use_dp_attn and not (
            self._mega_moe_enabled and not self._cube_moe_enabled
        )
        self.moe_x_all_buf = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if alloc_legacy_dp_moe
            else None
        )
        self.moe_local_all_buf = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if alloc_legacy_dp_moe
            else None
        )
        self.moe_red_all_buf = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if alloc_legacy_dp_moe
            else None
        )
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes

        dp_packed_cols = mxfp8_router_packed_bytes(self.hidden_size, self.num_experts_per_tok)
        use_dp_packed = (
            alloc_legacy_dp_moe and self._gmm_mxfp4_enabled and (self.hidden_size % 64) == 0
        )
        self._moe_dp_packed_loc_buf = (
            torch.zeros(
                (dp_max_r // max(self.dp_size, 1), dp_packed_cols),
                dtype=torch.int8,
                device=self.device,
            )
            if use_dp_packed
            else None
        )
        self._moe_dp_packed_all_buf = (
            torch.zeros((dp_max_r, dp_packed_cols), dtype=torch.int8, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_x_fp8_buf: torch.Tensor | None = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.int8, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_x_sf_buf: torch.Tensor | None = (
            torch.zeros((dp_max_r, self.hidden_size // 32), dtype=torch.int8, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_topk_ids_buf: torch.Tensor | None = (
            torch.zeros((dp_max_r, self.num_experts_per_tok), dtype=torch.int32, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_topk_w_buf: torch.Tensor | None = (
            torch.zeros(
                (dp_max_r, self.num_experts_per_tok), dtype=torch.float32, device=self.device
            )
            if use_dp_packed
            else None
        )
        use_hier_dp_bufs = (
            use_dp_packed
            and self.dp_size == 2
            and self.tp_size == 4
            and (self.hidden_size % 1024) == 0
        )
        loc_max_r = dp_max_r // max(self.dp_size, 1)
        hier_q_bytes = (loc_max_r * dp_packed_cols + 3) // 4
        hier_e_q = (loc_max_r * self.hidden_size + 3) // 4
        self._moe_hier_dp_send_buf: torch.Tensor | None = (
            torch.zeros((hier_q_bytes,), dtype=torch.int8, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_dp_recv_buf: torch.Tensor | None = (
            torch.zeros((2 * hier_q_bytes,), dtype=torch.int8, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_tp_send_buf: torch.Tensor | None = (
            torch.zeros((hier_q_bytes,), dtype=torch.int8, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_rs_tp_buf: torch.Tensor | None = (
            torch.zeros((2 * hier_e_q,), dtype=torch.bfloat16, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_rs_dp_buf: torch.Tensor | None = (
            torch.zeros((hier_e_q,), dtype=torch.bfloat16, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self.engram_tok_all_buf = (
            torch.zeros(dp_max_r, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.engram_lb_all_buf = (
            torch.full((self.max_seqs * self.dp_size, 3), -1, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.engram_seq_all_i32 = (
            torch.zeros(dp_max_r, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.engram_rel_all_i32 = (
            torch.zeros(dp_max_r, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.final_hidden_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.logits_buf = torch.zeros(
            (max_r, self.vocab_per_rank), dtype=torch.bfloat16, device=self.device
        )

        # Split-K scratch for 48-core Ascend C sparse MLA decode + static FIA KV gather buffer
        self.mla_part_o = torch.zeros(
            (48, 8, self.head_dim), dtype=torch.float32, device=self.device
        )
        self.mla_part_m = torch.zeros((48, 8), dtype=torch.float32, device=self.device)
        self.mla_part_l = torch.zeros((48, 8), dtype=torch.float32, device=self.device)
        self.qkv_in_buf = torch.empty(
            (max_r, self.q_lora_rank + self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        # Parallel aux stream for Shared Expert overlap + static MoE y_pad workspace
        self._aux_stream = (
            torch.npu.Stream(device=self.device) if self.device.type == "npu" else None
        )
        self._aux_ev_start = torch.npu.Event() if self.device.type == "npu" else None
        self._aux_ev_done = torch.npu.Event() if self.device.type == "npu" else None
        self._aiv_cores = ascend_ops.get_npu_vector_core_num() if self.device.type == "npu" else 0
        # Lock-free 2-stage Split-N mHC (gemv_part + sinkhorn_finalize) has zero cross-block
        # spin-wait and is deadlock-free under NPUGraph against MIX-24 (N=4608) on both 40-AIV
        # and 48-AIV chips. Vertical-acc 2-stage wins through M=20 (<=40 AIVs) and splits=1
        # beats Cube through M=40 (always leaving >=8 AIVs free) on 48-AIV; 40-AIV uses M<=24.
        default_aiv_cap = 48 if self._aiv_cores >= 56 else (40 if self._aiv_cores >= 48 else 24)
        self._aux_mhc_aiv_max_rows = (
            min(self.ascend_cfg.aux_aiv_cap, max(8, self._aiv_cores - 8))
            if self.ascend_cfg.aux_aiv_cap is not None and self._aiv_cores > 0
            else (
                self.ascend_cfg.aux_aiv_cap
                if self.ascend_cfg.aux_aiv_cap is not None
                else default_aiv_cap
            )
        )
        self._aux_mhc_allow_split = True
        self.shared_out_buf = torch.empty(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self._moe_y_pad_buf = (
            torch.zeros(
                (dp_max_r * self.num_experts_per_tok + 1, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if not (self._mega_moe_enabled and not self._cube_moe_enabled)
            else None
        )
        max_w_ext = 128 + max(self.num_spec_tokens, 256)
        self._w_offs_ext = torch.arange(max_w_ext, dtype=torch.int32, device=self.device)
        # Pre-allocate static KV gather workspace (covers seq-shared & per-row graph buckets;
        # ~82 MiB for 81,920 slots x 512 BF16) to avoid dynamic FIA gather allocations.
        gather_cap = max(81920, self.max_seqs * (max_w_ext + self.index_topk))
        self._mla_gather_kv_buf = torch.empty(
            (gather_cap, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self._mla_per_row_valid_i8 = torch.empty(
            (max(81920, 128 * (128 + max(self.index_topk, 640))),),
            dtype=torch.int8,
            device=self.device,
        )
        _ext_mix = (
            ascend_ops.get_ascend_ops_extension() if self.ascend_cfg.enable_ascendc_ops else None
        )
        self._mix_mla_enabled: bool = (
            self.ascend_cfg.enable_mix_mla
            and _ext_mix is not None
            and _ext_mix.has_mix_seq_shared_mla()
            and self.head_dim == 512
        )
        self._mix_sparse_prefill_enabled: bool = (
            self.ascend_cfg.enable_mix_sparse_prefill
            and _ext_mix is not None
            and _ext_mix.has_mix_sparse_prefill_mla()
            and self.head_dim == 512
        )
        self._indexer_topk_enabled: bool = (
            self.ascend_cfg.enable_indexer_topk
            and _ext_mix is not None
            and _ext_mix.has_indexer_topk_slots()
            and _ext_mix.has_indexer_relu_wsum()
            and self.index_topk <= 512
        )
        mix_ws_bytes = (
            max(
                64 * 1024 * 1024,
                ascend_ops.mix_seq_shared_mla_ws_bytes(max(self.max_seqs, 1), 640),
                ascend_ops.mix_sparse_prefill_mla_ws_bytes(min(self.local_heads, 64), 640),
            )
            if (self._mix_mla_enabled or self._mix_sparse_prefill_enabled)
            else 0
        )
        self._mla_mix_ws_buf: torch.Tensor | None = (
            torch.empty((mix_ws_bytes,), dtype=torch.uint8, device=self.device)
            if mix_ws_bytes > 0
            else None
        )

        # Device-resident & host-mirrored decode token / 3-token lookback state
        # (`STEP_FLAG_DEVICE_TOKENS` for depth-1 overlap with Rust master)
        self.slot_last_tok_npu = torch.zeros(self.max_seqs, dtype=torch.int32, device=self.device)
        self.slot_lb_npu = torch.full((self.max_seqs, 3), -1, dtype=torch.int32, device=self.device)
        self.next_lb_npu = torch.full((self.max_seqs, 3), -1, dtype=torch.int32, device=self.device)
        self.slots_npu = torch.zeros(self.max_seqs, dtype=torch.int64, device=self.device)
        self._slot_last_tok_cpu = np.zeros(self.max_seqs, dtype=np.int32)
        self._slot_lb_cpu = np.full((self.max_seqs, 3), -1, dtype=np.int32)
        self._has_cpu_engram = any(
            lw.engram is not None and lw.engram.embed_weight_u8.device.type == "cpu"
            for lw in self.layers
        )
        self._prev_launched_parity: int = -1
        self._prev_sample_slots: list[int] = []

        # Static host staging tensors for CPU-resident Engram lookup (zero NPU->CPU sync!)
        self._last_tok_cpu: torch.Tensor | None = None
        self._last_lb_cpu: torch.Tensor | None = None
        self._last_seq_ids_cpu: torch.Tensor | None = None
        self._last_rel_pos_cpu: torch.Tensor | None = None

        # Output double-buffered device/CPU staging for pipelined launch()/finish()
        self.dp_out_tokens_local = [
            torch.zeros((max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.dp_out_logprobs_local = [
            torch.zeros((max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.dp_out_packed_local = [
            torch.zeros((max_r, 4), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.dp_out_packed_all = [
            torch.zeros((dp_max_r, 4), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.out_tokens_npu = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.out_logprobs_npu = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.out_io_cpu_tokens = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self.out_io_cpu_logprobs = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._step_parity: int = 0
        self._captured_buckets: tuple[int, ...] = ()
        self._captured_verify_buckets: tuple[int, ...] = ()

        # Parity-double-buffered stochastic sampling & repetition-penalty staging buffers
        # so depth-1 runahead (`STEP_FLAG_NEXT_PREPUBLISHED`) never overwrites step t's
        # host/device sampling tensors while eager or graph decode step t is in flight.
        self._temp_cpu = [
            torch.zeros(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._top_p_cpu = [
            torch.ones(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._top_k_cpu = [torch.zeros(max_r, dtype=torch.int32, pin_memory=True) for _ in range(2)]
        self._seed_cpu = [torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)]
        self._temp_npu = [
            torch.zeros(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._top_p_npu = [
            torch.ones(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._top_k_npu = [
            torch.zeros(max_r, dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self._seed_npu = [
            torch.zeros(max_r, dtype=torch.int64, device=self.device) for _ in range(2)
        ]
        self._temp_np = [t.numpy() for t in self._temp_cpu]
        self._top_p_np = [t.numpy() for t in self._top_p_cpu]
        self._top_k_np = [t.numpy() for t in self._top_k_cpu]
        self._seed_np = [t.numpy() for t in self._seed_cpu]
        self._pen_slots_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._pen_pres_cpu = [
            torch.zeros(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._pen_freq_cpu = [
            torch.zeros(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._pen_reset_cpu = [
            torch.zeros(max_r, dtype=torch.uint8, pin_memory=True) for _ in range(2)
        ]
        self._pen_slots_npu = [
            torch.zeros(max_r, dtype=torch.int64, device=self.device) for _ in range(2)
        ]
        self._pen_pres_npu = [
            torch.zeros(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._pen_freq_npu = [
            torch.zeros(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._pen_reset_npu = [
            torch.zeros(max_r, dtype=torch.uint8, device=self.device) for _ in range(2)
        ]
        self._pen_slots_np = [t.numpy() for t in self._pen_slots_cpu]
        self._pen_pres_np = [t.numpy() for t in self._pen_pres_cpu]
        self._pen_freq_np = [t.numpy() for t in self._pen_freq_cpu]
        self._pen_reset_np = [t.numpy() for t in self._pen_reset_cpu]

        # Double-buffered pinned CPU staging buffers for async non_blocking=True H2D copies.
        # Prevents use-after-free when depth-1 runahead queues step t+1 H2D DMA behind
        # step t's NPUGraph replay before temporary numpy arrays would be garbage-collected.
        self._h2d_slots_cpu = [
            torch.zeros(self.max_seqs, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_tok_cpu = [
            torch.zeros(max_r, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_pos_cpu = [
            torch.zeros(max_r, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_row_seq_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_row_rel_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_row_comp_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_swa_write_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_mla_write_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_swa_bt_cpu = [
            torch.zeros((self.max_seqs, self.bt_width), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._h2d_mla_bt_cpu = [
            torch.zeros((self.max_seqs, self.bt_width), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._h2d_lb_cpu = [
            torch.zeros((self.max_seqs, 3), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_slot_lb_cpu = [
            torch.zeros((self.max_seqs, 3), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_sample_idx_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_samp_slots_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._sample_idx_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self._samp_slots_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)

    def _run_engram_layer(
        self,
        h_stream: torch.Tensor,
        eng: _AscendEngramWeights,
        *,
        rows: int,
        num_seqs: int,
        sp_slice: tuple[int, int] | None = None,
        is_image_mask: torch.Tensor | None = None,
    ) -> None:
        assert (
            self.engram_token_map_npu is not None
            and self.engram_mult_npu is not None
            and self.engram_primes_npu is not None
            and self.engram_offsets_npu is not None
            and self.engram_local_buf is not None
            and self.engram_red_buf is not None
            and self.engram_kv_buf is not None
        )
        if self.use_dp_attn and eng.embed_weight_u8.device.type != "cpu":
            assert (
                self.engram_tok_all_buf is not None
                and self.engram_lb_all_buf is not None
                and self.engram_seq_all_i32 is not None
                and self.engram_rel_all_i32 is not None
            )
            tot_rows = rows * self.dp_size
            loc_emb_all = self.engram_local_buf[:tot_rows]
            ascend_ops.engram_lookup_dequant_npu(
                self.engram_tok_all_buf[:tot_rows],
                self.engram_lb_all_buf[: num_seqs * self.dp_size],
                self.engram_seq_all_i32[:tot_rows].to(torch.int64),
                self.engram_rel_all_i32[:tot_rows].to(torch.int64),
                self.engram_token_map_npu,
                self.engram_mult_npu[eng.layer_hash_idx],
                self.engram_primes_npu[eng.layer_hash_idx],
                self.engram_offsets_npu[eng.layer_hash_idx],
                eng.embed_weight_u8,
                eng.embed_scale_u8,
                vocab_start_idx=eng.vocab_start_idx,
                vocab_end_idx=eng.vocab_end_idx,
                pad_compressed_id=self.engram_pad_comp_id,
                out=loc_emb_all,
            )
            red_emb_all = self.engram_red_buf[:tot_rows]
            self.comm.all_reduce_bf16(loc_emb_all, output=red_emb_all)
            dp_lo = self.dp_rank * rows
            red_emb = red_emb_all[dp_lo : dp_lo + rows]
        else:
            loc_emb = self.engram_local_buf[:rows]
            if eng.embed_weight_u8.device.type == "cpu":
                assert (
                    self._last_tok_cpu is not None
                    and self._last_lb_cpu is not None
                    and self._last_seq_ids_cpu is not None
                    and self._last_rel_pos_cpu is not None
                )
                cpu_emb = torch.empty((rows, 6144), dtype=torch.bfloat16, device="cpu")
                ascend_ops.engram_lookup_dequant_npu(
                    self._last_tok_cpu[:rows],
                    self._last_lb_cpu[:num_seqs],
                    self._last_seq_ids_cpu[:rows],
                    self._last_rel_pos_cpu[:rows],
                    self.engram_token_map_cpu,
                    self.engram_mult_cpu[eng.layer_hash_idx],
                    self.engram_primes_cpu[eng.layer_hash_idx],
                    self.engram_offsets_cpu[eng.layer_hash_idx],
                    eng.embed_weight_u8,
                    eng.embed_scale_u8,
                    vocab_start_idx=eng.vocab_start_idx,
                    vocab_end_idx=eng.vocab_end_idx,
                    pad_compressed_id=self.engram_pad_comp_id,
                    out=cpu_emb,
                )
                loc_emb.copy_(cpu_emb, non_blocking=True)
            else:
                ascend_ops.engram_lookup_dequant_npu(
                    self.token_ids_npu[:rows],
                    self.lookback_npu[:num_seqs],
                    self.row_seq_ids_npu[:rows],
                    self.row_rel_pos_npu[:rows],
                    self.engram_token_map_npu,
                    self.engram_mult_npu[eng.layer_hash_idx],
                    self.engram_primes_npu[eng.layer_hash_idx],
                    self.engram_offsets_npu[eng.layer_hash_idx],
                    eng.embed_weight_u8,
                    eng.embed_scale_u8,
                    vocab_start_idx=eng.vocab_start_idx,
                    vocab_end_idx=eng.vocab_end_idx,
                    pad_compressed_id=self.engram_pad_comp_id,
                    out=loc_emb,
                )
            red_emb = self.engram_red_buf[:rows]
            self.comm.all_reduce_bf16(loc_emb, output=red_emb)
        if sp_slice is not None:
            tok_beg, valid_sp = sp_slice
            if valid_sp > 0:
                kv_proj = self.engram_kv_buf[:valid_sp]
                ascend_ops.dense_bf16_gemm(
                    red_emb[tok_beg : tok_beg + valid_sp], eng.wkv_bf16.t(), out=kv_proj
                )
                if is_image_mask is not None:
                    kv_proj.masked_fill_(
                        is_image_mask[tok_beg : tok_beg + valid_sp].unsqueeze(1), 0.0
                    )
                ascend_ops.engram_gated_residual_npu(
                    h_stream[:valid_sp], kv_proj, eng.qk_prod_f32, norm_eps=self.norm_eps
                )
            return
        kv_proj = self.engram_kv_buf[:rows]
        ascend_ops.dense_bf16_gemm(red_emb, eng.wkv_bf16.t(), out=kv_proj)
        if is_image_mask is not None:
            kv_proj.masked_fill_(is_image_mask.unsqueeze(1), 0.0)
        ascend_ops.engram_gated_residual_npu(
            h_stream, kv_proj, eng.qk_prod_f32, norm_eps=self.norm_eps
        )

    def _run_compressor_and_indexer(
        self,
        lw: _AscendLayerWeights,
        x_norm: torch.Tensor | None,
        qr: torch.Tensor,
        *,
        rows: int,
        num_seqs: int,
        max_seq_len_bound: int,
        uniform_width: int,
        qsl_np: np.ndarray | None,
        candidates_mask: torch.Tensor | None,
        mixed_spec: tuple[int, int, int, int] | None = None,
        skip_topk_fill: bool = False,
        comp_cr2_ctx: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None = None,
        allow_flash_on_demand: bool = False,
        qx_in: torch.Tensor | None = None,
        sx_in: torch.Tensor | None = None,
        idx_k_seq_cache: dict[tuple[int, int, int], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Run optional Compressor (`cr=2`/`cr=1`) + DSA Sparse Indexer (`index_topk=512`),
        updating `self.shared_full_topk_buf[:rows, 128:640]` with zero AiCPU fallbacks."""
        cr = lw.compress_ratio
        kv_src = lw.kv_src_idx
        lat_pp = self.mla_lat_per_page[kv_src]
        pos_i32 = self.positions_npu[:rows]
        mla_pages = self.mla_write_pages_npu[:rows]
        hot_mla_pages = self._remap_mla_pages_npu(mla_pages)
        valid_write = mla_pages > 0

        comp = lw.compressor
        latent: torch.Tensor | None = None
        group_pos_i32: torch.Tensor | None = None
        mla_in_page_slots: torch.Tensor | None = None
        idx_in_page_slots: torch.Tensor | None = None
        fused_comp_scatter_done = False

        if comp is not None:
            assert x_norm is not None
            if cr == 1:
                lat_buf = self.comp_lat_buf[:rows]
                ascend_ops.dense_bf16_gemm(x_norm, comp.wkv_weight.t(), out=lat_buf)
                group_pos_i32 = pos_i32
                idx_in_page_slots = torch.where(
                    valid_write,
                    mla_pages * 128 + (pos_i32 % 128).to(torch.int64),
                    torch.zeros_like(mla_pages),
                )
                mla_in_page_slots = (
                    idx_in_page_slots
                    if self.flash_offload is None
                    else torch.where(
                        hot_mla_pages > 0,
                        hot_mla_pages * 128 + (pos_i32 % 128).to(torch.int64),
                        torch.zeros_like(hot_mla_pages),
                    )
                )
                ext_cr1 = (
                    ascend_ops.get_ascend_ops_extension()
                    if self.ascend_cfg.enable_ascendc_ops
                    else None
                )
                if (
                    ext_cr1 is None
                    and rows >= 1
                    and self.head_dim in (128, 256, 512)
                    and self.rope_dim == 64
                    and lat_buf.dtype == torch.bfloat16
                    and lat_buf.is_contiguous()
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_kv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        need_lat_norm = lw.indexer is not None and lw.indexer.owns_k
                        triton_kv_norm_rope_scatter(
                            lat_buf,
                            comp.norm_weight,
                            self.comp_cos_sin_npu,
                            group_pos_i32,
                            mla_in_page_slots,
                            self.kv_arena,
                            arena_base=self.mla_arena_base[kv_src],
                            norm_eps=self.norm_eps,
                            norm_out=lat_buf if need_lat_norm else None,
                            arena_scale=self.kv_arena_scale,
                        )
                        latent = lat_buf
                        fused_comp_scatter_done = True
                if not fused_comp_scatter_done:
                    ascend_ops.rmsnorm_bf16(
                        lat_buf, comp.norm_weight, eps=self.norm_eps, out=lat_buf
                    )
                    latent = lat_buf
            else:
                assert comp.wgate_weight is not None and self.comp_even_state is not None
                ext_comp = (
                    ascend_ops.get_ascend_ops_extension()
                    if self.ascend_cfg.enable_ascendc_ops
                    else None
                )
                fused_cr2_done = False
                sc_dim_w = int(comp.wgate_weight.shape[0]) if comp.wgate_weight is not None else 1
                expected_wboth_cols = 1024 if sc_dim_w == self.head_dim else 528
                if (
                    ext_comp is not None
                    and self.kv_arena.dtype == torch.bfloat16
                    and comp_cr2_ctx is not None
                    and comp.wboth_bf16_t is not None
                    and sc_dim_w in (1, self.head_dim)
                    and comp.wboth_bf16_t.shape[1] == expected_wboth_cols
                ):
                    (
                        ring_idx,
                        _is_even,
                        _is_odd,
                        group_pos_i32,
                        mla_in_page_slots,
                        idx_in_page_slots,
                        even_cs_pre,
                        _odd_cs_pre,
                        _prev_rows_pre,
                        _is_seq_start_pre,
                    ) = comp_cr2_ctx
                    assert even_cs_pre is not None
                    c_both_bf16 = ascend_ops.dense_bf16_gemm(x_norm, comp.wboth_bf16_t)
                    lat_buf = self.comp_lat_buf[:rows]
                    ext_comp.comp_cr2_pool_norm_rope_scatter(
                        c_both_bf16,
                        self.comp_even_state[comp.comp_idx],
                        comp.norm_weight,
                        self.comp_cos_sin_npu,
                        group_pos_i32,
                        mla_in_page_slots,
                        self.row_comp_slots_npu[:rows],
                        ring_idx,
                        even_cs_pre,
                        self.row_rel_pos_npu[:rows],
                        lat_buf,
                        self.kv_arena,
                        sc_dim=sc_dim_w,
                        mla_arena_base=self.mla_arena_base[kv_src],
                        eps=self.norm_eps,
                    )
                    latent = lat_buf
                    fused_cr2_done = True
                else:
                    if comp.wboth_bf16_t is not None:
                        c_both = torch.matmul(x_norm, comp.wboth_bf16_t).float()
                        c_kv = c_both[:, : self.head_dim]
                        c_sc = c_both[:, self.head_dim : self.head_dim + sc_dim_w]
                    else:
                        x_f32 = x_norm.float()
                        c_kv = torch.matmul(x_f32, comp.wkv_weight.t())
                        c_sc = torch.matmul(x_f32, comp.wgate_weight.t())
                    c_slots = self.row_comp_slots_npu[:rows]
                    sc_dim = int(c_sc.shape[-1])
                    state = self.comp_even_state[comp.comp_idx]
                    if comp_cr2_ctx is not None:
                        (
                            ring_idx,
                            is_even,
                            is_odd,
                            group_pos_i32,
                            mla_in_page_slots,
                            idx_in_page_slots,
                            even_cs_pre,
                            odd_cs_pre,
                            prev_rows_pre,
                            is_seq_start_pre,
                        ) = comp_cr2_ctx
                        if prev_rows_pre is not None and is_seq_start_pre is not None:
                            prev_kv = c_kv.index_select(0, prev_rows_pre)
                            prev_sc = c_sc.index_select(0, prev_rows_pre)
                            prev_kv = torch.where(
                                is_seq_start_pre, state[c_slots, ring_idx, 0], prev_kv
                            )
                            prev_sc = torch.where(
                                is_seq_start_pre, state[c_slots, ring_idx, 1, :sc_dim], prev_sc
                            )
                            assert even_cs_pre is not None
                            state[even_cs_pre, ring_idx, 0] = c_kv
                            state[even_cs_pre, ring_idx, 1] = c_sc
                        else:
                            assert even_cs_pre is not None and odd_cs_pre is not None
                            state[even_cs_pre, ring_idx, 0] = c_kv
                            state[even_cs_pre, ring_idx, 1] = c_sc
                            prev_kv = state[odd_cs_pre, ring_idx, 0]
                            prev_sc = state[odd_cs_pre, ring_idx, 1, :sc_dim]
                    else:
                        ring_idx = ((pos_i32 // 2) & 7).to(torch.int64)
                        is_even = ((pos_i32 & 1) == 0) & valid_write
                        is_odd = ((pos_i32 & 1) == 1) & valid_write
                        if mixed_spec is not None:
                            v_b_m, v_w_m, p_b_m, p_w_m = mixed_spec
                            v_rows_m = v_b_m * v_w_m
                            prev_rows = (
                                torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                            ).clamp(min=0)
                            prev_kv = c_kv.index_select(0, prev_rows)
                            prev_sc = c_sc.index_select(0, prev_rows)
                            is_seq_start = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                            prev_kv = torch.where(
                                is_seq_start, state[c_slots, ring_idx, 0], prev_kv
                            )
                            prev_sc = torch.where(
                                is_seq_start, state[c_slots, ring_idx, 1, :sc_dim], prev_sc
                            )
                            seq_max_pos_p = (
                                pos_i32[v_rows_m:]
                                .view(p_b_m, p_w_m)
                                .amax(dim=1, keepdim=True)
                                .expand(p_b_m, p_w_m)
                                .reshape(-1)
                            )
                            is_tail_even_p = is_even[v_rows_m:] & (
                                pos_i32[v_rows_m:] >= (seq_max_pos_p - 1)
                            )
                            is_write_even = torch.cat((is_even[:v_rows_m], is_tail_even_p), dim=0)
                            even_cs = torch.where(is_write_even, c_slots, torch.zeros_like(c_slots))
                            state[even_cs, ring_idx, 0] = c_kv
                            state[even_cs, ring_idx, 1] = c_sc
                        elif 1 <= uniform_width <= 16:
                            even_cs = torch.where(is_even, c_slots, torch.zeros_like(c_slots))
                            state[even_cs, ring_idx, 0] = c_kv
                            state[even_cs, ring_idx, 1] = c_sc
                            odd_cs = torch.where(is_odd, c_slots, torch.zeros_like(c_slots))
                            prev_kv = state[odd_cs, ring_idx, 0]
                            prev_sc = state[odd_cs, ring_idx, 1, :sc_dim]
                        elif uniform_width > 16:
                            prev_rows = (
                                torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                            ).clamp(min=0)
                            prev_kv = c_kv.index_select(0, prev_rows)
                            prev_sc = c_sc.index_select(0, prev_rows)
                            # Replace sequence-start row (rel_pos == 0) with carried-over even state
                            is_seq_start = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                            start_kv = state[c_slots, ring_idx, 0]
                            start_sc = state[c_slots, ring_idx, 1, :sc_dim]
                            prev_kv = torch.where(is_seq_start, start_kv, prev_kv)
                            prev_sc = torch.where(is_seq_start, start_sc, prev_sc)
                            # Persist only the final even token per sequence (at most 1 per seq ->
                            # zero ring_idx collision and 100% NPUGraph-capturable for any q_len <= width)
                            seq_max_pos = (
                                pos_i32.view(num_seqs, uniform_width)
                                .amax(dim=1, keepdim=True)
                                .expand(num_seqs, uniform_width)
                                .reshape(-1)
                            )
                            is_tail_even = is_even & (pos_i32 >= (seq_max_pos - 1))
                            even_cs = torch.where(is_tail_even, c_slots, torch.zeros_like(c_slots))
                            state[even_cs, ring_idx, 0] = c_kv
                            state[even_cs, ring_idx, 1] = c_sc
                        else:
                            assert qsl_np is not None
                            prev_rows = (
                                torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                            ).clamp(min=0)
                            prev_kv = c_kv.index_select(0, prev_rows)
                            prev_sc = c_sc.index_select(0, prev_rows)
                            for s_i in range(num_seqs):
                                s_beg = int(qsl_np[s_i])
                                s_end = int(qsl_np[s_i + 1])
                                if s_end <= s_beg:
                                    continue
                                prev_kv[s_beg] = state[c_slots[s_beg], ring_idx[s_beg], 0]
                                prev_sc[s_beg] = state[c_slots[s_beg], ring_idx[s_beg], 1, :sc_dim]
                                tail_lo = max(s_beg, s_end - 2)
                                for tr in range(tail_lo, s_end):
                                    p_tr = pos_i32[tr]
                                    ev_tr = ((p_tr & 1) == 0) & valid_write[tr]
                                    d_cs = torch.where(
                                        ev_tr, c_slots[tr], torch.zeros_like(c_slots[tr])
                                    )
                                    state[d_cs, ring_idx[tr], 0] = c_kv[tr]
                                    state[d_cs, ring_idx[tr], 1] = c_sc[tr]
                        group_pos_i32 = (pos_i32 - 1).clamp(min=0)
                        idx_in_page_slots = torch.where(
                            is_odd,
                            mla_pages * lat_pp + ((group_pos_i32 % 128) // 2).to(torch.int64),
                            torch.zeros_like(mla_pages),
                        )
                        mla_in_page_slots = (
                            idx_in_page_slots
                            if self.flash_offload is None
                            else torch.where(
                                ((pos_i32 & 1) == 1) & (hot_mla_pages > 0),
                                hot_mla_pages * lat_pp
                                + ((group_pos_i32 % 128) // 2).to(torch.int64),
                                torch.zeros_like(hot_mla_pages),
                            )
                        )

                    w1 = torch.sigmoid(c_sc - prev_sc)
                    pooled = torch.lerp(prev_kv, c_kv, w1).to(torch.bfloat16)
                    lat_buf = self.comp_lat_buf[:rows]
                    if (
                        rows >= 1
                        and self.head_dim in (128, 256, 512)
                        and self.rope_dim == 64
                        and pooled.is_contiguous()
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            is_triton_mhc_available,
                            triton_kv_norm_rope_scatter,
                        )

                        if is_triton_mhc_available():
                            assert group_pos_i32 is not None and mla_in_page_slots is not None
                            need_lat_norm = lw.indexer is not None and lw.indexer.owns_k
                            triton_kv_norm_rope_scatter(
                                pooled,
                                comp.norm_weight,
                                self.comp_cos_sin_npu,
                                group_pos_i32,
                                mla_in_page_slots,
                                self.kv_arena,
                                arena_base=self.mla_arena_base[kv_src],
                                norm_eps=self.norm_eps,
                                norm_out=lat_buf if need_lat_norm else None,
                                arena_scale=self.kv_arena_scale,
                            )
                            latent = lat_buf
                            fused_cr2_done = True
                    if not fused_cr2_done:
                        ascend_ops.rmsnorm_bf16(
                            pooled, comp.norm_weight, eps=self.norm_eps, out=lat_buf
                        )
                        latent = lat_buf

        # Store Indexer K before rotating `latent` for MLA
        idx = lw.indexer
        if idx is not None and idx.owns_k and latent is not None:
            assert (
                idx.wk_bf16 is not None
                and idx.k_norm_weight is not None
                and group_pos_i32 is not None
                and idx_in_page_slots is not None
            )
            k_lat = (
                ascend_ops.dense_bf16_gemm(latent, idx.wk_bf16)
                if idx.wk_bf16.shape[0] == self.head_dim
                else ascend_ops.dense_bf16_gemm(latent, idx.wk_bf16.t())
            )
            ext_idx = (
                ascend_ops.get_ascend_ops_extension()
                if self.ascend_cfg.enable_ascendc_ops
                else None
            )
            if ext_idx is not None:
                ext_idx.kv_norm_rope_scatter(
                    k_lat,
                    idx.k_norm_weight,
                    self.comp_cos_sin_npu,
                    group_pos_i32,
                    idx_in_page_slots,
                    self.indexer_k_cache[kv_src],
                    arena_base=0,
                    eps=self.norm_eps,
                )
            else:
                fused_idx_k_done = False
                if (
                    rows >= 1
                    and self.index_head_dim in (128, 256, 512)
                    and self.rope_dim == 64
                    and k_lat.dtype == torch.bfloat16
                    and k_lat.is_contiguous()
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_kv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        triton_kv_norm_rope_scatter(
                            k_lat,
                            idx.k_norm_weight,
                            self.comp_cos_sin_npu,
                            group_pos_i32,
                            idx_in_page_slots,
                            self.indexer_k_cache[kv_src],
                            arena_base=0,
                            norm_eps=self.norm_eps,
                        )
                        fused_idx_k_done = True
                if not fused_idx_k_done:
                    ascend_ops.rmsnorm_bf16(k_lat, idx.k_norm_weight, eps=self.norm_eps, out=k_lat)
                    ascend_ops.apply_rope_inplace(
                        k_lat.unsqueeze(1),
                        self.comp_cos_sin_npu,
                        group_pos_i32,
                        rope_dim=self.rope_dim,
                        inverse=False,
                    )
                    self.indexer_k_cache[kv_src].view(-1, self.index_head_dim).index_copy_(
                        0, idx_in_page_slots, k_lat
                    )

        # Rotate `latent` and store into unified `kv_arena`
        if (
            comp is not None
            and latent is not None
            and not fused_comp_scatter_done
            and not (cr > 1 and fused_cr2_done)
        ):
            assert group_pos_i32 is not None and mla_in_page_slots is not None
            ascend_ops.apply_rope_inplace(
                latent.unsqueeze(1),
                self.comp_cos_sin_npu,
                group_pos_i32,
                rope_dim=self.rope_dim,
                inverse=False,
            )
            arena_mla_slots = self.mla_arena_base[kv_src] + mla_in_page_slots
            if self.kv_arena_scale is not None:
                ascend_ops.quant_scatter_fp8_kv_rows(
                    latent, arena_mla_slots, self.kv_arena, self.kv_arena_scale
                )
            else:
                self.kv_arena.view(-1, self.head_dim).index_copy_(0, arena_mla_slots, latent)

        if idx is None:
            return candidates_mask

        assert self.idx_q_buf is not None and self.idx_weights_buf is not None
        max_c = max_seq_len_bound // max(cr, 1)
        if max_c <= 0:
            self.shared_full_topk_buf[:rows, 128:] = -1
            return None if idx.is_candidate_source else candidates_mask

        pages_needed = min(self.bt_width, (max_c + lat_pp - 1) // lat_pp)
        eff_max_c = min(max_c, pages_needed * lat_pp)
        if eff_max_c <= self.index_topk:
            if skip_topk_fill:
                return None if idx.is_candidate_source else candidates_mask
            # Bit-exact fast path: when eff_max_c <= index_topk (512), every reachable
            # compressed token [0, comp_lens) is selected regardless of indexer scores
            # (k_pick == eff_max_c and num_blk <= candidate_topk_blocks). Skip redundant
            # q_idx/w_idx matmuls, RoPE, k_pages gather, bmm, HCCL all_reduce_f32, topk,
            # and sort while keeping indexer_k_cache fully populated above.
            comp_lens = (pos_i32 + 1) // max(cr, 1)
            if self._indexer_topk_enabled and self.flash_offload is None:
                ext_idx = ascend_ops.get_ascend_ops_extension()
                assert ext_idx is not None
                ext_idx.indexer_topk_slots_f32(
                    None,
                    None,
                    comp_lens,
                    self.row_seq_ids_npu[:rows],
                    self.mla_bt_npu,
                    self.shared_full_topk_buf[:rows],
                    n_c=eff_max_c,
                    lat_pp=lat_pp,
                    mla_arena_base=self.mla_arena_base[kv_src],
                    out_col_off=128,
                    topk=self.index_topk,
                )
                return None if idx.is_candidate_source else candidates_mask
            c_offs = self._comp_arange_npu[:eff_max_c]
            valid_pick = c_offs[None, :] < comp_lens[:, None]
            seq_ids_2d = self.row_seq_ids_npu[:rows, None]
            phys_mla_p = self._remap_mla_pages_npu(
                ascend_ops.gather_bt_2d(self.mla_bt_npu, seq_ids_2d, (c_offs // lat_pp)[None, :])
            )
            mla_slots = (
                self.mla_arena_base[kv_src] + phys_mla_p * lat_pp + (c_offs % lat_pp)[None, :]
            )
            picked_slots = torch.where(valid_pick & (phys_mla_p > 0), mla_slots, -1)
            self.shared_full_topk_buf[:rows, 128 : 128 + eff_max_c] = picked_slots
            if eff_max_c < self.index_topk:
                self.shared_full_topk_buf[:rows, 128 + eff_max_c : 128 + self.index_topk] = -1
            return None if idx.is_candidate_source else candidates_mask

        if idx.wq_b_mxfp8 is not None and idx.wq_b_mxfp8_sf is not None:
            q_idx = ascend_ops.dense_mxfp8_gemm(qr, idx.wq_b_mxfp8, idx.wq_b_mxfp8_sf).view(
                rows, self.index_local_heads, self.index_head_dim
            )
        else:
            q_idx_flat = self.idx_q_buf[:rows].view(rows, -1)
            ascend_ops.dense_bf16_gemm(qr, idx.wq_b_bf16.t(), out=q_idx_flat)
            q_idx = q_idx_flat.view(rows, self.index_local_heads, self.index_head_dim)
        ascend_ops.apply_rope_inplace(
            q_idx,
            self.comp_cos_sin_npu,
            pos_i32,
            rope_dim=self.rope_dim,
            inverse=False,
        )
        w_idx = self.idx_weights_buf[:rows]
        if x_norm is not None:
            ascend_ops.dense_bf16_gemm(x_norm, idx.weights_proj_bf16.t(), out=w_idx)
        else:
            assert qx_in is not None and sx_in is not None
            x_idx = qx_in.to(torch.bfloat16) * sx_in.to(torch.bfloat16).unsqueeze(-1)
            ascend_ops.dense_bf16_gemm(x_idx, idx.weights_proj_bf16.t(), out=w_idx)

        is_capturing = self.device.type == "npu" and torch.npu.is_current_stream_capturing()
        k_cache_key = (kv_src, pages_needed, eff_max_c)
        k_seq = (
            idx_k_seq_cache.get(k_cache_key)
            if (idx_k_seq_cache is not None and not is_capturing)
            else None
        )
        if k_seq is None:
            k_pages = self.indexer_k_cache[kv_src].index_select(
                0, self.mla_bt_npu[:num_seqs, :pages_needed].reshape(-1).to(torch.int64)
            )
            k_seq = k_pages.view(num_seqs, pages_needed * lat_pp, self.index_head_dim)[
                :, :eff_max_c, :
            ]
            if idx_k_seq_cache is not None and not is_capturing:
                idx_k_seq_cache.clear()
                idx_k_seq_cache[k_cache_key] = k_seq

        ext_idx = ascend_ops.get_ascend_ops_extension() if self._indexer_topk_enabled else None
        # Cap intermediate BF16 `[q_tile, index_local_heads, eff_max_c]` Indexer score buffers to
        # <= 512 MiB (`q_tile * eff_max_c <= 16,777,216`) during eager 32K/64K+ prefill so 64K
        # chunks (`2048 x 65536` -> 4.0 GiB un-tiled) never exhaust HBM headroom.
        max_idx_score_elems = 16_777_216
        if uniform_width >= 1:
            if (
                not is_capturing
                and ext_idx is None
                and num_seqs * uniform_width * eff_max_c > max_idx_score_elems
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_indexer_relu_wsum_bf16,
                )

                use_triton_u = self.device.type == "npu" and is_triton_mhc_available()
                scores_local = torch.empty(
                    (rows, eff_max_c), dtype=torch.float32, device=self.device
                )
                w_tile = max(64, ((max_idx_score_elems // max(eff_max_c, 1)) // 64) * 64)
                for s_i in range(num_seqs):
                    base_r = s_i * uniform_width
                    for w0 in range(0, uniform_width, w_tile):
                        w1 = min(uniform_width, w0 + w_tile)
                        r0 = base_r + w0
                        r1 = base_r + w1
                        q_sub_u = q_idx[r0:r1].reshape(-1, self.index_head_dim)
                        raw_sub_u = torch.matmul(q_sub_u, k_seq[s_i].t()).view(
                            w1 - w0, self.index_local_heads, eff_max_c
                        )
                        if use_triton_u and (w1 - w0) >= 1:
                            triton_indexer_relu_wsum_bf16(
                                raw_sub_u,
                                w_idx[r0:r1].contiguous(),
                                scores_local,
                                weight_scale=self.index_weight_scale,
                                out_row_off=r0,
                            )
                        else:
                            w_sc_u = w_idx[r0:r1].float() * self.index_weight_scale
                            scores_local[r0:r1] = (
                                raw_sub_u.float().relu_() * w_sc_u.unsqueeze(-1)
                            ).sum(dim=1)
            else:
                q_bmm = q_idx.view(
                    num_seqs, uniform_width * self.index_local_heads, self.index_head_dim
                )
                raw_sc = torch.bmm(q_bmm, k_seq.transpose(1, 2)).view(
                    rows, self.index_local_heads, eff_max_c
                )
                if ext_idx is not None:
                    scores_local = torch.empty(
                        (rows, eff_max_c), dtype=torch.float32, device=self.device
                    )
                    ext_idx.indexer_relu_wsum_bf16(
                        raw_sc,
                        w_idx,
                        scores_local,
                        weight_scale=self.index_weight_scale,
                    )
                else:
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_indexer_relu_wsum_bf16,
                    )

                    if self.device.type == "npu" and is_triton_mhc_available():
                        scores_local = torch.empty(
                            (rows, eff_max_c), dtype=torch.float32, device=self.device
                        )
                        triton_indexer_relu_wsum_bf16(
                            raw_sc,
                            w_idx,
                            scores_local,
                            weight_scale=self.index_weight_scale,
                        )
                    else:
                        w_scaled_f32 = w_idx.float() * self.index_weight_scale
                        scores_local = (raw_sc.float().relu_() * w_scaled_f32.unsqueeze(-1)).sum(
                            dim=1
                        )
        else:
            assert qsl_np is not None
            scores_local = torch.zeros((rows, eff_max_c), dtype=torch.float32, device=self.device)
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_indexer_relu_wsum_bf16,
            )

            use_triton_idx = (
                ext_idx is None and self.device.type == "npu" and is_triton_mhc_available()
            )
            w_scaled_f32 = (
                None if ext_idx is not None else (w_idx.float() * self.index_weight_scale)
            )
            r_tile = (
                max(64, ((max_idx_score_elems // max(eff_max_c, 1)) // 64) * 64)
                if (not is_capturing and ext_idx is None)
                else max(rows, 1)
            )
            for s_i in range(num_seqs):
                s_beg = int(qsl_np[s_i])
                s_end = int(qsl_np[s_i + 1])
                if s_end <= s_beg:
                    continue
                for r0 in range(s_beg, s_end, r_tile):
                    r1 = min(s_end, r0 + r_tile)
                    q_sub = q_idx[r0:r1].reshape(-1, self.index_head_dim)
                    raw_sub = torch.matmul(q_sub, k_seq[s_i].t()).view(
                        r1 - r0, self.index_local_heads, eff_max_c
                    )
                    if ext_idx is not None:
                        ext_idx.indexer_relu_wsum_bf16(
                            raw_sub,
                            w_idx[r0:r1],
                            scores_local[r0:r1],
                            weight_scale=self.index_weight_scale,
                        )
                    elif (
                        use_triton_idx
                        and (r1 - r0) >= 1
                        and raw_sub.dtype == torch.bfloat16
                        and raw_sub.is_contiguous()
                    ):
                        triton_indexer_relu_wsum_bf16(
                            raw_sub,
                            w_idx[r0:r1].contiguous(),
                            scores_local,
                            weight_scale=self.index_weight_scale,
                            out_row_off=r0,
                        )
                    else:
                        assert w_scaled_f32 is not None
                        scores_local[r0:r1] = (
                            raw_sub.float().relu_() * w_scaled_f32[r0:r1].unsqueeze(-1)
                        ).sum(dim=1)

        scores_red = scores_local
        self.tp_comm.all_reduce_f32(scores_red, output=scores_red)

        comp_lens = (pos_i32 + 1) if cr <= 1 else ((pos_i32 + 1) // cr)

        need_cand_blocks = False
        if idx.is_candidate_source:
            num_blk = (eff_max_c + self.candidate_block_size - 1) // self.candidate_block_size
            if num_blk <= self.candidate_topk_blocks:
                candidates_mask = None
            else:
                need_cand_blocks = True

        use_ext_idx = ext_idx is not None and self.flash_offload is None
        if use_ext_idx and not need_cand_blocks:
            cand_arg = (
                candidates_mask if (idx.uses_candidates and candidates_mask is not None) else None
            )
            assert ext_idx is not None
            ext_idx.indexer_topk_slots_f32(
                scores_red,
                cand_arg,
                comp_lens,
                self.row_seq_ids_npu[:rows],
                self.mla_bt_npu,
                self.shared_full_topk_buf[:rows],
                n_c=eff_max_c,
                lat_pp=lat_pp,
                mla_arena_base=self.mla_arena_base[kv_src],
                out_col_off=128,
                topk=self.index_topk,
            )
            return candidates_mask

        c_offs = self._comp_arange_npu[:eff_max_c]
        scores_red.masked_fill_(c_offs[None, :] >= comp_lens[:, None], -1.0e30)
        scores_masked = scores_red

        if need_cand_blocks:
            bs = self.candidate_block_size
            full_b = eff_max_c // bs
            if full_b * bs == eff_max_c:
                blk_sc = scores_masked.view(rows, full_b, bs).amax(dim=-1)
            else:
                head_sc = (
                    scores_masked[:, : full_b * bs].view(rows, full_b, bs).amax(dim=-1)
                    if full_b > 0
                    else None
                )
                tail_sc = scores_masked[:, full_b * bs : eff_max_c].amax(dim=-1, keepdim=True)
                blk_sc = torch.cat((head_sc, tail_sc), dim=-1) if head_sc is not None else tail_sc
            last_blk = ((comp_lens - 1).clamp(min=0)) // bs
            b_idx = self._comp_arange_npu[: blk_sc.shape[1]]
            blk_sc = torch.where(b_idx[None, :] == last_blk[:, None], 1.0e30, blk_sc)
            top_b = blk_sc.topk(self.candidate_topk_blocks, dim=-1)
            # Use float32 scatter_ to avoid Ascend 910C AiCPU bool.scatter_ fallback!
            keep_f32 = torch.zeros_like(blk_sc, dtype=torch.float32).scatter_(
                -1, top_b.indices, (top_b.values > -1.0e29).to(torch.float32)
            )
            if use_ext_idx:
                candidates_mask = (
                    (keep_f32 > 0.5)
                    .unsqueeze(-1)
                    .expand(-1, -1, bs)
                    .reshape(rows, -1)[:, :eff_max_c]
                )
                assert ext_idx is not None
                ext_idx.indexer_topk_slots_f32(
                    scores_red,
                    None,
                    comp_lens,
                    self.row_seq_ids_npu[:rows],
                    self.mla_bt_npu,
                    self.shared_full_topk_buf[:rows],
                    n_c=eff_max_c,
                    lat_pp=lat_pp,
                    mla_arena_base=self.mla_arena_base[kv_src],
                    out_col_off=128,
                    topk=self.index_topk,
                )
                return candidates_mask
            # Store compact `[rows, num_blk]` drop mask (`256x` smaller than expanded `[rows, eff_max_c]`)
            candidates_mask = keep_f32 <= 0.5
        elif idx.uses_candidates and candidates_mask is not None:
            bs = self.candidate_block_size
            num_cand_cols = int(candidates_mask.shape[1])
            if num_cand_cols * bs >= eff_max_c and num_cand_cols < eff_max_c:
                full_b = min(eff_max_c // bs, num_cand_cols)
                if full_b > 0:
                    scores_masked[:, : full_b * bs].view(rows, full_b, bs).masked_fill_(
                        candidates_mask[:, :full_b, None], -1.0e20
                    )
                if full_b * bs < eff_max_c and full_b < num_cand_cols:
                    scores_masked[:, full_b * bs : eff_max_c].masked_fill_(
                        candidates_mask[:, full_b : full_b + 1], -1.0e20
                    )
            else:
                scores_masked.masked_fill_(~candidates_mask[:, :eff_max_c], -1.0e20)

        k_pick = min(self.index_topk, eff_max_c)
        top_vals, top_c = scores_masked.topk(k_pick, dim=-1, sorted=False)
        # Sort in float32 to hit Ascend 910C AI Core Sort32 (int64 sort falls back to AiCPU!)
        top_c_f32, perm = top_c.to(torch.float32).sort(dim=-1)
        top_c_i32 = top_c_f32.to(torch.int32)
        top_vals_sorted = top_vals.gather(1, perm)
        valid_pick = (top_c_i32 < comp_lens[:, None]) & (top_vals_sorted > -1.0e19)

        seq_ids_2d = self.row_seq_ids_npu[:rows, None]
        logical_mla_p = ascend_ops.gather_bt_2d(self.mla_bt_npu, seq_ids_2d, top_c_i32 // lat_pp)
        if self.flash_offload is not None and self._flash_page_hits_npu is not None:
            is_first_mla_idx = (
                bool(self.kv_source_layers) and lw.layer_id == self.kv_source_layers[0]
            )
            if is_first_mla_idx or idx.is_candidate_source:
                valid_lp_i64 = (
                    torch.where(valid_pick, logical_mla_p, torch.zeros_like(logical_mla_p))
                    .reshape(-1)
                    .to(torch.int64)
                    .clamp(min=0, max=self.num_kv_pages + 1)
                )
                active_row_f32 = (mla_pages > 0).to(torch.float32)[:, None]
                tok_prob = torch.softmax(top_vals_sorted.clamp(min=-1.0e10), dim=-1)
                tok_w_f32 = torch.where(
                    valid_pick,
                    active_row_f32 * (0.05 + 32.0 * tok_prob),
                    torch.zeros_like(tok_prob),
                ).reshape(-1)
                self._flash_page_hits_npu.scatter_add_(0, valid_lp_i64, tok_w_f32)
                if allow_flash_on_demand:
                    self.flash_offload.ensure_eager_topk_resident(self._flash_page_hits_npu)
                if idx.is_candidate_source or (
                    self.candidate_source_layer < 0 and is_first_mla_idx
                ):
                    assert self._flash_page_hits_cpu is not None
                    self._flash_page_hits_cpu.copy_(self._flash_page_hits_npu, non_blocking=True)
        phys_mla_p = self._remap_mla_pages_npu(logical_mla_p)
        mla_slots = self.mla_arena_base[kv_src] + phys_mla_p * lat_pp + (top_c_i32 % lat_pp)
        picked_slots = torch.where(valid_pick & (phys_mla_p > 0), mla_slots, -1)
        self.shared_full_topk_buf[:rows, 128 : 128 + k_pick] = picked_slots
        if k_pick < self.index_topk:
            self.shared_full_topk_buf[:rows, 128 + k_pick : 128 + self.index_topk] = -1
        return candidates_mask

    def _remap_mla_pages_npu(self, logical_pages: torch.Tensor) -> torch.Tensor:
        """Translate `1`-based logical MLA page IDs to HBM Hot-Cache slots in O(1)."""
        if self.flash_offload is None:
            return logical_pages
        flat_idx = logical_pages.clamp(min=0, max=self.num_kv_pages + 1).reshape(-1).to(torch.int64)
        hot_flat = self.flash_offload.logical_to_hot_npu.index_select(0, flat_idx).clamp(min=0)
        if logical_pages.dtype != torch.int32:
            hot_flat = hot_flat.to(logical_pages.dtype)
        return hot_flat.view_as(logical_pages)

    def _forward_backbone(
        self,
        *,
        rows: int,
        num_seqs: int = 0,
        max_seq_len_bound: int = 128,
        uniform_width: int = 1,
        qsl_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        is_multimodal: bool = False,
        mixed_spec: tuple[int, int, int, int] | None = None,
        allow_flash_on_demand: bool = False,
    ) -> torch.Tensor:
        """Run all 40 DeepSeek-V4.1-Flash layers on Ascend 910C and return `final_hidden`."""
        eff_num_seqs = rows if num_seqs <= 0 else num_seqs
        if self.use_dp_attn and self.has_engram and not self._has_cpu_engram:
            assert (
                self.engram_tok_all_buf is not None
                and self.engram_lb_all_buf is not None
                and self.engram_seq_all_i32 is not None
                and self.engram_rel_all_i32 is not None
            )
            self.dp_comm.all_gather_i32(
                self.token_ids_npu[:rows], output=self.engram_tok_all_buf[: self.dp_size * rows]
            )
            self.dp_comm.all_gather_i32(
                self.lookback_npu[:eff_num_seqs],
                output=self.engram_lb_all_buf[: self.dp_size * eff_num_seqs],
            )
            local_seq_i32 = (self.row_seq_ids_npu[:rows] + self.dp_rank * eff_num_seqs).to(
                torch.int32
            )
            self.dp_comm.all_gather_i32(
                local_seq_i32, output=self.engram_seq_all_i32[: self.dp_size * rows]
            )
            self.dp_comm.all_gather_i32(
                self.row_rel_pos_npu[:rows].to(torch.int32),
                output=self.engram_rel_all_i32[: self.dp_size * rows],
            )
        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        _has_triton_mhc = is_triton_mhc_available()
        sp_m_cand = (rows + self.tp_size - 1) // self.tp_size
        sp_pad_cand = sp_m_cand * self.tp_size
        use_sp8_ep8 = (
            self._ep8_sp_moe_enabled
            and _has_triton_mhc
            and rows >= self.ascend_cfg.ep8_sp_moe_min_rows
            and self._mm_x_pad_buf is not None
            and self._mm_out_ag_buf is not None
            and self._ep8_sp_packed_dp2_buf is not None
            and sp_pad_cand <= int(self._mm_out_ag_buf.shape[0])
            and bool(self.layers)
            and self.layers[0].shared_w13_sp_bf16 is not None
            and self.layers[0].shared_w2_sp_bf16 is not None
            and self.layers[0].experts_w13_mxfp4_nz is not None
            and self.layers[0].experts_w2_mxfp4_nz is not None
            and (
                sp_m_cand * self.dp_size * int(self._ep8_sp_packed_dp2_buf.shape[1])
                <= int(self._ep8_sp_packed_dp2_buf.numel())
            )
        )
        use_sp8 = (
            (
                use_sp8_ep8
                or self._cube_moe_enabled
                or (
                    self._mega_moe_enabled
                    and self._mega_moe_op is not None
                    and self._mega_moe_sym_buf is not None
                )
            )
            and self.tp_size > 1
            and self._mm_x_pad_buf is not None
            and self._mm_out_ag_buf is not None
        )
        m_chunk = (rows + self.tp_size - 1) // self.tp_size if use_sp8 else rows
        pad_rows = m_chunk * self.tp_size if use_sp8 else rows
        tok_beg = self.tp_rank * m_chunk if use_sp8 else 0
        tok_end = tok_beg + m_chunk if use_sp8 else rows
        valid_sp = max(0, min(rows, tok_end) - tok_beg) if use_sp8 else rows
        mhc_rows = m_chunk if use_sp8 else rows

        raw_toks = self.token_ids_npu[:rows]
        toks_i64 = raw_toks.to(torch.int64).clamp(min=0, max=self.vocab_size - 1)
        emb = F.embedding(toks_i64, self.embed_weight)
        is_image_mask: torch.Tensor | None = None
        if (
            is_multimodal
            and self.image_token_id >= 0
            and qsl_np is not None
            and slot_np is not None
            and pos_np is not None
        ):
            if self._slot_mm_states:
                merge_deepseek_multimodal_prefill(
                    slot_states=self._slot_mm_states,
                    emb=emb,
                    q_start_np=qsl_np,
                    slot_np=slot_np,
                    pos_np=pos_np,
                )
            is_image_mask = raw_toks == self.image_token_id
        if use_sp8:
            if valid_sp > 0:
                self.h_stream_buf[0][:valid_sp].copy_(
                    emb[tok_beg : tok_beg + valid_sp]
                    .unsqueeze(1)
                    .expand(valid_sp, self.hc_mult, self.hidden_size)
                )
            if valid_sp < m_chunk:
                self.h_stream_buf[0][valid_sp:m_chunk].zero_()
            self.pre_mix_buf[0][:m_chunk].zero_()
            self.pre_mix_buf[0][:m_chunk, 0] = 1.0
        else:
            self.h_stream_buf[0][:rows].copy_(
                emb.unsqueeze(1).expand(rows, self.hc_mult, self.hidden_size)
            )
            self.pre_mix_buf[0][:rows].zero_()
            self.pre_mix_buf[0][:rows, 0] = 1.0

        pos_i32 = self.positions_npu[:rows]
        swa_write_base = self.swa_write_slots_npu[:rows]
        use_ascendc = self.ascend_cfg.enable_ascendc_ops
        attn_backend = self._sparse_attn_backend
        moe_backend = self.ascend_cfg.moe_backend
        candidates_mask: torch.Tensor | None = None

        # Pre-gather interleaved RoPE cos/sin once per step only when Ascend C mix-MLA
        # consumes step-level BF16 cos/sin (or when Triton RoPE is unavailable).
        if (
            (use_ascendc or (rows >= 1024 and not _has_triton_mhc))
            and rows >= 48
            and self.device.type == "npu"
        ):
            pos_i64_step = pos_i32.to(torch.int64)
            swa_cos_step = self.swa_cos_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            swa_sin_step = self.swa_sin_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            swa_neg_sin_step = -swa_sin_step
            comp_cos_step = self.comp_cos_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            comp_sin_step = self.comp_sin_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            comp_neg_sin_step = -comp_sin_step
        else:
            swa_cos_step = swa_sin_step = swa_neg_sin_step = None
            comp_cos_step = comp_sin_step = comp_neg_sin_step = None

        # Precompute sequence-shared SWA slots & causal band mask once per step when
        # uniform_width > 1 (DSpark verify): gathers KV 1x/seq instead of Wx/seq and
        # scales FIA Cube M from 8 -> 8*W (bit-exact 0.0 diff, 3.3x faster at B=64!).
        def _build_seq_shared_region(
            row_beg: int, n_s: int, w_s: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            w_ext = 128 + w_s - 1
            r_end = row_beg + n_s * w_s
            p_2d = pos_i32[row_beg:r_end].view(n_s, w_s)
            p_b = p_2d[:, 0]
            s_ids = self.row_seq_ids_npu[row_beg:r_end:w_s]
            s_win_p = p_b[:, None] - 127 + self._w_offs_ext[:w_ext][None, :]
            s_safe_wp = s_win_p.clamp(min=0)
            s_bt_cols = max(1, int(self.swa_bt_npu.shape[1]))
            s_col_i64 = (s_safe_wp // 128).to(torch.int64)
            s_val_win = (s_win_p >= 0) & (s_col_i64 < s_bt_cols)
            s_phys = ascend_ops.gather_bt_2d(
                self.swa_bt_npu, s_ids[:, None], s_col_i64.clamp(max=s_bt_cols - 1)
            )
            s_val_swa = s_val_win & (s_phys > 0)
            s_base = (s_phys * 128 + (s_safe_wp % 128)).to(torch.int32)
            q_w = self._w_offs_ext[:w_s]
            j_ext = self._w_offs_ext[:w_ext]
            q_band = (j_ext[None, :] >= q_w[:, None]) & (j_ext[None, :] < (q_w[:, None] + 128))
            s_val_3d = s_val_swa[:, None, :] & q_band[None, :, :]
            return p_2d, s_ids, s_val_swa, s_base, s_val_3d

        use_mixed_shared = (
            mixed_spec is not None
            and self.device.type == "npu"
            and attn_backend in ("auto", "eager_bf16")
        )
        mixed_regions: list[
            tuple[
                int,
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = []
        if use_mixed_shared and mixed_spec is not None:
            v_b_m, v_w_m, p_b_m, p_w_m = mixed_spec
            v_rows_m = v_b_m * v_w_m
            mixed_regions.append((0, v_rows_m, *_build_seq_shared_region(0, v_b_m, v_w_m)))
            mixed_regions.append(
                (v_rows_m, rows, *_build_seq_shared_region(v_rows_m, p_b_m, p_w_m))
            )

        use_seq_shared = (
            not use_mixed_shared
            and uniform_width > 1
            and rows == eff_num_seqs * uniform_width
            and self.device.type == "npu"
            and attn_backend in ("auto", "eager_bf16")
        )
        if use_seq_shared:
            (
                pos_2d,
                seq_ids_1d,
                seq_valid_swa,
                seq_base_swa_slots,
                seq_swa_valid_3d,
            ) = _build_seq_shared_region(0, eff_num_seqs, uniform_width)
        else:
            pos_2d = None
            seq_ids_1d = None
            seq_valid_swa = None
            seq_base_swa_slots = None
            seq_swa_valid_3d = None
        if not use_seq_shared and not use_mixed_shared:
            win_p = pos_i32[:, None] - 127 + self._w_offs_128[None, :]
            safe_wp = win_p.clamp(min=0)
            bt_cols = max(1, int(self.swa_bt_npu.shape[1]))
            col_i64 = (safe_wp // 128).to(torch.int64)
            valid_win = (win_p >= 0) & (col_i64 < bt_cols)
            seq_ids_2d = self.row_seq_ids_npu[:rows, None]
            phys_swa_p = ascend_ops.gather_bt_2d(
                self.swa_bt_npu, seq_ids_2d, col_i64.clamp(max=bt_cols - 1)
            )
            valid_swa = valid_win & (phys_swa_p > 0)
            base_swa_win_slots = (phys_swa_p * 128 + (safe_wp % 128)).to(torch.int32)
        else:
            valid_swa = None
            base_swa_win_slots = None

        # Precompute per-sequence shared SWA slots & causal band masks for eager prefill
        # chunks (`uniform_width == 0`), avoiding O(q_len * 640) redundant per-token KV gathers
        # and skipping padded trailing rows on shorter/empty DP replicas.
        prefill_seq_specs: (
            list[tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
            | None
        ) = None
        prefill_active_end = 0
        if (
            not use_seq_shared
            and qsl_np is not None
            and pos_np is not None
            and self.device.type == "npu"
            and attn_backend in ("auto", "eager_bf16")
        ):
            specs: list[
                tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = []
            all_contiguous = True
            active_end = 0
            for s_i in range(eff_num_seqs):
                s_beg = int(qsl_np[s_i])
                s_end = int(qsl_np[s_i + 1])
                if s_end <= s_beg:
                    continue
                if s_end > len(pos_np):
                    all_contiguous = False
                    break
                q_len = s_end - s_beg
                p_beg = int(pos_np[s_beg])
                p_end = int(pos_np[s_end - 1])
                if p_beg < 0 or p_end != p_beg + q_len - 1:
                    all_contiguous = False
                    break
                swa_lo = max(0, p_beg - 127)
                k_pos_t = torch.arange(swa_lo, p_end + 1, dtype=torch.int32, device=self.device)
                q_pos_t = torch.arange(p_beg, p_end + 1, dtype=torch.int32, device=self.device)
                bt_cols_pf = max(1, int(self.swa_bt_npu.shape[1]))
                k_col_i64 = (k_pos_t // 128).to(torch.int64)
                phys_p = ascend_ops.gather_bt_2d(
                    self.swa_bt_npu, s_i, k_col_i64.clamp(max=bt_cols_pf - 1)
                )
                swa_valid_1d = (k_col_i64 < bt_cols_pf) & (phys_p > 0)
                swa_base_1d = (phys_p * 128 + (k_pos_t % 128)).to(torch.int32)
                band_2d = (k_pos_t[None, :] <= q_pos_t[:, None]) & (
                    k_pos_t[None, :] > (q_pos_t[:, None] - 128)
                )
                swa_valid_3d = (band_2d & swa_valid_1d[None, :]).unsqueeze(0)
                specs.append(
                    (
                        s_i,
                        s_beg,
                        s_end,
                        swa_base_1d.unsqueeze(0),
                        swa_valid_1d.unsqueeze(0),
                        swa_valid_3d,
                        q_pos_t,
                    )
                )
                active_end = max(active_end, s_end)
            if all_contiguous:
                prefill_seq_specs = specs
                prefill_active_end = active_end

        dspark_slot_idx = 0
        next_attn_precomputed = False
        next_attn_precomputed_q = False
        final_precomputed = False
        final_h = self.final_hidden_buf[:rows]
        n_layers = len(self.layers)
        # Step-level cache keyed by compress_ratio (only 2-3 distinct values across 40 layers):
        # hoists MLA block-table lookups, valid masks, and FIA bool attn_mask out of the 40-layer loop.
        seq_shared_cr_cache: dict[
            int,
            tuple[
                bool,
                int,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
            ],
        ] = {}
        seq_mla_safe_cache: dict[tuple[int, int], torch.Tensor] = {}
        mixed_cr_cache: dict[
            tuple[int, int],
            tuple[
                bool,
                int,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ],
        ] = {}
        mixed_mla_safe_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        prefill_cr_cache: dict[
            int,
            tuple[
                bool,
                list[
                    tuple[
                        int,
                        int,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                    ]
                ],
                tuple[
                    int,
                    int,
                    bool,
                    bool,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor,
                ]
                | None,
            ],
        ] = {}
        pf_mla_safe_cache: dict[tuple[int, int], torch.Tensor] = {}
        idx_k_seq_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        zero_i32_scalar = torch.zeros((), dtype=torch.int32, device=self.device)
        minus_one_i32_scalar = torch.full((), -1, dtype=torch.int32, device=self.device)
        zero_i64_scalar = torch.zeros((), dtype=torch.int64, device=self.device)
        zero_f32_scalar = torch.zeros((), dtype=torch.float32, device=self.device)
        neg_inf_f32_scalar = torch.full((), -1.0e30, dtype=torch.float32, device=self.device)
        seq_swa_rel_i32 = (
            torch.where(seq_valid_swa, seq_base_swa_slots, minus_one_i32_scalar)
            if use_seq_shared and seq_valid_swa is not None and seq_base_swa_slots is not None
            else None
        )
        _is_idle_dp_prefill = bool(pos_np is not None and len(pos_np) == 0 and uniform_width == 0)
        _all_topk_valid_prefill = bool(
            pos_np is not None and len(pos_np) == rows and rows >= 256 and int(pos_np.min()) >= 1536
        )
        base_swa_topk: torch.Tensor | None = (
            torch.where(valid_swa, base_swa_win_slots, minus_one_i32_scalar)
            if valid_swa is not None and base_swa_win_slots is not None
            else None
        )
        mixed_swa_rel_list = [
            torch.where(r_v_swa, r_b_swa, minus_one_i32_scalar)
            for (_, _, _, _, r_v_swa, r_b_swa, _) in mixed_regions
        ]
        mixed_buf_slices: list[torch.Tensor] = []
        if use_mixed_shared and mixed_regions and self._mla_gather_kv_buf is not None:
            for r_idx, (_, _, _, _, r_v_swa, _, _) in enumerate(mixed_regions):
                r_cap = int(r_v_swa.shape[0]) * (int(r_v_swa.shape[1]) + self.index_topk)
                if r_idx == 0 and r_cap <= int(self._mla_gather_kv_buf.shape[0]):
                    mixed_buf_slices.append(self._mla_gather_kv_buf)
                else:
                    mixed_buf_slices.append(
                        torch.empty(
                            (r_cap, 1, self.head_dim),
                            dtype=self._mla_gather_kv_buf.dtype,
                            device=self.device,
                        )
                    )
        live_mixed_mla_keys: list[tuple[int, int] | None] = [None] * len(mixed_regions)
        live_mla_buf_key: tuple[str, int, int, int, int] | None = None
        mla_topk_epoch: int = 0
        has_aux_stream = (
            self._aux_stream is not None
            and self._aux_ev_start is not None
            and self._aux_ev_done is not None
        )
        # Attention mHC Sinkhorn runs on _aux_stream strictly between tp_comm.all_gather_bf16
        # and tp_comm.reduce_scatter_bf16/all_reduce_bf16, so it never overlaps 40-AIV HCCS P2P.
        can_aux_overlap_attn = has_aux_stream
        # FFN mHC Sinkhorn overlaps with MegaMoE on _aux_stream while shared_experts runs
        # serially on the main stream (eliminates cross-die Cube contention on MegaMoE).
        can_aux_overlap_ffn = has_aux_stream and not self._cube_moe_enabled
        # Hoist SP8 trailing pad-zeroing, partial-rank router mask, and MegaMoE x_active_mask
        if use_sp8 and rows < pad_rows:
            assert self._mm_x_pad_buf is not None
            self._mm_x_pad_buf[rows:pad_rows].zero_()
        sp_tok_mask: torch.Tensor | None = None
        sp_active_mask_i8: torch.Tensor | None = None
        if use_sp8:
            if rows < pad_rows and tok_beg < rows and tok_end > rows:
                act_bool = torch.arange(m_chunk, dtype=torch.int32, device=self.device) < (
                    rows - tok_beg
                )
                sp_tok_mask = act_bool.to(torch.float32).unsqueeze(-1)
            if not self._cube_moe_enabled and self._mega_active_mask_npu is not None:
                sp_active_mask_i8 = self._mega_active_mask_npu[:m_chunk]
            elif rows < pad_rows:
                if tok_beg >= rows:
                    sp_active_mask_i8 = torch.zeros(m_chunk, dtype=torch.int8, device=self.device)
                elif tok_end > rows:
                    sp_active_mask_i8 = (
                        torch.arange(m_chunk, dtype=torch.int32, device=self.device)
                        < (rows - tok_beg)
                    ).to(torch.int8)
                else:
                    sp_active_mask_i8 = torch.ones(m_chunk, dtype=torch.int8, device=self.device)
        # Hoist cr=2 compressor index/mask tensors once per step (shared across all cr=2 layers)
        comp_cr2_ctx = None
        if (
            self.has_mla_compressor
            and self.comp_even_state is not None
            and rows > 0
            and (mixed_spec is not None or uniform_width >= 1 or qsl_np is not None)
        ):
            mla_pages_step = self.mla_write_pages_npu[:rows]
            hot_mla_pages_step = self._remap_mla_pages_npu(mla_pages_step)
            valid_wr_step = mla_pages_step > 0
            c_slots_step = self.row_comp_slots_npu[:rows]
            ring_idx_step = ((pos_i32 // 2) & 7).to(torch.int64)
            is_even_step = ((pos_i32 & 1) == 0) & valid_wr_step
            is_odd_step = ((pos_i32 & 1) == 1) & valid_wr_step
            group_pos_step = (pos_i32 - 1).clamp(min=0)
            idx_in_page_cr2 = torch.where(
                is_odd_step,
                mla_pages_step * 64 + ((group_pos_step % 128) // 2).to(torch.int64),
                zero_i64_scalar,
            )
            mla_in_page_cr2 = (
                idx_in_page_cr2
                if self.flash_offload is None
                else torch.where(
                    ((pos_i32 & 1) == 1) & (hot_mla_pages_step > 0),
                    hot_mla_pages_step * 64 + ((group_pos_step % 128) // 2).to(torch.int64),
                    zero_i64_scalar,
                )
            )
            if mixed_spec is not None:
                v_b_m, v_w_m, p_b_m, p_w_m = mixed_spec
                v_rows_m = v_b_m * v_w_m
                prev_rows_step = (
                    torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                ).clamp(min=0)
                is_seq_start_step = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                seq_max_pos_p = (
                    pos_i32[v_rows_m:]
                    .view(p_b_m, p_w_m)
                    .amax(dim=1, keepdim=True)
                    .expand(p_b_m, p_w_m)
                    .reshape(-1)
                )
                is_tail_even_p = is_even_step[v_rows_m:] & (
                    pos_i32[v_rows_m:] >= (seq_max_pos_p - 1)
                )
                is_write_even = torch.cat((is_even_step[:v_rows_m], is_tail_even_p), dim=0)
                even_cs_step = torch.where(is_write_even, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    None,
                    prev_rows_step,
                    is_seq_start_step,
                )
            elif 1 <= uniform_width <= 16:
                even_cs_step = torch.where(is_even_step, c_slots_step, zero_i64_scalar)
                odd_cs_step = torch.where(is_odd_step, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    odd_cs_step,
                    None,
                    None,
                )
            elif uniform_width > 16:
                prev_rows_step = (
                    torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                ).clamp(min=0)
                is_seq_start_step = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                seq_max_pos = (
                    pos_i32.view(eff_num_seqs, uniform_width)
                    .amax(dim=1, keepdim=True)
                    .expand(eff_num_seqs, uniform_width)
                    .reshape(-1)
                )
                is_tail_even = is_even_step & (pos_i32 >= (seq_max_pos - 1))
                even_cs_step = torch.where(is_tail_even, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    None,
                    prev_rows_step,
                    is_seq_start_step,
                )
            elif qsl_np is not None:
                prev_rows_step = (
                    torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                ).clamp(min=0)
                flags_np = np.zeros((2, rows), dtype=np.bool_)
                n_qsl_seqs = min(eff_num_seqs, max(0, len(qsl_np) - 1))
                for s_i in range(n_qsl_seqs):
                    s_beg = int(qsl_np[s_i])
                    s_end = int(qsl_np[s_i + 1])
                    if s_end > s_beg and s_beg < rows:
                        se_clamped = min(s_end, rows)
                        flags_np[0, s_beg] = True
                        flags_np[1, max(s_beg, se_clamped - 2) : se_clamped] = True
                flags_npu = torch.from_numpy(flags_np).to(device=self.device)
                is_seq_start_step = flags_npu[0].unsqueeze(-1)
                is_tail_even = is_even_step & flags_npu[1]
                even_cs_step = torch.where(is_tail_even, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    None,
                    prev_rows_step,
                    is_seq_start_step,
                )
        if self._flash_page_hits_npu is not None:
            self._flash_page_hits_npu.zero_()
        waited_flash_h2d = False
        for lid, lw in enumerate(self.layers):
            if not waited_flash_h2d and lw.compress_ratio > 0:
                if self.flash_offload is not None:
                    self.flash_offload.wait_h2d_on_compute_stream()
                waited_flash_h2d = True
            h_cur = self.h_stream_buf[0][:mhc_rows]
            h_mid = self.h_stream_buf[1][:mhc_rows]
            pm_cur = self.pre_mix_buf[0][:mhc_rows]
            pm_nxt = self.pre_mix_buf[1][:mhc_rows]

            if lw.engram is not None:
                self._run_engram_layer(
                    h_cur,
                    lw.engram,
                    rows=rows,
                    num_seqs=eff_num_seqs,
                    sp_slice=(tok_beg, valid_sp) if use_sp8 else None,
                    is_image_mask=is_image_mask,
                )

            if (
                self.dspark_enabled
                and self.dspark_aux_cat_buf is not None
                and lid in self.dspark_target_layers
            ):
                s_lo = dspark_slot_idx * self.hidden_size
                s_hi = s_lo + self.hidden_size
                if (
                    _has_triton_mhc
                    and self.device.type == "npu"
                    and self.hc_mult == 4
                    and (self.hidden_size % 1024) == 0
                    and h_cur.dtype == torch.bfloat16
                    and h_cur.is_contiguous()
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import triton_mhc_mean4_bf16

                    triton_mhc_mean4_bf16(
                        h_cur,
                        self.dspark_aux_cat_buf[:mhc_rows],
                        col_offset=s_lo,
                    )
                else:
                    self.dspark_aux_cat_buf[:mhc_rows, s_lo:s_hi].copy_(
                        h_cur.float().mean(dim=1).to(torch.bfloat16)
                    )
                dspark_slot_idx += 1

            # --- Attention Sub-Block ---
            attn_pre = self.tmp_pre_buf[:mhc_rows]
            attn_post = self.tmp_post_buf[:mhc_rows]
            attn_comb = self.tmp_comb_buf[:mhc_rows]
            mhc_rstd = self.tmp_mhc_rstd_buf[:mhc_rows]
            mhc_proj = self.tmp_mhc_proj_buf[:mhc_rows]
            x_norm_mhc = self.normed_buf[:mhc_rows]
            use_wq_kv_q = next_attn_precomputed_q
            next_attn_precomputed_q = False
            qx_ag: torch.Tensor | None = None
            sx_ag: torch.Tensor | None = None
            x_norm: torch.Tensor | None = None
            if use_wq_kv_q:
                qx_ag = self._attn_qx_ag_buf[:pad_rows]
                sx_ag = self._attn_sx_ag_buf[:pad_rows]
                self.tp_comm.all_gather_qx_sx(
                    self._ffn_qx_buf[:mhc_rows],
                    self._ffn_sx_buf[:mhc_rows],
                    out_qx=qx_ag,
                    out_sx=sx_ag,
                )
            else:
                if not next_attn_precomputed:
                    ascend_ops.mhc_pre_rmsnorm(
                        h_cur,
                        pm_cur,
                        lw.attn_norm_weight,
                        normed_out=x_norm_mhc,
                        norm_eps=self.norm_eps,
                        rstd_out=mhc_rstd,
                    )
                if use_sp8:
                    assert self._mm_out_ag_buf is not None
                    x_norm_ag = self._mm_out_ag_buf[:pad_rows]
                    self.tp_comm.all_gather_bf16(x_norm_mhc, output=x_norm_ag)
                    x_norm = x_norm_ag[:rows]
                else:
                    x_norm = x_norm_mhc
            next_attn_precomputed = False
            if can_aux_overlap_attn:
                assert (
                    self._aux_stream is not None
                    and self._aux_ev_start is not None
                    and self._aux_ev_done is not None
                )
                cur_s = torch.npu.current_stream(self.device)
                self._aux_ev_start.record(cur_s)
                with torch.npu.stream(self._aux_stream):
                    self._aux_stream.wait_event(self._aux_ev_start)
                    ascend_ops.mhc_mixes_sinkhorn(
                        h_cur,
                        lw.hc_attn_fn_f32,
                        lw.hc_attn_scale_f32,
                        lw.hc_attn_base_f32,
                        pre_out=attn_pre,
                        post_out=attn_post,
                        comb_out=attn_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=mhc_rstd,
                        proj_out=mhc_proj,
                        hc_fn_kn_nd=lw.hc_attn_fn_kn_nd,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                    self._aux_ev_done.record(self._aux_stream)
            else:
                ascend_ops.mhc_mixes_sinkhorn(
                    h_cur,
                    lw.hc_attn_fn_f32,
                    lw.hc_attn_scale_f32,
                    lw.hc_attn_base_f32,
                    pre_out=attn_pre,
                    post_out=attn_post,
                    comb_out=attn_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=mhc_rstd,
                    proj_out=mhc_proj,
                    hc_fn_kn_nd=lw.hc_attn_fn_kn_nd,
                )

            cos_sin = self.comp_cos_sin_npu if lw.compress_ratio > 0 else self.swa_cos_sin_npu
            cos_int = (
                self.comp_cos_interleave_npu
                if lw.compress_ratio > 0
                else self.swa_cos_interleave_npu
            )
            sin_int = (
                self.comp_sin_interleave_npu
                if lw.compress_ratio > 0
                else self.swa_sin_interleave_npu
            )
            cos_step = comp_cos_step if lw.compress_ratio > 0 else swa_cos_step
            sin_step = comp_sin_step if lw.compress_ratio > 0 else swa_sin_step
            neg_sin_step = comp_neg_sin_step if lw.compress_ratio > 0 else swa_neg_sin_step
            layer_swa_base = self.swa_arena_base[lw.arena_swa_layer_idx]

            qr = self.qr_buf[:rows]
            wkv_out = self.kv_buf[:rows]
            use_wq_b_i8 = lw.wq_b_i8 is not None and lw.wq_b_i8_scale is not None
            need_qr_bf16 = (not use_wq_b_i8) or lw.compressor is not None or lw.indexer is not None
            qr_i8 = self._qr_i8_buf[:rows]
            qr_sc = self._qr_sc_buf[:rows]
            ext_attn = ascend_ops.get_ascend_ops_extension() if use_ascendc else None
            fused_qkv_done = False
            fused_qr_quant_done = False
            qkv_in: torch.Tensor | None = None
            if lw.wq_kv_i8 is not None and lw.wq_kv_i8_scale is not None:
                if use_wq_kv_q and qx_ag is not None and sx_ag is not None:
                    qkv_qx_in, qkv_sx_in = qx_ag[:rows], sx_ag[:rows]
                else:
                    assert x_norm is not None
                    qkv_qx_in, qkv_sx_in = ascend_ops.dense_dynamic_quant_i8(x_norm)
                qkv_in = ascend_ops.dense_w8a8_gemm(
                    qkv_qx_in,
                    lw.wq_kv_i8,
                    lw.wq_kv_i8_scale,
                    qkv_sx_in,
                )
            elif lw.wq_kv_mxfp8 is not None and lw.wq_kv_mxfp8_sf is not None:
                assert x_norm is not None
                qkv_in = ascend_ops.dense_mxfp8_gemm(x_norm, lw.wq_kv_mxfp8, lw.wq_kv_mxfp8_sf)
            elif lw.wq_kv_t_bf16 is not None:
                assert x_norm is not None
                qkv_in = self.qkv_in_buf[:rows]
                ascend_ops.dense_bf16_gemm(x_norm, lw.wq_kv_t_bf16, out=qkv_in)
            if qkv_in is not None:
                if ext_attn is not None and self.kv_arena.dtype == torch.bfloat16:
                    want_qr_q = use_wq_b_i8 and ext_attn.has_qkv_norm_rope_scatter_v2()
                    ext_attn.qkv_norm_rope_scatter(
                        qkv_in,
                        lw.q_norm_weight,
                        lw.kv_norm_weight,
                        cos_sin,
                        pos_i32,
                        swa_write_base,
                        qr if (need_qr_bf16 or not want_qr_q) else None,
                        self.kv_arena,
                        q_dim=self.q_lora_rank,
                        kv_dim=self.head_dim,
                        layer_swa_base=layer_swa_base,
                        eps=self.norm_eps,
                        qr_i8=qr_i8 if want_qr_q else None,
                        qr_sc=qr_sc if want_qr_q else None,
                    )
                    fused_qkv_done = True
                    fused_qr_quant_done = want_qr_q
                elif (
                    self.q_lora_rank > 0
                    and (self.q_lora_rank % 256) == 0
                    and rows >= 1
                    and self.head_dim in (128, 256, 512)
                    and self.rope_dim == 64
                    and qkv_in.is_contiguous()
                    and qr.is_contiguous()
                    and qkv_in.dtype == torch.bfloat16
                    and qr.dtype == torch.bfloat16
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_qkv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        triton_qkv_norm_rope_scatter(
                            qkv_in,
                            lw.q_norm_weight,
                            lw.kv_norm_weight,
                            cos_sin,
                            pos_i32,
                            swa_write_base,
                            qr,
                            self.kv_arena,
                            layer_swa_base=layer_swa_base,
                            norm_eps=self.norm_eps,
                            kv_arena_scale=self.kv_arena_scale,
                        )
                        fused_qkv_done = True
                    else:
                        ascend_ops.rmsnorm_bf16(
                            qkv_in[:, : self.q_lora_rank],
                            lw.q_norm_weight,
                            eps=self.norm_eps,
                            out=qr,
                        )
                        ascend_ops.rmsnorm_bf16(
                            qkv_in[:, self.q_lora_rank :],
                            lw.kv_norm_weight,
                            eps=self.norm_eps,
                            out=wkv_out,
                        )
                else:
                    ascend_ops.rmsnorm_bf16(
                        qkv_in[:, : self.q_lora_rank],
                        lw.q_norm_weight,
                        eps=self.norm_eps,
                        out=qr,
                    )
                    ascend_ops.rmsnorm_bf16(
                        qkv_in[:, self.q_lora_rank :],
                        lw.kv_norm_weight,
                        eps=self.norm_eps,
                        out=wkv_out,
                    )
            else:
                assert x_norm is not None
                torch.matmul(x_norm, lw.wq_a_bf16.t(), out=qr)
                ascend_ops.rmsnorm_bf16(qr, lw.q_norm_weight, eps=self.norm_eps, out=qr)

            if lw.compressor is not None or lw.indexer is not None:
                candidates_mask = self._run_compressor_and_indexer(
                    lw,
                    x_norm,
                    qr,
                    rows=rows,
                    num_seqs=eff_num_seqs,
                    max_seq_len_bound=max_seq_len_bound,
                    uniform_width=uniform_width,
                    qsl_np=qsl_np,
                    candidates_mask=candidates_mask,
                    mixed_spec=mixed_spec,
                    skip_topk_fill=(use_seq_shared or use_mixed_shared),
                    comp_cr2_ctx=comp_cr2_ctx if lw.compress_ratio == 2 else None,
                    allow_flash_on_demand=allow_flash_on_demand,
                    qx_in=qx_ag[:rows] if qx_ag is not None else None,
                    sx_in=sx_ag[:rows] if sx_ag is not None else None,
                    idx_k_seq_cache=idx_k_seq_cache,
                )
                if lw.indexer is not None:
                    mla_topk_epoch += 1

            if not fused_qkv_done:
                if lw.wq_kv_t_bf16 is None and lw.wq_kv_i8 is None and lw.wq_kv_mxfp8 is None:
                    assert x_norm is not None
                    torch.matmul(x_norm, lw.wkv_bf16.t(), out=wkv_out)
                    ascend_ops.rmsnorm_bf16(
                        wkv_out, lw.kv_norm_weight, eps=self.norm_eps, out=wkv_out
                    )
                ascend_ops.apply_rope_inplace(
                    wkv_out.unsqueeze(1),
                    cos_sin,
                    pos_i32,
                    rope_dim=self.rope_dim,
                    inverse=False,
                    cos_interleave=cos_int,
                    sin_interleave=sin_int,
                    cos_step=cos_step,
                    sin_step=sin_step,
                )
                swa_slots_i64 = (layer_swa_base + swa_write_base).to(torch.int64)
                if self.kv_arena_scale is not None:
                    ascend_ops.quant_scatter_fp8_kv_rows(
                        wkv_out, swa_slots_i64, self.kv_arena, self.kv_arena_scale
                    )
                else:
                    self.kv_arena.view(-1, self.head_dim).index_copy_(0, swa_slots_i64, wkv_out)

            if use_wq_b_i8 and lw.wq_b_i8 is not None and lw.wq_b_i8_scale is not None:
                if not fused_qr_quant_done:
                    qr_i8_in, qr_sc_in = ascend_ops.dense_dynamic_quant_i8(qr)
                else:
                    qr_i8_in, qr_sc_in = qr_i8, qr_sc
                q_out = ascend_ops.dense_w8a8_gemm(
                    qr_i8_in,
                    lw.wq_b_i8,
                    lw.wq_b_i8_scale,
                    qr_sc_in,
                )
                q = q_out.view(rows, self.local_heads, self.head_dim)
            elif lw.wq_b_mxfp8 is not None and lw.wq_b_mxfp8_sf is not None:
                q_flat = ascend_ops.dense_mxfp8_gemm(qr, lw.wq_b_mxfp8, lw.wq_b_mxfp8_sf)
                q = q_flat.view(rows, self.local_heads, self.head_dim)
            else:
                q_flat = self.q_buf[:rows].view(rows, -1)
                if lw.wq_b_bf16.shape[0] == self.q_lora_rank:
                    ascend_ops.dense_bf16_gemm(qr, lw.wq_b_bf16, out=q_flat)
                else:
                    ascend_ops.dense_bf16_gemm(qr, lw.wq_b_bf16.t(), out=q_flat)
                q = q_flat.view(rows, self.local_heads, self.head_dim)
            # Stage-0 batched forward Q-RoPE fusion is a net win on `mix_seq_shared_mla_v2`
            # (all-core pass before SyncAll), whereas `mix_sparse_prefill_mla` runs per-query
            # steps and is faster with the standalone 48-core `apply_rope_inplace` + fused SWA base.
            defer_q_rope = (
                use_ascendc
                and self.rope_dim == 64
                and self._mix_mla_enabled
                and self._mla_mix_ws_buf is not None
                and self.local_heads <= 16
                and ext_attn is not None
                and ext_attn.has_mix_seq_shared_mla_v2()
                and not (use_mixed_shared and mixed_regions)
                and (use_seq_shared or prefill_seq_specs is not None)
            )
            if not defer_q_rope:
                ascend_ops.apply_rope_inplace(
                    q,
                    cos_sin,
                    pos_i32,
                    rope_dim=self.rope_dim,
                    inverse=False,
                    cos_interleave=cos_int,
                    sin_interleave=sin_int,
                    cos_step=cos_step,
                    sin_step=sin_step,
                )

            attn_o = self.attn_out_buf[:rows]
            use_wo_a_i8 = lw.wo_a_i8_groups is not None
            attn_o_i8 = self._attn_o_i8_buf[:, :rows, :] if use_wo_a_i8 else None
            attn_o_sc = self._attn_o_sc_buf[:, :rows] if use_wo_a_i8 else None
            ran_seq_shared = False
            inv_rope_done = False
            if use_mixed_shared and mixed_regions:
                cr_l = lw.compress_ratio if self.has_mla_compressor else 0
                all_mixed_inv = True
                all_mixed_ok = True
                for reg_idx, (
                    r_beg,
                    r_end,
                    reg_pos_2d,
                    reg_seq_ids,
                    reg_valid_swa,
                    reg_base_swa,
                    reg_swa_valid_3d,
                ) in enumerate(mixed_regions):
                    mk = (reg_idx, cr_l)
                    cached_m = mixed_cr_cache.get(mk)
                    if cached_m is None:
                        _skip_fia_m = bool(
                            _has_triton_mhc
                            and self.device.type == "npu"
                            and self.head_dim == 512
                            and not self._mix_mla_enabled
                            and (ext_attn is None or not ext_attn.has_attn_sink_softmax_bf16())
                            and ascend_ops._detect_soc_version().startswith("Ascend950")
                        )
                        if cr_l == 0:
                            if (
                                _skip_fia_m
                                and 1 <= int(reg_swa_valid_3d.shape[1]) <= 256
                                and 0 < int(reg_swa_valid_3d.shape[2]) <= 768
                            ):
                                attn_mask_m_c: torch.Tensor | None = None
                                has_any_m_c: torch.Tensor | None = None
                            else:
                                has_any_m_t = reg_swa_valid_3d.any(dim=-1)
                                mask_m = ~reg_swa_valid_3d
                                mask_m[:, :, 0] = mask_m[:, :, 0] & has_any_m_t
                                attn_mask_m_c = mask_m.unsqueeze(1)
                                has_any_m_c = has_any_m_t
                            mask_add_m = (
                                torch.where(
                                    reg_swa_valid_3d, zero_f32_scalar, neg_inf_f32_scalar
                                ).unsqueeze(2)
                                if (
                                    not _skip_fia_m
                                    and reg_swa_valid_3d.shape[1] >= 32
                                    and reg_swa_valid_3d.shape[0] <= 4
                                    and reg_swa_valid_3d.shape[2] <= 512
                                )
                                else None
                            )
                            cached_m = (
                                True,
                                0,
                                None,
                                None,
                                reg_swa_valid_3d,
                                attn_mask_m_c,
                                has_any_m_c,
                                mask_add_m,
                            )
                        else:
                            lat_pp_l = 128 // cr_l
                            max_c_l = max_seq_len_bound // cr_l
                            pages_l = min(self.bt_width, (max_c_l + lat_pp_l - 1) // lat_pp_l)
                            eff_max_c_l = min(max_c_l, pages_l * lat_pp_l)
                            if eff_max_c_l <= self.index_topk:
                                if eff_max_c_l > 0:
                                    c_offs_l = self._comp_arange_npu[:eff_max_c_l]
                                    c_i64_l = c_offs_l.to(torch.int64)
                                    reg_phys_mla = self._remap_mla_pages_npu(
                                        ascend_ops.gather_bt_2d(
                                            self.mla_bt_npu,
                                            reg_seq_ids[:, None],
                                            (c_i64_l // lat_pp_l)[None, :],
                                        )
                                    )
                                    reg_mla_rel = (
                                        reg_phys_mla * lat_pp_l
                                        + (c_i64_l % lat_pp_l).to(torch.int32)[None, :]
                                    )
                                    comp_lens_2d = (reg_pos_2d + 1) // cr_l
                                    reg_mla_valid_3d = (
                                        c_offs_l[None, None, :] < comp_lens_2d[:, :, None]
                                    ) & (reg_phys_mla[:, None, :] > 0)
                                    reg_all_valid = torch.cat(
                                        (reg_swa_valid_3d, reg_mla_valid_3d), dim=-1
                                    )
                                else:
                                    reg_phys_mla = None
                                    reg_mla_rel = None
                                    reg_all_valid = reg_swa_valid_3d
                                if (
                                    _skip_fia_m
                                    and 1 <= int(reg_all_valid.shape[1]) <= 256
                                    and 0 < int(reg_all_valid.shape[2]) <= 768
                                ):
                                    attn_mask_m_c = None
                                    has_any_m_c = None
                                else:
                                    has_any_m_t = reg_all_valid.any(dim=-1)
                                    mask_m = ~reg_all_valid
                                    mask_m[:, :, 0] = mask_m[:, :, 0] & has_any_m_t
                                    attn_mask_m_c = mask_m.unsqueeze(1)
                                    has_any_m_c = has_any_m_t
                                mask_add_m = (
                                    torch.where(
                                        reg_all_valid, zero_f32_scalar, neg_inf_f32_scalar
                                    ).unsqueeze(2)
                                    if (
                                        not _skip_fia_m
                                        and reg_all_valid.shape[1] >= 32
                                        and reg_all_valid.shape[0] <= 4
                                        and reg_all_valid.shape[2] <= 512
                                    )
                                    else None
                                )
                                cached_m = (
                                    True,
                                    eff_max_c_l,
                                    reg_phys_mla,
                                    reg_mla_rel,
                                    reg_all_valid,
                                    attn_mask_m_c,
                                    has_any_m_c,
                                    mask_add_m,
                                )
                            else:
                                cached_m = (
                                    False,
                                    eff_max_c_l,
                                    None,
                                    None,
                                    reg_swa_valid_3d,
                                    reg_swa_valid_3d,
                                    reg_swa_valid_3d,
                                    None,
                                )
                        mixed_cr_cache[mk] = cached_m
                    (
                        can_m,
                        eff_max_c_m,
                        reg_phys_mla_m,
                        reg_mla_rel_m,
                        reg_all_valid_m,
                        attn_mask_m,
                        has_any_m,
                        attn_mask_add_m,
                    ) = cached_m
                    if not can_m:
                        all_mixed_ok = False
                        break
                    reg_mla_safe: torch.Tensor | None = None
                    mla_key_m: tuple[int, int] | None = None
                    if eff_max_c_m > 0 and reg_phys_mla_m is not None and reg_mla_rel_m is not None:
                        mla_key_m = (cr_l, lw.kv_src_idx)
                        mmk = (reg_idx, cr_l, lw.kv_src_idx)
                        reg_mla_safe = mixed_mla_safe_cache.get(mmk)
                        if reg_mla_safe is None:
                            reg_mla_safe = torch.where(
                                reg_phys_mla_m > 0,
                                self.mla_arena_base[lw.kv_src_idx] + reg_mla_rel_m,
                                zero_i32_scalar,
                            )
                            mixed_mla_safe_cache[mmk] = reg_mla_safe
                    reg_buf = (
                        mixed_buf_slices[reg_idx]
                        if reg_idx < len(mixed_buf_slices)
                        else self._mla_gather_kv_buf
                    )
                    if reg_buf is self._mla_gather_kv_buf:
                        live_mla_buf_key = None
                    use_mix_m = (
                        self._mix_mla_enabled
                        and self._mla_mix_ws_buf is not None
                        and self.local_heads <= 16
                        and int(reg_all_valid_m.shape[2]) <= 640
                    )
                    if use_mix_m:
                        kv_seq_m = None
                        reg_all_slots = None
                    elif (
                        ext_attn is not None
                        and self.kv_arena.dtype == torch.bfloat16
                        and ext_attn.has_swa_mla_kv_gather()
                        and reg_buf is not None
                    ):
                        need_mla_m = (
                            1
                            if (
                                reg_mla_safe is not None
                                and live_mixed_mla_keys[reg_idx] != mla_key_m
                            )
                            else 0
                        )
                        kv_seq_m = ext_attn.swa_mla_kv_gather(
                            self.kv_arena,
                            mixed_swa_rel_list[reg_idx],
                            reg_mla_safe,
                            reg_buf,
                            layer_swa_base=layer_swa_base,
                            copy_mla=need_mla_m,
                        )
                        live_mixed_mla_keys[reg_idx] = mla_key_m
                        reg_all_slots = None
                    else:
                        triton_kv_m_done = False
                        if (
                            reg_buf is not None
                            and int(mixed_swa_rel_list[reg_idx].shape[0]) >= 1
                            and int(self.kv_arena.shape[-1]) == 512
                            and (
                                self.kv_arena.dtype == torch.bfloat16
                                or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                            )
                            and reg_buf.dtype == torch.bfloat16
                            and self.kv_arena.storage_offset() == 0
                            and reg_buf.storage_offset() == 0
                        ):
                            from xengine_worker.kernels_ascend.triton_mhc import (
                                triton_swa_mla_kv_gather,
                            )

                            if _has_triton_mhc:
                                need_mla_m = (
                                    1
                                    if (
                                        reg_mla_safe is not None
                                        and live_mixed_mla_keys[reg_idx] != mla_key_m
                                    )
                                    else 0
                                )
                                kv_seq_m = triton_swa_mla_kv_gather(
                                    self.kv_arena,
                                    mixed_swa_rel_list[reg_idx],
                                    reg_mla_safe,
                                    reg_buf,
                                    layer_swa_base=layer_swa_base,
                                    copy_mla=need_mla_m,
                                    kv_arena_scale=self.kv_arena_scale,
                                )
                                live_mixed_mla_keys[reg_idx] = mla_key_m
                                reg_all_slots = None
                                triton_kv_m_done = True
                        if not triton_kv_m_done:
                            kv_seq_m = None
                            live_mixed_mla_keys[reg_idx] = None
                            reg_swa_safe = torch.where(
                                reg_valid_swa,
                                reg_base_swa + layer_swa_base,
                                zero_i32_scalar,
                            )
                            reg_all_slots = (
                                torch.cat((reg_swa_safe, reg_mla_safe), dim=-1)
                                if reg_mla_safe is not None
                                else reg_swa_safe
                            )
                    _, done_m = ascend_ops.sparse_mla_seq_shared_npu(
                        q[r_beg:r_end],
                        self.kv_arena,
                        lw.attn_sink_f32,
                        reg_all_slots,
                        reg_all_valid_m,
                        out=attn_o[r_beg:r_end],
                        sm_scale=self.sm_scale,
                        kv_gather_buf=reg_buf,
                        cos_sin=cos_sin if use_ascendc else None,
                        positions_i32=pos_i32[r_beg:r_end] if use_ascendc else None,
                        attn_mask_pre=attn_mask_m,
                        has_any_pre=has_any_m,
                        kv_seq_pre=kv_seq_m,
                        attn_mask_add_pre=attn_mask_add_m,
                        cos_step=cos_step[:, r_beg:r_end] if cos_step is not None else None,
                        neg_sin_step=(
                            neg_sin_step[:, r_beg:r_end] if neg_sin_step is not None else None
                        ),
                        out_i8=attn_o_i8[:, r_beg:r_end, :] if attn_o_i8 is not None else None,
                        out_sc=attn_o_sc[:, r_beg:r_end] if attn_o_sc is not None else None,
                        heads_per_group=8,
                        mix_ws_buf=self._mla_mix_ws_buf if use_mix_m else None,
                        swa_rel_i32=mixed_swa_rel_list[reg_idx] if use_mix_m else None,
                        mla_slots_i32=reg_mla_safe if use_mix_m else None,
                        layer_swa_base=layer_swa_base,
                        use_mix_mla=use_mix_m,
                        kv_arena_scale=self.kv_arena_scale,
                    )
                    all_mixed_inv = all_mixed_inv and done_m
                if all_mixed_ok:
                    ran_seq_shared = True
                    inv_rope_done = all_mixed_inv
            if not ran_seq_shared and use_seq_shared:
                assert (
                    seq_valid_swa is not None
                    and seq_base_swa_slots is not None
                    and seq_swa_valid_3d is not None
                    and seq_ids_1d is not None
                    and pos_2d is not None
                )
                cr_l = lw.compress_ratio if self.has_mla_compressor else 0
                cached_ss = seq_shared_cr_cache.get(cr_l)
                if cached_ss is None:
                    _skip_fia_ss = bool(
                        _has_triton_mhc
                        and self.device.type == "npu"
                        and self.head_dim == 512
                        and not self._mix_mla_enabled
                        and (ext_attn is None or not ext_attn.has_attn_sink_softmax_bf16())
                        and ascend_ops._detect_soc_version().startswith("Ascend950")
                    )
                    if cr_l == 0:
                        if (
                            _skip_fia_ss
                            and 1 <= int(seq_swa_valid_3d.shape[1]) <= 256
                            and 0 < int(seq_swa_valid_3d.shape[2]) <= 768
                        ):
                            attn_mask_ss_c: torch.Tensor | None = None
                            has_any_ss_c: torch.Tensor | None = None
                        else:
                            has_any_t = seq_swa_valid_3d.any(dim=-1)
                            mask_b = ~seq_swa_valid_3d
                            mask_b[:, :, 0] = mask_b[:, :, 0] & has_any_t
                            attn_mask_ss_c = mask_b.unsqueeze(1)
                            has_any_ss_c = has_any_t
                        cached_ss = (
                            True,
                            0,
                            None,
                            None,
                            seq_swa_valid_3d,
                            attn_mask_ss_c,
                            has_any_ss_c,
                        )
                    else:
                        lat_pp_l = 128 // cr_l
                        max_c_l = max_seq_len_bound // cr_l
                        pages_l = min(self.bt_width, (max_c_l + lat_pp_l - 1) // lat_pp_l)
                        eff_max_c_l = min(max_c_l, pages_l * lat_pp_l)
                        if eff_max_c_l <= self.index_topk:
                            if eff_max_c_l > 0:
                                c_offs_l = self._comp_arange_npu[:eff_max_c_l]
                                c_i64_l = c_offs_l.to(torch.int64)
                                seq_phys_mla = self._remap_mla_pages_npu(
                                    ascend_ops.gather_bt_2d(
                                        self.mla_bt_npu,
                                        seq_ids_1d[:, None],
                                        (c_i64_l // lat_pp_l)[None, :],
                                    )
                                )
                                seq_mla_rel = (
                                    seq_phys_mla * lat_pp_l
                                    + (c_i64_l % lat_pp_l).to(torch.int32)[None, :]
                                )
                                comp_lens_2d = (pos_2d + 1) // cr_l
                                seq_mla_valid_3d = (
                                    c_offs_l[None, None, :] < comp_lens_2d[:, :, None]
                                ) & (seq_phys_mla[:, None, :] > 0)
                                seq_all_valid_c = torch.cat(
                                    (seq_swa_valid_3d, seq_mla_valid_3d), dim=-1
                                )
                            else:
                                seq_phys_mla = None
                                seq_mla_rel = None
                                seq_all_valid_c = seq_swa_valid_3d
                            if (
                                _skip_fia_ss
                                and 1 <= int(seq_all_valid_c.shape[1]) <= 256
                                and 0 < int(seq_all_valid_c.shape[2]) <= 768
                            ):
                                attn_mask_ss_c = None
                                has_any_ss_c = None
                            else:
                                has_any_t = seq_all_valid_c.any(dim=-1)
                                mask_b = ~seq_all_valid_c
                                mask_b[:, :, 0] = mask_b[:, :, 0] & has_any_t
                                attn_mask_ss_c = mask_b.unsqueeze(1)
                                has_any_ss_c = has_any_t
                            cached_ss = (
                                True,
                                eff_max_c_l,
                                seq_phys_mla,
                                seq_mla_rel,
                                seq_all_valid_c,
                                attn_mask_ss_c,
                                has_any_ss_c,
                            )
                        else:
                            cached_ss = (
                                False,
                                eff_max_c_l,
                                None,
                                None,
                                seq_swa_valid_3d,
                                seq_swa_valid_3d,
                                seq_swa_valid_3d,
                            )
                    seq_shared_cr_cache[cr_l] = cached_ss
                (
                    can_ss,
                    eff_max_c_l,
                    seq_phys_mla_c,
                    seq_mla_rel_c,
                    seq_all_valid_c,
                    attn_mask_c,
                    has_any_c,
                ) = cached_ss
                if can_ss:
                    if live_mixed_mla_keys:
                        live_mixed_mla_keys[0] = None
                    seq_mla_safe: torch.Tensor | None = None
                    mla_key: tuple[int, int] | None = None
                    ss_buf_key: tuple[str, int, int, int, int] | None = None
                    if eff_max_c_l > 0 and seq_phys_mla_c is not None and seq_mla_rel_c is not None:
                        mla_key = (cr_l, lw.kv_src_idx)
                        ss_buf_key = (
                            "seq_shared",
                            int(seq_swa_rel_i32.shape[0]) if seq_swa_rel_i32 is not None else 0,
                            int(seq_swa_rel_i32.shape[1]) if seq_swa_rel_i32 is not None else 0,
                            cr_l,
                            lw.kv_src_idx,
                        )
                        seq_mla_safe = seq_mla_safe_cache.get(mla_key)
                        if seq_mla_safe is None:
                            seq_mla_safe = torch.where(
                                seq_phys_mla_c > 0,
                                self.mla_arena_base[lw.kv_src_idx] + seq_mla_rel_c,
                                zero_i32_scalar,
                            )
                            seq_mla_safe_cache[mla_key] = seq_mla_safe
                    use_mix_ss = (
                        self._mix_mla_enabled
                        and self._mla_mix_ws_buf is not None
                        and seq_swa_rel_i32 is not None
                        and self.local_heads <= 16
                        and int(seq_all_valid_c.shape[2]) <= 640
                    )
                    if use_mix_ss:
                        kv_seq_ss = None
                        seq_all_slots = None
                    elif (
                        ext_attn is not None
                        and self.kv_arena.dtype == torch.bfloat16
                        and ext_attn.has_swa_mla_kv_gather()
                        and seq_swa_rel_i32 is not None
                        and self._mla_gather_kv_buf is not None
                    ):
                        need_mla_copy = (
                            1
                            if (seq_mla_safe is not None and live_mla_buf_key != ss_buf_key)
                            else 0
                        )
                        kv_seq_ss = ext_attn.swa_mla_kv_gather(
                            self.kv_arena,
                            seq_swa_rel_i32,
                            seq_mla_safe,
                            self._mla_gather_kv_buf,
                            layer_swa_base=layer_swa_base,
                            copy_mla=need_mla_copy,
                        )
                        live_mla_buf_key = ss_buf_key
                        seq_all_slots = None
                    else:
                        triton_kv_done = False
                        if (
                            seq_swa_rel_i32 is not None
                            and self._mla_gather_kv_buf is not None
                            and int(seq_swa_rel_i32.shape[0]) >= 1
                            and (
                                int(seq_swa_rel_i32.shape[0])
                                * (
                                    int(seq_swa_rel_i32.shape[1])
                                    + (
                                        int(seq_mla_safe.shape[1])
                                        if seq_mla_safe is not None
                                        else 0
                                    )
                                )
                                <= int(self._mla_gather_kv_buf.shape[0])
                            )
                            and int(self.kv_arena.shape[-1]) == 512
                            and (
                                self.kv_arena.dtype == torch.bfloat16
                                or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                            )
                            and self._mla_gather_kv_buf.dtype == torch.bfloat16
                            and self.kv_arena.storage_offset() == 0
                            and self._mla_gather_kv_buf.storage_offset() == 0
                        ):
                            from xengine_worker.kernels_ascend.triton_mhc import (
                                is_triton_mhc_available,
                                triton_swa_mla_kv_gather,
                            )

                            if is_triton_mhc_available():
                                need_mla_copy = (
                                    1
                                    if (seq_mla_safe is not None and live_mla_buf_key != ss_buf_key)
                                    else 0
                                )
                                kv_seq_ss = triton_swa_mla_kv_gather(
                                    self.kv_arena,
                                    seq_swa_rel_i32,
                                    seq_mla_safe,
                                    self._mla_gather_kv_buf,
                                    layer_swa_base=layer_swa_base,
                                    copy_mla=need_mla_copy,
                                    kv_arena_scale=self.kv_arena_scale,
                                )
                                live_mla_buf_key = ss_buf_key
                                seq_all_slots = None
                                triton_kv_done = True
                        if not triton_kv_done:
                            kv_seq_ss = None
                            live_mla_buf_key = None
                            seq_swa_safe = torch.where(
                                seq_valid_swa,
                                seq_base_swa_slots + layer_swa_base,
                                zero_i32_scalar,
                            )
                            seq_all_slots = (
                                torch.cat((seq_swa_safe, seq_mla_safe), dim=-1)
                                if seq_mla_safe is not None
                                else seq_swa_safe
                            )
                    _, inv_rope_done = ascend_ops.sparse_mla_seq_shared_npu(
                        q,
                        self.kv_arena,
                        lw.attn_sink_f32,
                        seq_all_slots,
                        seq_all_valid_c,
                        out=attn_o,
                        sm_scale=self.sm_scale,
                        kv_gather_buf=self._mla_gather_kv_buf,
                        cos_sin=cos_sin,
                        positions_i32=pos_i32,
                        attn_mask_pre=attn_mask_c,
                        has_any_pre=has_any_c,
                        kv_seq_pre=kv_seq_ss,
                        out_i8=attn_o_i8,
                        out_sc=attn_o_sc,
                        heads_per_group=8,
                        mix_ws_buf=self._mla_mix_ws_buf if use_mix_ss else None,
                        swa_rel_i32=seq_swa_rel_i32 if use_mix_ss else None,
                        mla_slots_i32=seq_mla_safe if use_mix_ss else None,
                        layer_swa_base=layer_swa_base,
                        use_mix_mla=use_mix_ss,
                        fuse_q_rope=defer_q_rope,
                        kv_arena_scale=self.kv_arena_scale,
                    )
                    ran_seq_shared = True

            if not ran_seq_shared and prefill_seq_specs is not None:
                cr_l = lw.compress_ratio if self.has_mla_compressor else 0
                cached_pf = prefill_cr_cache.get(cr_l)
                if cached_pf is None:
                    if cr_l == 0:
                        can_prefill_shared = True
                        eff_max_c_l = 0
                        lat_pp_l = 1
                    else:
                        lat_pp_l = 128 // cr_l
                        max_c_l = max_seq_len_bound // cr_l
                        pages_l = min(self.bt_width, (max_c_l + lat_pp_l - 1) // lat_pp_l)
                        eff_max_c_l = min(max_c_l, pages_l * lat_pp_l)
                        can_prefill_shared = eff_max_c_l <= self.index_topk
                    if (
                        can_prefill_shared
                        and self._mix_sparse_prefill_enabled
                        and prefill_seq_specs
                    ):
                        pf_max_k = (
                            max(int(sp[3].shape[1]) for sp in prefill_seq_specs) + eff_max_c_l
                        )
                        if pf_max_k > 640:
                            can_prefill_shared = False
                    _can_950_pf_batched = bool(
                        can_prefill_shared
                        and not self._mix_mla_enabled
                        and ext_attn is None
                        and _has_triton_mhc
                        and self.device.type == "npu"
                        and self._mla_gather_kv_buf is not None
                        and int(self.kv_arena.shape[-1]) == 512
                        and (
                            self.kv_arena.dtype == torch.bfloat16
                            or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                        )
                        and self._mla_gather_kv_buf.dtype == torch.bfloat16
                        and self.kv_arena.storage_offset() == 0
                        and self._mla_gather_kv_buf.storage_offset() == 0
                        and ascend_ops._detect_soc_version().startswith("Ascend950")
                    )
                    pf_entries: list[
                        tuple[
                            int,
                            int,
                            torch.Tensor,
                            torch.Tensor,
                            torch.Tensor,
                            torch.Tensor | None,
                            torch.Tensor | None,
                            torch.Tensor,
                            torch.Tensor | None,
                            torch.Tensor | None,
                        ]
                    ] = []
                    if can_prefill_shared:
                        # Sub-tile long contiguous sequences (`q_len > pf_tile_w`, e.g. 2048-token
                        # prefill chunks across all 20 SWA-128 `cr_l==0` layers and short-context
                        # `cr_l in (2,4)` chunks) into `w=256` (`eff_max_c_l <= 384`, `k_tot <= 767`)
                        # or `w=128` (`384 < eff_max_c_l <= 512`, `k_tot <= 767`) query tiles so
                        # 950PR BatchedBMM + 56-AIV Triton sink-softmax + InvRoPE runs instead of
                        # `[1, 2048, 2175+]` dense-mask FIA (`5.68x` fewer SWA QK/PV FLOPs).
                        pf_tile_w = 256 if eff_max_c_l <= 384 else 128
                        c_offs_l = self._comp_arange_npu[:eff_max_c_l] if eff_max_c_l > 0 else None
                        c_i64_l = c_offs_l.to(torch.int64) if c_offs_l is not None else None
                        for (
                            s_i,
                            s_beg,
                            s_end,
                            swa_base_2d,
                            swa_valid_2d,
                            swa_valid_3d_s,
                            q_pos_t,
                        ) in prefill_seq_specs:
                            swa_rel_full = torch.where(
                                swa_valid_2d, swa_base_2d, minus_one_i32_scalar
                            )
                            if eff_max_c_l > 0 and c_offs_l is not None and c_i64_l is not None:
                                seq_phys_mla = self._remap_mla_pages_npu(
                                    ascend_ops.gather_bt_2d(
                                        self.mla_bt_npu, s_i, c_i64_l // lat_pp_l
                                    )
                                )
                                seq_mla_rel = (
                                    seq_phys_mla * lat_pp_l + (c_i64_l % lat_pp_l).to(torch.int32)
                                ).unsqueeze(0)
                                seq_phys_mla_2d: torch.Tensor | None = seq_phys_mla.unsqueeze(0)
                                comp_lens_full = (q_pos_t + 1) // cr_l
                                seq_mla_valid_full: torch.Tensor | None = (
                                    (c_offs_l[None, :] < comp_lens_full[:, None])
                                    & (seq_phys_mla[None, :] > 0)
                                ).unsqueeze(0)
                            else:
                                seq_phys_mla_2d = None
                                seq_mla_rel = None
                                seq_mla_valid_full = None

                            seq_q_len = s_end - s_beg
                            if _can_950_pf_batched and pos_np is not None and seq_q_len > pf_tile_w:
                                seq_p_beg = int(pos_np[s_beg])
                                seq_swa_lo = max(0, seq_p_beg - 127)
                                for loc0 in range(0, seq_q_len, pf_tile_w):
                                    loc1 = min(seq_q_len, loc0 + pf_tile_w)
                                    p_sub_beg = seq_p_beg + loc0
                                    p_sub_end = seq_p_beg + loc1 - 1
                                    k_c0 = max(0, p_sub_beg - 127) - seq_swa_lo
                                    k_c1 = (p_sub_end - seq_swa_lo) + 1
                                    swa_b_sub = swa_base_2d[:, k_c0:k_c1]
                                    swa_v_sub = swa_valid_2d[:, k_c0:k_c1]
                                    swa_r_sub = swa_rel_full[:, k_c0:k_c1]
                                    swa_v3_sub = swa_valid_3d_s[:, loc0:loc1, k_c0:k_c1]
                                    if seq_mla_valid_full is not None:
                                        all_v_sub = torch.cat(
                                            (swa_v3_sub, seq_mla_valid_full[:, loc0:loc1, :]),
                                            dim=-1,
                                        )
                                    else:
                                        all_v_sub = swa_v3_sub
                                    pf_entries.append(
                                        (
                                            s_beg + loc0,
                                            s_beg + loc1,
                                            swa_b_sub,
                                            swa_v_sub,
                                            swa_r_sub,
                                            seq_phys_mla_2d,
                                            seq_mla_rel,
                                            all_v_sub,
                                            None,
                                            None,
                                        )
                                    )
                            else:
                                if seq_mla_valid_full is not None:
                                    seq_all_valid_s = torch.cat(
                                        (swa_valid_3d_s, seq_mla_valid_full), dim=-1
                                    )
                                else:
                                    seq_all_valid_s = swa_valid_3d_s
                                if _can_950_pf_batched:
                                    mask_s_opt: torch.Tensor | None = None
                                    has_any_opt: torch.Tensor | None = None
                                else:
                                    has_any_s = seq_all_valid_s.any(dim=-1)
                                    mask_b_s = ~seq_all_valid_s
                                    mask_b_s[:, :, 0] = mask_b_s[:, :, 0] & has_any_s
                                    mask_s_opt = mask_b_s.unsqueeze(1)
                                    has_any_opt = has_any_s
                                pf_entries.append(
                                    (
                                        s_beg,
                                        s_end,
                                        swa_base_2d,
                                        swa_valid_2d,
                                        swa_rel_full,
                                        seq_phys_mla_2d,
                                        seq_mla_rel,
                                        seq_all_valid_s,
                                        mask_s_opt,
                                        has_any_opt,
                                    )
                                )
                    pf_batched: (
                        tuple[
                            int,
                            int,
                            bool,
                            bool,
                            torch.Tensor,
                            torch.Tensor,
                            torch.Tensor,
                            torch.Tensor,
                            torch.Tensor | None,
                            torch.Tensor | None,
                            torch.Tensor,
                        ]
                        | None
                    ) = None
                    if (
                        _can_950_pf_batched
                        and len(pf_entries) >= 1
                        and self._mla_gather_kv_buf is not None
                    ):
                        n_pf_b = len(pf_entries)
                        w_max_b = max(e[1] - e[0] for e in pf_entries)
                        k_swa_max_b = max(int(e[2].shape[1]) for e in pf_entries)
                        k_tot_b = k_swa_max_b + eff_max_c_l
                        if (
                            1 <= w_max_b <= 512
                            and 0 < k_tot_b <= 768
                            and n_pf_b * k_tot_b <= int(self._mla_gather_kv_buf.shape[0])
                        ):
                            q_pad_idx_b = torch.zeros(
                                (n_pf_b * w_max_b,), dtype=torch.int64, device=self.device
                            )
                            pad_src_parts: list[torch.Tensor] = []
                            valid_row_parts: list[torch.Tensor] = []
                            b_swa_rel = torch.full(
                                (n_pf_b, k_swa_max_b),
                                -1,
                                dtype=torch.int32,
                                device=self.device,
                            )
                            b_mla_phys = (
                                torch.zeros(
                                    (n_pf_b, eff_max_c_l),
                                    dtype=torch.int32,
                                    device=self.device,
                                )
                                if eff_max_c_l > 0
                                else None
                            )
                            b_mla_rel = (
                                torch.zeros(
                                    (n_pf_b, eff_max_c_l),
                                    dtype=torch.int32,
                                    device=self.device,
                                )
                                if eff_max_c_l > 0
                                else None
                            )
                            b_valid = torch.zeros(
                                (n_pf_b, w_max_b, k_tot_b),
                                dtype=torch.bool,
                                device=self.device,
                            )
                            is_prefix_contig = pf_entries[0][0] == 0
                            is_uniform_w = True
                            prev_se = 0
                            for idx_b, (
                                sb_b,
                                se_b,
                                swa_b2,
                                _swa_v2,
                                swa_r2,
                                mla_p2,
                                mla_r2,
                                all_v_s,
                                _mask_s,
                                _has_s,
                            ) in enumerate(pf_entries):
                                if idx_b > 0 and sb_b != prev_se:
                                    is_prefix_contig = False
                                prev_se = se_b
                                ql_b = se_b - sb_b
                                if ql_b != w_max_b:
                                    is_uniform_w = False
                                ks_b = int(swa_b2.shape[1])
                                r_ids = torch.arange(
                                    sb_b, se_b, dtype=torch.int64, device=self.device
                                )
                                p_ids = torch.arange(
                                    idx_b * w_max_b,
                                    idx_b * w_max_b + ql_b,
                                    dtype=torch.int64,
                                    device=self.device,
                                )
                                q_pad_idx_b[idx_b * w_max_b : idx_b * w_max_b + ql_b] = r_ids
                                pad_src_parts.append(p_ids)
                                valid_row_parts.append(r_ids)
                                b_swa_rel[idx_b, :ks_b] = swa_r2[0]
                                b_valid[idx_b, :ql_b, :ks_b] = all_v_s[0, :, :ks_b]
                                if (
                                    eff_max_c_l > 0
                                    and b_mla_phys is not None
                                    and b_mla_rel is not None
                                    and mla_p2 is not None
                                    and mla_r2 is not None
                                ):
                                    b_mla_phys[idx_b] = mla_p2[0]
                                    b_mla_rel[idx_b] = mla_r2[0]
                                    b_valid[
                                        idx_b,
                                        :ql_b,
                                        k_swa_max_b : k_swa_max_b + eff_max_c_l,
                                    ] = all_v_s[0, :, ks_b:]
                            if prev_se != prefill_active_end:
                                is_prefix_contig = False
                            is_uniform_contig = bool(
                                is_prefix_contig
                                and is_uniform_w
                                and prefill_active_end > 0
                                and (n_pf_b * w_max_b == prefill_active_end)
                            )
                            pf_batched = (
                                n_pf_b,
                                w_max_b,
                                is_prefix_contig,
                                is_uniform_contig,
                                q_pad_idx_b,
                                torch.cat(pad_src_parts, dim=0),
                                torch.cat(valid_row_parts, dim=0),
                                b_swa_rel,
                                b_mla_phys,
                                b_mla_rel,
                                b_valid,
                            )
                    cached_pf = (can_prefill_shared, pf_entries, pf_batched)
                    prefill_cr_cache[cr_l] = cached_pf
                can_prefill_shared, pf_entries, pf_batched = cached_pf
                if can_prefill_shared:
                    if (
                        pf_batched is not None
                        and self._mla_gather_kv_buf is not None
                        and q.dtype == torch.bfloat16
                        and attn_o.dtype == torch.bfloat16
                        and attn_o.is_contiguous()
                        and attn_o_i8 is None
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            triton_attn_sink_softmax_bf16,
                            triton_inv_rope_64_inplace,
                            triton_swa_mla_kv_gather,
                        )

                        (
                            n_pf_b,
                            w_max_b,
                            is_prefix_contig,
                            is_uniform_contig,
                            q_pad_idx_b,
                            pad_src_idx_b,
                            valid_rows_idx_b,
                            b_swa_rel,
                            b_mla_phys,
                            b_mla_rel,
                            b_valid,
                        ) = pf_batched
                        if live_mixed_mla_keys:
                            live_mixed_mla_keys[0] = None
                        pf_mla_safe: torch.Tensor | None = None
                        pf_mla_key: tuple[int, int] | None = None
                        pf_buf_key: tuple[str, int, int, int, int] | None = None
                        if cr_l > 0 and b_mla_phys is not None and b_mla_rel is not None:
                            pf_mla_key = (cr_l, lw.kv_src_idx)
                            pf_buf_key = (
                                "pf_batched",
                                n_pf_b,
                                int(b_swa_rel.shape[1]),
                                cr_l,
                                lw.kv_src_idx,
                            )
                            pf_mla_safe = pf_mla_safe_cache.get(pf_mla_key)
                            if pf_mla_safe is None:
                                pf_mla_safe = torch.where(
                                    b_mla_phys > 0,
                                    self.mla_arena_base[lw.kv_src_idx] + b_mla_rel,
                                    zero_i32_scalar,
                                )
                                pf_mla_safe_cache[pf_mla_key] = pf_mla_safe
                        need_pf_mla = (
                            1 if (pf_mla_safe is not None and live_mla_buf_key != pf_buf_key) else 0
                        )
                        kv_seq_pf = triton_swa_mla_kv_gather(
                            self.kv_arena,
                            b_swa_rel,
                            pf_mla_safe,
                            self._mla_gather_kv_buf,
                            layer_swa_base=layer_swa_base,
                            copy_mla=need_pf_mla,
                            kv_arena_scale=self.kv_arena_scale,
                        )
                        live_mla_buf_key = pf_buf_key
                        kv_3d_pf = kv_seq_pf.squeeze(2)
                        if is_uniform_contig:
                            q_pad_pf = q[:prefill_active_end].view(
                                n_pf_b, w_max_b * self.local_heads, self.head_dim
                            )
                            scores_pf = torch.bmm(q_pad_pf, kv_3d_pf.transpose(1, 2))
                            triton_attn_sink_softmax_bf16(
                                scores_pf,
                                b_valid,
                                lw.attn_sink_f32,
                                sm_scale=self.sm_scale,
                            )
                            out_3d_pf = attn_o[:prefill_active_end].view(
                                n_pf_b, w_max_b * self.local_heads, self.head_dim
                            )
                            torch.bmm(scores_pf, kv_3d_pf, out=out_3d_pf)
                            triton_inv_rope_64_inplace(
                                attn_o[:prefill_active_end],
                                cos_sin,
                                pos_i32[:prefill_active_end],
                            )
                            if prefill_active_end < rows:
                                attn_o[prefill_active_end:rows].zero_()
                        else:
                            q_pad_pf = q.index_select(0, q_pad_idx_b).view(
                                n_pf_b, w_max_b * self.local_heads, self.head_dim
                            )
                            scores_pf = torch.bmm(q_pad_pf, kv_3d_pf.transpose(1, 2))
                            triton_attn_sink_softmax_bf16(
                                scores_pf,
                                b_valid,
                                lw.attn_sink_f32,
                                sm_scale=self.sm_scale,
                            )
                            ao_pad_pf = torch.bmm(scores_pf, kv_3d_pf).view(
                                n_pf_b * w_max_b, self.local_heads, self.head_dim
                            )
                            if is_prefix_contig:
                                if prefill_active_end > 0:
                                    torch.index_select(
                                        ao_pad_pf,
                                        0,
                                        pad_src_idx_b,
                                        out=attn_o[:prefill_active_end],
                                    )
                                    triton_inv_rope_64_inplace(
                                        attn_o[:prefill_active_end],
                                        cos_sin,
                                        pos_i32[:prefill_active_end],
                                    )
                                if prefill_active_end < rows:
                                    attn_o[prefill_active_end:rows].zero_()
                            else:
                                if prefill_active_end < rows:
                                    attn_o.zero_()
                                ao_sel = ao_pad_pf.index_select(0, pad_src_idx_b)
                                attn_o.index_copy_(0, valid_rows_idx_b, ao_sel)
                                triton_inv_rope_64_inplace(attn_o, cos_sin, pos_i32)
                        ran_seq_shared = True
                        inv_rope_done = True
                    else:
                        live_mla_buf_key = None
                        if live_mixed_mla_keys:
                            live_mixed_mla_keys[0] = None
                        all_inv_done = True
                        mla_base_l = self.mla_arena_base[lw.kv_src_idx] if cr_l > 0 else 0
                        for (
                            s_beg,
                            s_end,
                            swa_base_2d,
                            swa_valid_2d,
                            swa_rel_2d,
                            seq_phys_mla_2d,
                            seq_mla_rel,
                            seq_all_valid_s,
                            attn_mask_s,
                            has_any_s,
                        ) in pf_entries:
                            seq_mla_safe = (
                                torch.where(
                                    seq_phys_mla_2d > 0,
                                    mla_base_l + seq_mla_rel,
                                    zero_i32_scalar,
                                )
                                if (seq_phys_mla_2d is not None and seq_mla_rel is not None)
                                else None
                            )
                            use_mix_pf = (
                                self._mix_mla_enabled
                                and self._mla_mix_ws_buf is not None
                                and self.local_heads <= 16
                                and int(seq_all_valid_s.shape[2]) <= 640
                            )
                            if use_mix_pf:
                                seq_all_slots = None
                            else:
                                seq_swa_safe = torch.where(
                                    swa_valid_2d,
                                    swa_base_2d + layer_swa_base,
                                    zero_i32_scalar,
                                )
                                seq_all_slots = (
                                    torch.cat((seq_swa_safe, seq_mla_safe), dim=-1)
                                    if seq_mla_safe is not None
                                    else seq_swa_safe
                                )
                            _, done_s = ascend_ops.sparse_mla_seq_shared_npu(
                                q[s_beg:s_end],
                                self.kv_arena,
                                lw.attn_sink_f32,
                                seq_all_slots,
                                seq_all_valid_s,
                                out=attn_o[s_beg:s_end],
                                sm_scale=self.sm_scale,
                                kv_gather_buf=self._mla_gather_kv_buf,
                                cos_sin=cos_sin,
                                positions_i32=pos_i32[s_beg:s_end],
                                attn_mask_pre=attn_mask_s,
                                has_any_pre=has_any_s,
                                cos_step=cos_step[:, s_beg:s_end] if cos_step is not None else None,
                                neg_sin_step=(
                                    neg_sin_step[:, s_beg:s_end]
                                    if neg_sin_step is not None
                                    else None
                                ),
                                out_i8=(
                                    attn_o_i8[:, s_beg:s_end, :] if attn_o_i8 is not None else None
                                ),
                                out_sc=attn_o_sc[:, s_beg:s_end] if attn_o_sc is not None else None,
                                heads_per_group=8,
                                mix_ws_buf=self._mla_mix_ws_buf if use_mix_pf else None,
                                swa_rel_i32=swa_rel_2d if use_mix_pf else None,
                                mla_slots_i32=seq_mla_safe if use_mix_pf else None,
                                layer_swa_base=layer_swa_base,
                                use_mix_mla=use_mix_pf,
                                fuse_q_rope=defer_q_rope,
                                kv_arena_scale=self.kv_arena_scale,
                            )
                            all_inv_done = all_inv_done and done_s
                        if prefill_active_end < rows:
                            if attn_o_i8 is not None and attn_o_sc is not None:
                                attn_o_i8[:, prefill_active_end:rows, :].zero_()
                                attn_o_sc[:, prefill_active_end:rows].zero_()
                            else:
                                attn_o[prefill_active_end:rows].zero_()
                        ran_seq_shared = True
                        inv_rope_done = all_inv_done and (
                            len(pf_entries) > 0 or prefill_active_end == 0
                        )

            if not ran_seq_shared and _is_idle_dp_prefill:
                attn_o.zero_()
                inv_rope_done = True
            elif not ran_seq_shared:
                if live_mixed_mla_keys:
                    live_mixed_mla_keys[0] = None
                if valid_swa is None or base_swa_win_slots is None or base_swa_topk is None:
                    win_p = pos_i32[:, None] - 127 + self._w_offs_128[None, :]
                    safe_wp = win_p.clamp(min=0)
                    bt_cols_fb = max(1, int(self.swa_bt_npu.shape[1]))
                    col_fb_i64 = (safe_wp // 128).to(torch.int64)
                    valid_win = (win_p >= 0) & (col_fb_i64 < bt_cols_fb)
                    seq_ids_2d = self.row_seq_ids_npu[:rows, None]
                    phys_swa_p = ascend_ops.gather_bt_2d(
                        self.swa_bt_npu, seq_ids_2d, col_fb_i64.clamp(max=bt_cols_fb - 1)
                    )
                    valid_swa = valid_win & (phys_swa_p > 0)
                    base_swa_win_slots = (phys_swa_p * 128 + (safe_wp % 128)).to(torch.int32)
                    base_swa_topk = torch.where(valid_swa, base_swa_win_slots, minus_one_i32_scalar)
                max_c_layer = (
                    min(self.index_topk, max_seq_len_bound // max(lw.compress_ratio, 1))
                    if (lw.compress_ratio > 0 and self.has_mla_compressor)
                    else 0
                )
                k_topk_layer = 128 + max_c_layer
                use_mix_sparse_swa = (
                    base_swa_topk is not None
                    and self._mix_sparse_prefill_enabled
                    and self._mla_mix_ws_buf is not None
                    and ext_attn is not None
                    and ext_attn.has_mix_sparse_prefill_mla_v2()
                    and attn_backend == "auto"
                    and self.device.type == "npu"
                    and 0 < self.local_heads <= 64
                    and 0 < k_topk_layer <= 640
                    and q.dtype == torch.bfloat16
                    and attn_o.dtype == torch.bfloat16
                    and self.kv_arena.dtype == torch.bfloat16
                    and (
                        int(self._mla_mix_ws_buf.numel()) * int(self._mla_mix_ws_buf.element_size())
                    )
                    >= ascend_ops.mix_sparse_prefill_mla_ws_bytes(self.local_heads, k_topk_layer)
                )
                kv_3d_pre_pr: torch.Tensor | None = None
                valid_i8_pre_pr: torch.Tensor | None = None
                if use_mix_sparse_swa:
                    live_mla_buf_key = None
                    attn_topk_arg: torch.Tensor | None = (
                        self.shared_full_topk_buf[:rows, 128 : 128 + max_c_layer]
                        if max_c_layer > 0
                        else None
                    )
                    swa_base_arg: torch.Tensor | None = base_swa_topk
                elif (
                    _has_triton_mhc
                    and ext_attn is None
                    and attn_backend in ("auto", "eager_bf16")
                    and self.device.type == "npu"
                    and base_swa_topk is not None
                    and self._mla_gather_kv_buf is not None
                    and 1 <= rows <= 128
                    and 128 <= k_topk_layer <= 768
                    and (k_topk_layer % 32) == 0
                    and rows * k_topk_layer
                    <= min(
                        int(self._mla_gather_kv_buf.shape[0]),
                        int(self._mla_per_row_valid_i8.numel()),
                    )
                    and self.head_dim == 512
                    and q.dtype == torch.bfloat16
                    and attn_o.dtype == torch.bfloat16
                    and attn_o.is_contiguous()
                    and (
                        self.kv_arena.dtype == torch.bfloat16
                        or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                    )
                    and self._mla_gather_kv_buf.dtype == torch.bfloat16
                    and self.kv_arena.storage_offset() == 0
                    and self._mla_gather_kv_buf.storage_offset() == 0
                    and ascend_ops._detect_soc_version().startswith("Ascend950")
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        triton_per_row_swa_mla_kv_gather,
                    )

                    per_row_key = (
                        "per_row",
                        rows,
                        k_topk_layer,
                        lw.kv_src_idx if max_c_layer > 0 else -1,
                        mla_topk_epoch if max_c_layer > 0 else 0,
                    )
                    cache_hit = live_mla_buf_key == per_row_key
                    kv_3d_pre_pr, valid_i8_pre_pr = triton_per_row_swa_mla_kv_gather(
                        self.kv_arena,
                        base_swa_topk,
                        self.shared_full_topk_buf if max_c_layer > 0 else None,
                        self._mla_gather_kv_buf,
                        self._mla_per_row_valid_i8,
                        rows=rows,
                        k_tot=k_topk_layer,
                        layer_swa_base=layer_swa_base,
                        mla_col_off=128,
                        copy_mla=1 if (max_c_layer > 0 and not cache_hit) else 0,
                        write_valid=0 if cache_hit else 1,
                        kv_arena_scale=self.kv_arena_scale,
                    )
                    live_mla_buf_key = per_row_key
                    attn_topk_arg = None
                    swa_base_arg = None
                else:
                    live_mla_buf_key = None
                    layer_swa_topk = torch.where(
                        valid_swa,
                        base_swa_win_slots + layer_swa_base,
                        minus_one_i32_scalar,
                    )
                    if max_c_layer > 0:
                        self.shared_full_topk_buf[:rows, :128].copy_(layer_swa_topk)
                        attn_topk_arg = self.shared_full_topk_buf[:rows, :k_topk_layer]
                    else:
                        self.swa_topk_buf[:rows].copy_(layer_swa_topk)
                        attn_topk_arg = self.swa_topk_buf[:rows]
                    swa_base_arg = None

                # Fragmentation-proof upper bound on distinct 64-slot blocks touched across BOTH
                # 64-aligned physical 128-token SWA pages (`<= (rows // 128) + 3 * s_cnt` pages,
                # at most 2 blocks/page) AND 64-aligned physical MLA pages (`<= (bound + 127) // 128 + 1`
                # pages/seq, 2 blocks/page for `cr==1` and 1 block/page for `cr >= 2` even when
                # every physical `cr=2/4` page is maximally scattered across distinct 64-slot blocks).
                if self.kv_arena_scale is not None:
                    s_cnt = max(1, min(eff_num_seqs, rows))
                    swa_blks_ub = 2 * ((rows // 128) + 3 * s_cnt) + 2
                    if lw.compress_ratio > 0 and self.has_mla_compressor and max_c_layer > 0:
                        mla_pages_per_seq = ((max_seq_len_bound + 127) // 128) + 1
                        blks_per_mla_page = max(1, ((128 // lw.compress_ratio) + 63) // 64)
                        mla_blks_ub = (
                            min(
                                s_cnt * mla_pages_per_seq * blks_per_mla_page,
                                rows * max_c_layer,
                            )
                            + 2
                        )
                    else:
                        mla_blks_ub = 0
                    fp8_sfa_blks_hint: int | None = max(1, swa_blks_ub + mla_blks_ub)
                else:
                    fp8_sfa_blks_hint = None
                res_mla = ascend_ops.sparse_mla_forward(
                    q,
                    self.kv_arena,
                    lw.attn_sink_f32,
                    attn_topk_arg,
                    out=attn_o,
                    sm_scale=self.sm_scale,
                    part_o=self.mla_part_o,
                    part_m=self.mla_part_m,
                    part_l=self.mla_part_l,
                    backend=attn_backend,
                    kv_gather_buf=self._mla_gather_kv_buf,
                    cos_sin=cos_sin,
                    positions_i32=pos_i32,
                    out_i8=attn_o_i8,
                    out_sc=attn_o_sc,
                    heads_per_group=8,
                    mix_ws_buf=self._mla_mix_ws_buf,
                    use_mix_sparse=self._mix_sparse_prefill_enabled,
                    swa_base_i32=swa_base_arg,
                    layer_swa_base=layer_swa_base,
                    k_topk=k_topk_layer,
                    fuse_q_rope=defer_q_rope,
                    all_topk_valid=_all_topk_valid_prefill,
                    kv_arena_scale=self.kv_arena_scale,
                    max_active_blocks_hint=fp8_sfa_blks_hint,
                    kv_3d_pre=kv_3d_pre_pr,
                    valid_i8_pre=valid_i8_pre_pr,
                )
                if isinstance(res_mla, tuple):
                    inv_rope_done = res_mla[1]

            if not inv_rope_done:
                if (
                    use_wo_a_i8
                    and attn_o_i8 is not None
                    and attn_o_sc is not None
                    and ext_attn is not None
                    and ext_attn.has_inv_rope_quant()
                ):
                    ext_attn.inv_rope_quant(
                        attn_o,
                        cos_sin,
                        pos_i32,
                        attn_o_i8,
                        attn_o_sc,
                        heads_per_group=8,
                    )
                else:
                    ascend_ops.apply_rope_inplace(
                        attn_o,
                        cos_sin,
                        pos_i32,
                        rope_dim=self.rope_dim,
                        inverse=True,
                        cos_interleave=cos_int,
                        sin_interleave=sin_int,
                    )
                    if use_wo_a_i8 and attn_o_i8 is not None and attn_o_sc is not None:
                        n_og_fb = attn_o_i8.shape[0]
                        heads_per_og_fb = self.local_heads // n_og_fb
                        for g_i in range(n_og_fb):
                            o_g_fb = (
                                attn_o[
                                    :,
                                    g_i * heads_per_og_fb : (g_i + 1) * heads_per_og_fb,
                                    :,
                                ]
                                .reshape(rows, -1)
                                .contiguous()
                            )
                            qg_fb, sg_fb = ascend_ops.dense_dynamic_quant_i8(o_g_fb)
                            attn_o_i8[g_i].copy_(qg_fb)
                            attn_o_sc[g_i].copy_(sg_fb)
            o_lora = self.o_lora_buf[:rows]
            if lw.wo_a_i8_groups is not None and attn_o_i8 is not None and attn_o_sc is not None:
                if len(lw.wo_a_i8_groups) == 1:
                    wg_i8, wg_sc = lw.wo_a_i8_groups[0]
                    o_lora = ascend_ops.dense_w8a8_gemm(
                        attn_o_i8[0],
                        wg_i8,
                        wg_sc,
                        attn_o_sc[0],
                    )
                else:
                    grp_outs_i8 = [
                        ascend_ops.dense_w8a8_gemm(
                            attn_o_i8[g_i],
                            wg_i8,
                            wg_sc,
                            attn_o_sc[g_i],
                        )
                        for g_i, (wg_i8, wg_sc) in enumerate(lw.wo_a_i8_groups)
                    ]
                    torch.cat(grp_outs_i8, dim=-1, out=o_lora)
            elif lw.wo_a_mxfp8_groups is not None:
                n_og = len(lw.wo_a_mxfp8_groups)
                if n_og == 1:
                    wg_mx, wg_sf = lw.wo_a_mxfp8_groups[0]
                    o_lora = ascend_ops.dense_mxfp8_gemm(attn_o.view(rows, -1), wg_mx, wg_sf)
                else:
                    heads_per_og = self.local_heads // n_og
                    if self._wo_a_grp_bufs is not None and len(self._wo_a_grp_bufs) == n_og:
                        grp_outs = []
                        for g_i, (wg_mx, wg_sf) in enumerate(lw.wo_a_mxfp8_groups):
                            o_g = attn_o[
                                :, g_i * heads_per_og : (g_i + 1) * heads_per_og, :
                            ].reshape(rows, -1)
                            g_out = self._wo_a_grp_bufs[g_i][:rows]
                            ascend_ops.dense_mxfp8_gemm(o_g, wg_mx, wg_sf, out=g_out)
                            grp_outs.append(g_out)
                        torch.cat(grp_outs, dim=-1, out=o_lora)
                    else:
                        for g_i, (wg_mx, wg_sf) in enumerate(lw.wo_a_mxfp8_groups):
                            o_g = attn_o[
                                :, g_i * heads_per_og : (g_i + 1) * heads_per_og, :
                            ].reshape(rows, -1)
                            ascend_ops.dense_mxfp8_gemm(
                                o_g,
                                wg_mx,
                                wg_sf,
                                out=o_lora[
                                    :, g_i * self.o_lora_rank : (g_i + 1) * self.o_lora_rank
                                ],
                            )
            elif lw.wo_a_nz_groups is not None:
                n_og = len(lw.wo_a_nz_groups)
                heads_per_og = self.local_heads // n_og
                if self._wo_a_grp_bufs is not None and len(self._wo_a_grp_bufs) == n_og:
                    grp_outs = []
                    for g_i, wg in enumerate(lw.wo_a_nz_groups):
                        o_g = attn_o[:, g_i * heads_per_og : (g_i + 1) * heads_per_og, :].reshape(
                            rows, -1
                        )
                        g_out = self._wo_a_grp_bufs[g_i][:rows]
                        ascend_ops.dense_bf16_gemm(o_g, wg, out=g_out)
                        grp_outs.append(g_out)
                    torch.cat(grp_outs, dim=-1, out=o_lora)
                else:
                    for g_i, wg in enumerate(lw.wo_a_nz_groups):
                        o_g = attn_o[:, g_i * heads_per_og : (g_i + 1) * heads_per_og, :].reshape(
                            rows, -1
                        )
                        ascend_ops.dense_bf16_gemm(
                            o_g,
                            wg,
                            out=o_lora[:, g_i * self.o_lora_rank : (g_i + 1) * self.o_lora_rank],
                        )
            elif lw.wo_a_bf16.dim() == 3:
                n_og = lw.wo_a_bf16.shape[0]
                o_grp = attn_o.view(rows, n_og, -1).transpose(0, 1)
                o_lora.copy_(
                    ascend_ops.dense_bf16_gemm(o_grp, lw.wo_a_bf16)
                    .transpose(0, 1)
                    .reshape(rows, -1)
                )
            else:
                o_flat = attn_o.view(rows, -1)
                if lw.wo_a_bf16.shape[0] == o_flat.shape[1]:
                    ascend_ops.dense_bf16_gemm(o_flat, lw.wo_a_bf16, out=o_lora)
                else:
                    ascend_ops.dense_bf16_gemm(o_flat, lw.wo_a_bf16.t(), out=o_lora)
            need_pad_attn_local = use_sp8 and rows < pad_rows and self._mm_x_pad_buf is not None
            attn_local = (
                self._mm_x_pad_buf[:rows] if need_pad_attn_local else self.sub_local_buf[:rows]
            )
            if lw.wo_b_mxfp8 is not None and lw.wo_b_mxfp8_sf is not None:
                if need_pad_attn_local:
                    ascend_ops.dense_mxfp8_gemm(
                        o_lora, lw.wo_b_mxfp8, lw.wo_b_mxfp8_sf, out=attn_local
                    )
                else:
                    attn_local = ascend_ops.dense_mxfp8_gemm(
                        o_lora, lw.wo_b_mxfp8, lw.wo_b_mxfp8_sf
                    )
            elif lw.wo_b_bf16.shape[1] == self.hidden_size:
                ascend_ops.dense_bf16_gemm(o_lora, lw.wo_b_bf16, out=attn_local)
            else:
                ascend_ops.dense_bf16_gemm(o_lora, lw.wo_b_bf16.t(), out=attn_local)

            if can_aux_overlap_attn:
                assert self._aux_ev_done is not None
                torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
            if use_sp8:
                assert self._mm_x_pad_buf is not None
                attn_rs_in = attn_local if rows == pad_rows else self._mm_x_pad_buf[:pad_rows]
                attn_red = self.sub_red_buf[:mhc_rows]
                self.tp_comm.reduce_scatter_bf16(attn_rs_in, output=attn_red)
            else:
                attn_red = self.sub_red_buf[:rows]
                self.tp_comm.all_reduce_bf16(attn_local, output=attn_red)

            # --- Fused Attention mHC Post-Add -> FFN Pre-Mix + RMSNorm + L2 rstd (+ INT8 quant) ---
            ffn_post = self.tmp_post_buf[:mhc_rows]
            ffn_comb = self.tmp_comb_buf[:mhc_rows]
            use_fused_w8a8_sh = (
                use_sp8
                and lw.shared_w13_i8 is not None
                and lw.shared_w13_i8_scale is not None
                and lw.shared_w2_i8 is not None
                and lw.shared_w2_i8_scale is not None
            )
            qx_slice = self._ffn_qx_buf[:mhc_rows] if use_fused_w8a8_sh else None
            sx_slice = self._ffn_sx_buf[:mhc_rows] if use_fused_w8a8_sh else None
            ascend_ops.mhc_post_pre_rmsnorm(
                attn_red,
                h_cur,
                attn_post,
                attn_comb,
                attn_pre,
                lw.ffn_norm_weight,
                h_out=h_mid,
                normed_out=x_norm_mhc,
                norm_eps=self.norm_eps,
                use_ascendc=use_ascendc,
                rstd_out=mhc_rstd,
                qx_out=qx_slice,
                sx_out=sx_slice,
            )
            defer_ffn_sinkhorn_to_dp_moe = bool(
                ((not use_sp8 and self.use_dp_attn) or use_sp8_ep8) and can_aux_overlap_ffn
            )
            if use_sp8 and not use_sp8_ep8 and can_aux_overlap_ffn:
                # Launch pure-AIV mhc_gemv_sinkhorn on _aux_stream immediately so it runs
                # completely hidden behind pure-Cube sh_w13_i8 + gate_mm (79 us) and joins
                # before MegaMoE (zero cross-stream contention during 16-die MegaMoE!).
                assert (
                    self._aux_stream is not None
                    and self._aux_ev_start is not None
                    and self._aux_ev_done is not None
                )
                cur_s = torch.npu.current_stream(self.device)
                self._aux_ev_start.record(cur_s)
                with torch.npu.stream(self._aux_stream):
                    self._aux_stream.wait_event(self._aux_ev_start)
                    ascend_ops.mhc_mixes_sinkhorn(
                        h_mid,
                        lw.hc_ffn_fn_f32,
                        lw.hc_ffn_scale_f32,
                        lw.hc_ffn_base_f32,
                        pre_out=pm_nxt,
                        post_out=ffn_post,
                        comb_out=ffn_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=mhc_rstd,
                        proj_out=mhc_proj,
                        hc_fn_kn_nd=lw.hc_ffn_fn_kn_nd,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                    self._aux_ev_done.record(self._aux_stream)
            elif not defer_ffn_sinkhorn_to_dp_moe:
                ascend_ops.mhc_mixes_sinkhorn(
                    h_mid,
                    lw.hc_ffn_fn_f32,
                    lw.hc_ffn_scale_f32,
                    lw.hc_ffn_base_f32,
                    pre_out=pm_nxt,
                    post_out=ffn_post,
                    comb_out=ffn_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=mhc_rstd,
                    proj_out=mhc_proj,
                    hc_fn_kn_nd=lw.hc_ffn_fn_kn_nd,
                )
            moe_sub2: torch.Tensor | None = None
            if use_sp8_ep8:
                assert lw.shared_w13_sp_bf16 is not None and lw.shared_w2_sp_bf16 is not None
                aux_ffn_sp_args = (
                    (
                        h_mid,
                        lw.hc_ffn_fn_f32,
                        lw.hc_ffn_scale_f32,
                        lw.hc_ffn_base_f32,
                        pm_nxt,
                        ffn_post,
                        ffn_comb,
                        mhc_rstd,
                        mhc_proj,
                        lw.hc_ffn_fn_kn_nd,
                    )
                    if defer_ffn_sinkhorn_to_dp_moe
                    else None
                )
                moe_red, moe_sub2 = self._run_sp8_ep8_moe_block(
                    x_norm_mhc,
                    m_chunk=m_chunk,
                    moe_backend=moe_backend,
                    gate_weight_f32=lw.gate_weight_f32,
                    gate_bias_f32=lw.gate_bias_f32,
                    gate_bias_vl_f32=lw.gate_bias_vl_f32,
                    shared_w13_sp_bf16=lw.shared_w13_sp_bf16,
                    shared_w2_sp_bf16=lw.shared_w2_sp_bf16,
                    experts_w13_mxfp4_nz=lw.experts_w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=lw.experts_w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=lw.experts_w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=lw.experts_w2_mxfp4_sf,
                    top_k=lw.top_k,
                    expert_start_id=self.expert_start_id,
                    expert_end_id=self.expert_end_id,
                    sh_buf=self.shared_out_buf,
                    sp_image_mask=(
                        is_image_mask[tok_beg : tok_beg + m_chunk].contiguous()
                        if is_image_mask is not None
                        else None
                    ),
                    aux_ffn_sinkhorn=aux_ffn_sp_args,
                    valid_sp_rows=valid_sp,
                )
            elif use_sp8:
                x_slice = x_norm_mhc
                sh_sp = self.shared_out_buf[:m_chunk]
                valid_sp_rows = max(0, min(m_chunk, rows - tok_beg))
                has_vl_bias = is_image_mask is not None and lw.gate_bias_vl_f32 is not None
                sp_img_mask: torch.Tensor | None = None
                if has_vl_bias and is_image_mask is not None:
                    sp_img_mask = torch.zeros((m_chunk,), dtype=torch.bool, device=self.device)
                    if valid_sp_rows > 0:
                        sp_img_mask[:valid_sp_rows].copy_(
                            is_image_mask[tok_beg : tok_beg + valid_sp_rows]
                        )
                router_done = False
                if (
                    not has_vl_bias
                    and use_fused_w8a8_sh
                    and ext_attn is not None
                    and ext_attn.has_swiglu_quant_router_topk()
                    and qx_slice is not None
                    and sx_slice is not None
                    and lw.shared_w2_i8 is not None
                    and lw.shared_w2_i8_scale is not None
                ):
                    qa_sh = self._sh_qa_buf[:m_chunk]
                    sa_sh = self._sh_sa_buf[:m_chunk]
                    topk_w_s = self._sh_topk_w_buf[:m_chunk]
                    topk_ids_s = self._sh_topk_ids_buf[:m_chunk]
                    assert lw.shared_w13_i8 is not None and lw.shared_w13_i8_scale is not None
                    sh_gu = ascend_ops.dense_w8a8_gemm(
                        qx_slice,
                        lw.shared_w13_i8,
                        lw.shared_w13_i8_scale,
                        sx_slice,
                    )
                    r_logits = ascend_ops.dense_bf16_gemm(x_slice, lw.gate_weight_f32)
                    ext_attn.swiglu_quant_router_topk(
                        sh_gu,
                        qa_sh,
                        sa_sh,
                        inter_dim=self.moe_inter_size,
                        swiglu_limit=self.swiglu_limit,
                        logits=r_logits,
                        bias=lw.gate_bias_f32,
                        topk_w=topk_w_s,
                        topk_ids=topk_ids_s,
                        logits_col_off=0,
                        num_experts=self.n_routed_experts,
                        top_k=lw.top_k,
                        valid_rows=valid_sp_rows,
                        route_scale=self.routed_scaling_factor,
                    )
                    sh_sp = ascend_ops.dense_w8a8_gemm(
                        qa_sh,
                        lw.shared_w2_i8,
                        lw.shared_w2_i8_scale,
                        sa_sh,
                    )
                    if self._cube_moe_enabled and valid_sp_rows < m_chunk:
                        topk_ids_s = topk_ids_s.clone()
                        topk_ids_s[valid_sp_rows:].fill_(-1)
                    router_done = True
                elif lw.shared_w13_bf16.numel() > 0:
                    sh_gu = (
                        ascend_ops.dense_bf16_gemm(x_slice, lw.shared_w13_bf16)
                        if lw.shared_w13_bf16.shape[0] == self.hidden_size
                        else ascend_ops.dense_bf16_gemm(x_slice, lw.shared_w13_bf16.t())
                    )
                    sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                    if lw.shared_w2_bf16.shape[1] == self.hidden_size:
                        ascend_ops.dense_bf16_gemm(sh_act, lw.shared_w2_bf16, out=sh_sp)
                    else:
                        ascend_ops.dense_bf16_gemm(sh_act, lw.shared_w2_bf16.t(), out=sh_sp)
                else:
                    assert (
                        lw.shared_w13_i8 is not None
                        and lw.shared_w13_i8_scale is not None
                        and lw.shared_w2_i8 is not None
                        and lw.shared_w2_i8_scale is not None
                    )
                    qx_sh, sx_sh = ascend_ops.dense_dynamic_quant_i8(x_slice)
                    sh_gu = ascend_ops.dense_w8a8_gemm(
                        qx_sh,
                        lw.shared_w13_i8,
                        lw.shared_w13_i8_scale,
                        sx_sh,
                    )
                    sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                    qa_sh, sa_sh = ascend_ops.dense_dynamic_quant_i8(sh_act)
                    ascend_ops.dense_w8a8_gemm(
                        qa_sh,
                        lw.shared_w2_i8,
                        lw.shared_w2_i8_scale,
                        sa_sh,
                        out=sh_sp,
                    )
                if not router_done:
                    topk_w_s, topk_ids_s = ascend_ops.dsv41_router_topk(
                        x_slice,
                        lw.gate_weight_f32,
                        lw.gate_bias_f32,
                        top_k=lw.top_k,
                        route_scale=self.routed_scaling_factor,
                        gate_bias_vl=lw.gate_bias_vl_f32 if has_vl_bias else None,
                        is_image_mask=sp_img_mask,
                    )
                    if tok_beg >= rows:
                        topk_w_s = torch.zeros_like(topk_w_s)
                        if self._cube_moe_enabled:
                            topk_ids_s = torch.full_like(topk_ids_s, -1)
                    elif sp_tok_mask is not None:
                        topk_w_s.mul_(sp_tok_mask)
                        if self._cube_moe_enabled:
                            topk_ids_s = torch.where(sp_tok_mask > 0, topk_ids_s, -1)
                if self._cube_moe_enabled:
                    cube_ext = ascend_ops.get_ascend_ops_extension()
                    assert (
                        cube_ext is not None
                        and lw.cube_moe_w13_nz is not None
                        and lw.cube_moe_w2_nz is not None
                        and lw.cube_moe_w13_sc_f32 is not None
                        and lw.cube_moe_w2_sc_f32 is not None
                        and self._cube_x_pack_buf is not None
                        and self._cube_x_ag_buf is not None
                        and self._cube_slot_eid_buf is not None
                        and self._cube_slot_cnt_buf is not None
                        and self._cube_slot_tok_buf is not None
                        and self._cube_slot_xsc_buf is not None
                        and self._cube_tok_map_buf is not None
                        and self._cube_num_act_buf is not None
                        and self._cube_route_ws_buf is not None
                        and self._cube_a13_zz_buf is not None
                        and self._cube_c13_i32_buf is not None
                        and self._cube_a2_zz_buf is not None
                        and self._cube_a2_sc_buf is not None
                        and self._cube_c2_i32_buf is not None
                        and self._cube_y_all_buf is not None
                        and self._cube_moe_out_buf is not None
                        and self.hccl_group is not None
                    )
                    t_all = m_chunk * self.world_size
                    moe_slice = self._cube_moe_out_buf[:m_chunk]

                    if (
                        (
                            (self._cube_w4a8_enabled and cube_ext.has_mix_w4a8_moe())
                            or (not self._cube_w4a8_enabled and cube_ext.has_mix_w8a8_moe())
                        )
                        and self._cube_ep_comm is not None
                        and self._cube_ep_comm._p2p_enabled
                        and self._cube_ep_comm._p2p_peer_ptrs is not None
                        and self._cube_ep_comm._p2p_epoch is not None
                    ):
                        _mix_fn = (
                            cube_ext.mix_w4a8_moe
                            if self._cube_w4a8_enabled
                            else cube_ext.mix_w8a8_moe
                        )
                        max_m_p2p = min(
                            (8 * 1024 * 1024) // (self.world_size * self.hidden_size * 2),
                            (8 * 1024 * 1024) // (self.world_size * (self.hidden_size + 64)),
                        )
                        for m0 in range(0, m_chunk, max_m_p2p):
                            m1 = min(m_chunk, m0 + max_m_p2p)
                            mc = m1 - m0
                            t_sub = mc * self.world_size
                            _mix_fn(
                                x_slice[m0:m1],
                                topk_ids_s[m0:m1],
                                topk_w_s[m0:m1],
                                lw.cube_moe_w13_nz,
                                lw.cube_moe_w13_sc_f32,
                                lw.cube_moe_w2_nz,
                                lw.cube_moe_w2_sc_f32,
                                self._cube_ep_comm._p2p_peer_ptrs,
                                self._cube_ep_comm._p2p_epoch,
                                self._cube_x_pack_buf[:mc],
                                self._cube_x_ag_buf[:t_sub],
                                self._cube_slot_eid_buf,
                                self._cube_slot_cnt_buf,
                                self._cube_slot_tok_buf,
                                self._cube_slot_xsc_buf,
                                self._cube_tok_map_buf[:t_sub],
                                self._cube_num_act_buf,
                                self._cube_route_ws_buf,
                                self._cube_a13_zz_buf,
                                self._cube_c13_i32_buf,
                                self._cube_a2_zz_buf,
                                self._cube_a2_sc_buf,
                                self._cube_c2_i32_buf,
                                self._cube_y_all_buf[:t_sub],
                                moe_slice[m0:m1],
                                hidden_size=self.hidden_size,
                                inter_dim=self.moe_inter_size,
                                rank=self.rank,
                                world_size=self.world_size,
                                e_lo=self.expert_start_id,
                                e_loc=self.local_num_experts,
                                top_k=lw.top_k,
                                max_slots=self._cube_moe_max_slots,
                                swiglu_limit=self.swiglu_limit,
                            )
                    else:
                        x_pack = self._cube_x_pack_buf[:m_chunk]
                        x_ag = self._cube_x_ag_buf[:t_all]
                        tok_map = self._cube_tok_map_buf[:t_all]
                        y_all = self._cube_y_all_buf[:t_all]
                        cube_ext.cube_moe_quant_pack_meta(x_slice, topk_ids_s, topk_w_s, x_pack)
                        if self._cube_ep_comm is not None:
                            self._cube_ep_comm.all_gather_bytes(x_pack, output=x_ag)
                        else:
                            dist.all_gather_into_tensor(x_ag, x_pack, group=self.hccl_group)
                        cube_ext.cube_moe_route_plan(
                            x_ag,
                            self._cube_slot_eid_buf,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_tok_buf,
                            self._cube_slot_xsc_buf,
                            tok_map,
                            self._cube_num_act_buf,
                            self._cube_route_ws_buf,
                            hidden_size=self.hidden_size,
                            e_lo=self.expert_start_id,
                            e_loc=self.local_num_experts,
                            top_k=lw.top_k,
                            max_slots=self._cube_moe_max_slots,
                        )
                        cube_ext.cube_moe_gather_a_zz(
                            x_ag,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_tok_buf,
                            self._cube_num_act_buf,
                            self._cube_a13_zz_buf,
                            hidden_size=self.hidden_size,
                        )
                        cube_ext.cube_w8a8_gmm(
                            self._cube_a13_zz_buf,
                            lw.cube_moe_w13_nz,
                            self._cube_slot_eid_buf,
                            self._cube_num_act_buf,
                            self._cube_c13_i32_buf,
                            N=2 * self.moe_inter_size,
                            K=self.hidden_size,
                        )
                        cube_ext.cube_moe_swiglu_quant_a2_zz(
                            self._cube_c13_i32_buf,
                            lw.cube_moe_w13_sc_f32,
                            self._cube_slot_eid_buf,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_xsc_buf,
                            self._cube_num_act_buf,
                            self._cube_a2_zz_buf,
                            self._cube_a2_sc_buf,
                            inter_dim=self.moe_inter_size,
                            swiglu_limit=self.swiglu_limit,
                        )
                        cube_ext.cube_w8a8_gmm(
                            self._cube_a2_zz_buf,
                            lw.cube_moe_w2_nz,
                            self._cube_slot_eid_buf,
                            self._cube_num_act_buf,
                            self._cube_c2_i32_buf,
                            N=self.hidden_size,
                            K=self.moe_inter_size,
                        )
                        cube_ext.cube_moe_dequant_reduce(
                            self._cube_c2_i32_buf,
                            lw.cube_moe_w2_sc_f32,
                            self._cube_a2_sc_buf,
                            self._cube_slot_eid_buf,
                            tok_map,
                            x_ag,
                            y_all,
                            top_k=lw.top_k,
                        )
                        if self._cube_ep_comm is not None:
                            self._cube_ep_comm.reduce_scatter_bf16(y_all, output=moe_slice)
                        else:
                            dist.reduce_scatter_tensor(moe_slice, y_all, group=self.hccl_group)
                else:
                    assert (
                        self._mega_moe_op is not None
                        and self._mega_moe_sym_buf is not None
                        and lw.mega_moe_w13_list is not None
                        and lw.mega_moe_w2_list is not None
                        and lw.mega_moe_w13_sc_i64_list is not None
                        and lw.mega_moe_w2_sc_i64_list is not None
                    )
                    if can_aux_overlap_ffn:
                        assert self._aux_ev_done is not None
                        torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
                    wt_mm = (
                        296
                        if self._mega_mxfp4_enabled
                        else (None if lw.mega_moe_b13_list is not None else 258)
                    )
                    mm_active_mask = None if self._mega_mxfp4_enabled else sp_active_mask_i8
                    if m_chunk <= self._mega_moe_call_chunk:
                        moe_slice, _ = self._mega_moe_op(
                            x_slice,
                            topk_ids_s,
                            topk_w_s,
                            lw.mega_moe_w13_list,
                            lw.mega_moe_w2_list,
                            self._mega_moe_sym_buf,
                            l1_weights_sf=lw.mega_moe_w13_sc_i64_list,
                            l2_weights_sf=lw.mega_moe_w2_sc_i64_list,
                            l1_bias=lw.mega_moe_b13_list,
                            l2_bias=lw.mega_moe_b2_list,
                            x_active_mask=mm_active_mask,
                            weight1_type=wt_mm,
                            weight2_type=wt_mm,
                            activation="swiglu",
                            activation_clamp=self.swiglu_limit,
                        )
                    else:
                        mm_chunks: list[torch.Tensor] = []
                        for m0 in range(0, m_chunk, self._mega_moe_call_chunk):
                            m1 = min(m_chunk, m0 + self._mega_moe_call_chunk)
                            sub_mask = None if mm_active_mask is None else mm_active_mask[m0:m1]
                            c_out, _ = self._mega_moe_op(
                                x_slice[m0:m1],
                                topk_ids_s[m0:m1],
                                topk_w_s[m0:m1],
                                lw.mega_moe_w13_list,
                                lw.mega_moe_w2_list,
                                self._mega_moe_sym_buf,
                                l1_weights_sf=lw.mega_moe_w13_sc_i64_list,
                                l2_weights_sf=lw.mega_moe_w2_sc_i64_list,
                                l1_bias=lw.mega_moe_b13_list,
                                l2_bias=lw.mega_moe_b2_list,
                                x_active_mask=sub_mask,
                                weight1_type=wt_mm,
                                weight2_type=wt_mm,
                                activation="swiglu",
                                activation_clamp=self.swiglu_limit,
                            )
                            mm_chunks.append(c_out)
                        moe_slice = torch.cat(mm_chunks, dim=0)
                moe_red = moe_slice
                moe_sub2 = sh_sp
            elif self.use_dp_attn:
                aux_ffn_args = (
                    (
                        h_mid,
                        lw.hc_ffn_fn_f32,
                        lw.hc_ffn_scale_f32,
                        lw.hc_ffn_base_f32,
                        pm_nxt,
                        ffn_post,
                        ffn_comb,
                        mhc_rstd,
                        mhc_proj,
                        lw.hc_ffn_fn_kn_nd,
                    )
                    if defer_ffn_sinkhorn_to_dp_moe
                    else None
                )
                moe_red = self._run_dp_ep_moe_block(
                    x_norm,
                    rows=rows,
                    moe_backend=moe_backend,
                    gate_weight_f32=lw.gate_weight_f32,
                    gate_bias_f32=lw.gate_bias_f32,
                    gate_bias_vl_f32=lw.gate_bias_vl_f32,
                    shared_w13_bf16=lw.shared_w13_bf16,
                    shared_w2_bf16=lw.shared_w2_bf16,
                    experts_w13_bf16=lw.experts_w13_bf16,
                    experts_w2_bf16=lw.experts_w2_bf16,
                    experts_w13_packed=lw.experts_w13_packed,
                    experts_w13_scale=lw.experts_w13_scale,
                    experts_w2_packed=lw.experts_w2_packed,
                    experts_w2_scale=lw.experts_w2_scale,
                    experts_w13_i8=lw.experts_w13_i8,
                    experts_w13_i8_scale=lw.experts_w13_i8_scale,
                    experts_w13_i8_scale_f32=lw.experts_w13_i8_scale_f32,
                    experts_w13_i8_offset=lw.experts_w13_i8_offset,
                    experts_w2_i8=lw.experts_w2_i8,
                    experts_w2_i8_scale=lw.experts_w2_i8_scale,
                    experts_w2_i8_offset=lw.experts_w2_i8_offset,
                    experts_w13_mxfp4_nz=lw.experts_w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=lw.experts_w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=lw.experts_w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=lw.experts_w2_mxfp4_sf,
                    top_k=lw.top_k,
                    expert_start_id=self.expert_start_id if self.moe_ep_size > 1 else 0,
                    expert_end_id=self.expert_end_id if self.moe_ep_size > 1 else 0,
                    sh_buf=self.shared_out_buf,
                    is_image_mask=is_image_mask,
                    aux_ffn_sinkhorn=aux_ffn_args,
                )
            else:
                moe_local = self.sub_local_buf[:rows]
                ascend_ops.dsv41_moe_forward(
                    x_norm,
                    gate_weight_f32=lw.gate_weight_f32,
                    gate_bias_f32=lw.gate_bias_f32,
                    shared_w13_bf16=lw.shared_w13_bf16,
                    shared_w2_bf16=lw.shared_w2_bf16,
                    experts_w13_bf16=lw.experts_w13_bf16,
                    experts_w2_bf16=lw.experts_w2_bf16,
                    experts_w13_packed=lw.experts_w13_packed,
                    experts_w13_scale=lw.experts_w13_scale,
                    experts_w2_packed=lw.experts_w2_packed,
                    experts_w2_scale=lw.experts_w2_scale,
                    experts_w13_i8=lw.experts_w13_i8,
                    experts_w13_i8_scale=lw.experts_w13_i8_scale,
                    experts_w13_i8_scale_f32=lw.experts_w13_i8_scale_f32,
                    experts_w13_i8_offset=lw.experts_w13_i8_offset,
                    experts_w2_i8=lw.experts_w2_i8,
                    experts_w2_i8_scale=lw.experts_w2_i8_scale,
                    experts_w2_i8_offset=lw.experts_w2_i8_offset,
                    experts_w13_mxfp4_nz=lw.experts_w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=lw.experts_w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=lw.experts_w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=lw.experts_w2_mxfp4_sf,
                    top_k=lw.top_k,
                    route_scale=self.routed_scaling_factor,
                    swiglu_limit=self.swiglu_limit,
                    out=moe_local,
                    moe_backend=moe_backend,
                    expert_start_id=self.expert_start_id if self.moe_ep_size > 1 else 0,
                    expert_end_id=self.expert_end_id if self.moe_ep_size > 1 else 0,
                    run_shared=(self.ep_rank == 0),
                    gate_bias_vl=lw.gate_bias_vl_f32 if is_image_mask is not None else None,
                    is_image_mask=is_image_mask,
                )
                moe_red = self.sub_red_buf[:rows]
                self.comm.all_reduce_bf16(moe_local, output=moe_red)
            if lid + 1 < n_layers and self.layers[lid + 1].engram is None:
                nxt_lw = self.layers[lid + 1]
                nxt_use_wq_kv_i8 = bool(
                    use_sp8 and nxt_lw.wq_kv_i8 is not None and nxt_lw.wq_kv_i8_scale is not None
                )
                ascend_ops.mhc_post_pre_rmsnorm(
                    moe_red,
                    h_mid,
                    ffn_post,
                    ffn_comb,
                    pm_nxt,
                    nxt_lw.attn_norm_weight,
                    h_out=h_cur,
                    normed_out=None if nxt_use_wq_kv_i8 else x_norm_mhc,
                    norm_eps=self.norm_eps,
                    use_ascendc=use_ascendc,
                    rstd_out=mhc_rstd,
                    qx_out=self._ffn_qx_buf[:mhc_rows] if nxt_use_wq_kv_i8 else None,
                    sx_out=self._ffn_sx_buf[:mhc_rows] if nxt_use_wq_kv_i8 else None,
                    sub2_out=moe_sub2,
                )
                next_attn_precomputed = True
                next_attn_precomputed_q = nxt_use_wq_kv_i8
            elif lid + 1 == n_layers:
                if use_sp8:
                    assert self._mm_out_ag_buf is not None
                    final_h_sp = x_norm_mhc
                    ascend_ops.mhc_post_pre_rmsnorm(
                        moe_red,
                        h_mid,
                        ffn_post,
                        ffn_comb,
                        pm_nxt,
                        self.final_norm_weight,
                        h_out=h_cur,
                        normed_out=final_h_sp,
                        norm_eps=self.norm_eps,
                        use_ascendc=use_ascendc,
                        rstd_out=None,
                        sub2_out=moe_sub2,
                    )
                    # Defer TP AllGather of final_h_sp if DSpark will merge it with mx_sp!
                    can_merge_tail_ag = (
                        self.dspark_enabled
                        and self.dspark_aux_cat_buf is not None
                        and self.dspark_main_x_buf is not None
                        and self._mm_x_pad_buf is not None
                        and 2 * pad_rows <= int(self._mm_out_ag_buf.shape[0])
                        and 2 * mhc_rows <= int(self._mm_x_pad_buf.shape[0])
                    )
                    if not can_merge_tail_ag:
                        final_ag = self._mm_out_ag_buf[:pad_rows]
                        self.tp_comm.all_gather_bf16(final_h_sp, output=final_ag)
                        final_h.copy_(final_ag[:rows])
                else:
                    ascend_ops.mhc_post_pre_rmsnorm(
                        moe_red,
                        h_mid,
                        ffn_post,
                        ffn_comb,
                        pm_nxt,
                        self.final_norm_weight,
                        h_out=h_cur,
                        normed_out=final_h,
                        norm_eps=self.norm_eps,
                        use_ascendc=use_ascendc,
                        rstd_out=None,
                        sub2_out=moe_sub2,
                    )
                final_precomputed = True
            else:
                if moe_sub2 is not None:
                    moe_red.add_(moe_sub2)
                ascend_ops.mhc_post(
                    moe_red,
                    h_mid,
                    ffn_post,
                    ffn_comb,
                    out=h_cur,
                    use_ascendc=use_ascendc,
                )
                pm_cur.copy_(pm_nxt)

        if not final_precomputed:
            ascend_ops.mhc_pre_rmsnorm(
                self.h_stream_buf[0][:rows],
                self.pre_mix_buf[0][:rows],
                self.final_norm_weight,
                normed_out=final_h,
                norm_eps=self.norm_eps,
            )
        if (
            self.dspark_enabled
            and self.dspark_aux_cat_buf is not None
            and self.dspark_main_x_buf is not None
        ):
            if use_sp8:
                assert self._mm_out_ag_buf is not None
                if (
                    self.dspark_main_proj_mxfp8 is not None
                    and self.dspark_main_proj_mxfp8_sf is not None
                ):
                    mx_sp = ascend_ops.dense_mxfp8_gemm(
                        self.dspark_aux_cat_buf[:mhc_rows],
                        self.dspark_main_proj_mxfp8,
                        self.dspark_main_proj_mxfp8_sf,
                    )
                else:
                    mx_sp = self.sub_local_buf[:mhc_rows]
                    if self.dspark_main_proj_bf16.shape[1] == self.hidden_size:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:mhc_rows],
                            self.dspark_main_proj_bf16,
                            out=mx_sp,
                        )
                    else:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:mhc_rows],
                            self.dspark_main_proj_bf16.t(),
                            out=mx_sp,
                        )
                ascend_ops.rmsnorm_bf16(
                    mx_sp, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx_sp
                )
                if (
                    final_precomputed
                    and self._mm_x_pad_buf is not None
                    and 2 * pad_rows <= int(self._mm_out_ag_buf.shape[0])
                    and 2 * mhc_rows <= int(self._mm_x_pad_buf.shape[0])
                ):
                    # Pack [final_h_sp, mx_sp] into ONE TP AllGather (saves 1 HCCS sync/step!).
                    tail_in = self._mm_x_pad_buf[: 2 * mhc_rows]
                    tail_in[:mhc_rows].copy_(self.normed_buf[:mhc_rows])
                    tail_in[mhc_rows:].copy_(mx_sp)
                    tail_ag = self._mm_out_ag_buf[: 2 * pad_rows]
                    self.tp_comm.all_gather_bf16(tail_in, output=tail_ag)
                    tail_4d = tail_ag.view(self.tp_size, 2, mhc_rows, self.hidden_size)
                    final_h.copy_(tail_4d[:, 0, :, :].reshape(pad_rows, self.hidden_size)[:rows])
                    mx = self.dspark_main_x_buf[:rows]
                    mx.copy_(tail_4d[:, 1, :, :].reshape(pad_rows, self.hidden_size)[:rows])
                else:
                    mx_ag = self._mm_out_ag_buf[:pad_rows]
                    self.tp_comm.all_gather_bf16(mx_sp, output=mx_ag)
                    mx = self.dspark_main_x_buf[:rows]
                    mx.copy_(mx_ag[:rows])
            else:
                mx = self.dspark_main_x_buf[:rows]
                if (
                    self.dspark_main_proj_mxfp8 is not None
                    and self.dspark_main_proj_mxfp8_sf is not None
                ):
                    mx_raw = ascend_ops.dense_mxfp8_gemm(
                        self.dspark_aux_cat_buf[:rows],
                        self.dspark_main_proj_mxfp8,
                        self.dspark_main_proj_mxfp8_sf,
                    )
                    ascend_ops.rmsnorm_bf16(
                        mx_raw, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx
                    )
                else:
                    if self.dspark_main_proj_bf16.shape[1] == self.hidden_size:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:rows], self.dspark_main_proj_bf16, out=mx
                        )
                    else:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:rows], self.dspark_main_proj_bf16.t(), out=mx
                        )
                    ascend_ops.rmsnorm_bf16(
                        mx, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx
                    )
            if self.mtp_layers:
                ext_mtp = ascend_ops.get_ascend_ops_extension() if use_ascendc else None
                kv_2d = self.kv_arena.view(-1, self.head_dim)
                kv3: torch.Tensor | None = None
                if self.mtp_wkv_fused_mxfp8 is not None and self.mtp_wkv_fused_mxfp8_sf is not None:
                    kv3 = ascend_ops.dense_mxfp8_gemm(
                        mx, self.mtp_wkv_fused_mxfp8, self.mtp_wkv_fused_mxfp8_sf
                    )
                elif self.mtp_wkv_fused_bf16 is not None and self._mtp_kv3_buf is not None:
                    kv3 = self._mtp_kv3_buf[:rows]
                    ascend_ops.dense_bf16_gemm(mx, self.mtp_wkv_fused_bf16, out=kv3)
                if kv3 is not None:
                    fused_mtp3_done = False
                    if (
                        ext_mtp is None
                        and _has_triton_mhc
                        and self.device.type == "npu"
                        and len(self.mtp_layers) == 3
                        and rows >= 1
                        and self.head_dim in (128, 256, 512)
                        and self.rope_dim == 64
                        and kv3.dtype == torch.bfloat16
                        and kv3.is_contiguous()
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            triton_mtp3_kv_norm_rope_scatter,
                        )

                        triton_mtp3_kv_norm_rope_scatter(
                            kv3[:rows],
                            self.mtp_layers[0].kv_norm_weight,
                            self.mtp_layers[1].kv_norm_weight,
                            self.mtp_layers[2].kv_norm_weight,
                            self.swa_cos_sin_npu,
                            pos_i32,
                            swa_write_base,
                            self.kv_arena,
                            base0=self.swa_arena_base[self.mtp_layers[0].arena_swa_layer_idx],
                            base1=self.swa_arena_base[self.mtp_layers[1].arena_swa_layer_idx],
                            base2=self.swa_arena_base[self.mtp_layers[2].arena_swa_layer_idx],
                            norm_eps=self.norm_eps,
                            arena_scale=self.kv_arena_scale,
                        )
                        fused_mtp3_done = True
                    for stg_i, stage in enumerate(self.mtp_layers if not fused_mtp3_done else ()):
                        mkv = self.kv_buf[:rows]
                        mkv.copy_(kv3[:, stg_i * self.head_dim : (stg_i + 1) * self.head_dim])
                        m_base = self.swa_arena_base[stage.arena_swa_layer_idx]
                        if ext_mtp is not None and self.kv_arena.dtype == torch.bfloat16:
                            ext_mtp.kv_norm_rope_scatter(
                                mkv,
                                stage.kv_norm_weight,
                                self.swa_cos_sin_npu,
                                pos_i32,
                                swa_write_base,
                                self.kv_arena,
                                arena_base=m_base,
                                eps=self.norm_eps,
                            )
                        else:
                            fused_mtp_kv = False
                            if (
                                rows >= 1
                                and self.head_dim in (128, 256, 512)
                                and self.rope_dim == 64
                                and mkv.dtype == torch.bfloat16
                                and mkv.is_contiguous()
                            ):
                                from xengine_worker.kernels_ascend.triton_mhc import (
                                    is_triton_mhc_available,
                                    triton_kv_norm_rope_scatter,
                                )

                                if is_triton_mhc_available():
                                    triton_kv_norm_rope_scatter(
                                        mkv,
                                        stage.kv_norm_weight,
                                        self.swa_cos_sin_npu,
                                        pos_i32,
                                        swa_write_base,
                                        self.kv_arena,
                                        arena_base=m_base,
                                        norm_eps=self.norm_eps,
                                        arena_scale=self.kv_arena_scale,
                                    )
                                    fused_mtp_kv = True
                            if not fused_mtp_kv:
                                ascend_ops.rmsnorm_bf16(
                                    mkv, stage.kv_norm_weight, eps=self.norm_eps, out=mkv
                                )
                                ascend_ops.apply_rope_inplace(
                                    mkv.unsqueeze(1),
                                    self.swa_cos_sin_npu,
                                    pos_i32,
                                    rope_dim=self.rope_dim,
                                    inverse=False,
                                )
                                mtp_slots_i64 = (m_base + swa_write_base).to(torch.int64)
                                if self.kv_arena_scale is not None:
                                    ascend_ops.quant_scatter_fp8_kv_rows(
                                        mkv, mtp_slots_i64, self.kv_arena, self.kv_arena_scale
                                    )
                                else:
                                    kv_2d.index_copy_(0, mtp_slots_i64, mkv)
                else:
                    for stage in self.mtp_layers:
                        mkv = self.kv_buf[:rows]
                        if stage.wkv_bf16.shape[0] == self.hidden_size:
                            torch.mm(mx, stage.wkv_bf16, out=mkv)
                        else:
                            torch.matmul(mx, stage.wkv_bf16.t(), out=mkv)
                        m_base = self.swa_arena_base[stage.arena_swa_layer_idx]
                        if ext_mtp is not None and self.kv_arena.dtype == torch.bfloat16:
                            ext_mtp.kv_norm_rope_scatter(
                                mkv,
                                stage.kv_norm_weight,
                                self.swa_cos_sin_npu,
                                pos_i32,
                                swa_write_base,
                                self.kv_arena,
                                arena_base=m_base,
                                eps=self.norm_eps,
                            )
                        else:
                            fused_mtp_kv = False
                            if (
                                rows >= 1
                                and self.head_dim in (128, 256, 512)
                                and self.rope_dim == 64
                                and mkv.dtype == torch.bfloat16
                                and mkv.is_contiguous()
                            ):
                                from xengine_worker.kernels_ascend.triton_mhc import (
                                    is_triton_mhc_available,
                                    triton_kv_norm_rope_scatter,
                                )

                                if is_triton_mhc_available():
                                    triton_kv_norm_rope_scatter(
                                        mkv,
                                        stage.kv_norm_weight,
                                        self.swa_cos_sin_npu,
                                        pos_i32,
                                        swa_write_base,
                                        self.kv_arena,
                                        arena_base=m_base,
                                        norm_eps=self.norm_eps,
                                        arena_scale=self.kv_arena_scale,
                                    )
                                    fused_mtp_kv = True
                            if not fused_mtp_kv:
                                ascend_ops.rmsnorm_bf16(
                                    mkv, stage.kv_norm_weight, eps=self.norm_eps, out=mkv
                                )
                                ascend_ops.apply_rope_inplace(
                                    mkv.unsqueeze(1),
                                    self.swa_cos_sin_npu,
                                    pos_i32,
                                    rope_dim=self.rope_dim,
                                    inverse=False,
                                )
                                mtp_slots_i64 = (m_base + swa_write_base).to(torch.int64)
                                if self.kv_arena_scale is not None:
                                    ascend_ops.quant_scatter_fp8_kv_rows(
                                        mkv, mtp_slots_i64, self.kv_arena, self.kv_arena_scale
                                    )
                                else:
                                    kv_2d.index_copy_(0, mtp_slots_i64, mkv)
        return final_h

    def _gather_tp_logits_for_sampler(self, local_logits: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1:
            return local_logits
        num_rows, local_v = local_logits.shape
        gathered = torch.empty(
            (self.tp_size, num_rows, local_v),
            dtype=local_logits.dtype,
            device=local_logits.device,
        )
        self.tp_comm.all_gather_bf16(
            local_logits.contiguous(),
            output=gathered.view(self.tp_size * num_rows, local_v),
        )
        return gathered.permute(1, 0, 2).reshape(num_rows, self.tp_size * local_v)

    def _sample_dp2_stochastic_post_logits(
        self,
        *,
        plan: StepPlanView,
        logits: torch.Tensor,
        num_sample: int,
        local_num_sample: int,
        dp_stride: int,
        parity: int,
        loc_sample_plan_idxs: list[int],
        loc_sample_slots_list: list[int],
        use_penalty: bool,
        use_logit_mask: bool,
    ) -> None:
        ag_rows = max(local_num_sample, 1)
        gathered_full = self._gather_tp_logits_for_sampler(logits[:ag_rows])
        if local_num_sample > 0:
            from xengine_worker.sampler import sample_tp8_logits

            p_idxs = np.asarray(loc_sample_plan_idxs, dtype=np.intp)
            self._temp_np[parity][:local_num_sample] = plan.temperatures(num_sample)[p_idxs]
            self._top_p_np[parity][:local_num_sample] = plan.top_p(num_sample)[p_idxs]
            self._top_k_np[parity][:local_num_sample] = plan.top_k(num_sample)[p_idxs]
            self._seed_np[parity][:local_num_sample] = plan.rng_seeds(num_sample).view(np.int64)[
                p_idxs
            ]
            self._temp_npu[parity][:local_num_sample].copy_(
                self._temp_cpu[parity][:local_num_sample], non_blocking=True
            )
            self._top_p_npu[parity][:local_num_sample].copy_(
                self._top_p_cpu[parity][:local_num_sample], non_blocking=True
            )
            self._top_k_npu[parity][:local_num_sample].copy_(
                self._top_k_cpu[parity][:local_num_sample], non_blocking=True
            )
            self._seed_npu[parity][:local_num_sample].copy_(
                self._seed_cpu[parity][:local_num_sample], non_blocking=True
            )

            active_pen_state: SlotPenaltyState | None = None
            slots_t: torch.Tensor | None = None
            reset_t: torch.Tensor | None = None
            pres_t: torch.Tensor | None = None
            freq_t: torch.Tensor | None = None
            if use_penalty:
                if self._penalty_state is None:
                    self._penalty_state = SlotPenaltyState(self.max_seqs + 1, device=self.device)
                active_pen_state = self._penalty_state
                self._pen_pres_np[parity][:local_num_sample] = plan.presence_penalties(num_sample)[
                    p_idxs
                ]
                self._pen_freq_np[parity][:local_num_sample] = plan.frequency_penalties(num_sample)[
                    p_idxs
                ]
                self._pen_reset_np[parity][:local_num_sample] = plan.penalty_reset_mask(num_sample)[
                    p_idxs
                ]
                self._pen_slots_np[parity][:local_num_sample] = np.asarray(
                    loc_sample_slots_list, dtype=np.int64
                )
                pres_t = self._pen_pres_npu[parity][:local_num_sample]
                freq_t = self._pen_freq_npu[parity][:local_num_sample]
                reset_t = self._pen_reset_npu[parity][:local_num_sample]
                slots_t = self._pen_slots_npu[parity][:local_num_sample]
                pres_t.copy_(self._pen_pres_cpu[parity][:local_num_sample], non_blocking=True)
                freq_t.copy_(self._pen_freq_cpu[parity][:local_num_sample], non_blocking=True)
                reset_t.copy_(self._pen_reset_cpu[parity][:local_num_sample], non_blocking=True)
                slots_t.copy_(self._pen_slots_cpu[parity][:local_num_sample], non_blocking=True)

            mask_flags_t: torch.Tensor | None = None
            mask_bits_t: torch.Tensor | None = None
            if use_logit_mask:
                needed_words = max(1, (self.vocab_size + 31) // 32)
                raw_bits = plan.logit_mask_bits(num_sample).view(np.int32)
                mask_flags_t = torch.from_numpy(
                    plan.logit_mask_row_flags(num_sample)[p_idxs].copy()
                ).to(self.device, non_blocking=True)
                mask_bits_t = torch.from_numpy(
                    raw_bits[p_idxs, : min(raw_bits.shape[1], needed_words)].copy()
                ).to(self.device, non_blocking=True)

            active_temp = self._temp_np[parity][:local_num_sample]
            active_tk = self._top_k_np[parity][:local_num_sample]
            active_tp = self._top_p_np[parity][:local_num_sample]
            all_greedy_hint = bool((active_temp <= 0.0).all())
            max_top_k_hint = int(active_tk.max()) if bool((active_tk > 0).all()) else 0
            no_trunc_hint = bool((active_tk <= 0).all()) and bool((active_tp >= 1.0).all())
            full_logits = gathered_full[:local_num_sample]
            sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
                full_logits,
                temperatures=self._temp_npu[parity][:local_num_sample],
                top_p=self._top_p_npu[parity][:local_num_sample],
                top_k=self._top_k_npu[parity][:local_num_sample],
                rng_seeds=self._seed_npu[parity][:local_num_sample],
                tp_group=None,
                world_size=1,
                vocab_size=self.vocab_size,
                penalty_state=active_pen_state,
                slots=slots_t,
                reset_mask=reset_t,
                presence_penalties=pres_t,
                frequency_penalties=freq_t,
                logit_mask_row_flags=mask_flags_t,
                logit_mask_bits=mask_bits_t,
                return_top2=True,
                max_top_k_hint=max_top_k_hint,
                no_truncation_hint=no_trunc_hint,
                all_greedy_hint=all_greedy_hint,
            )
            self.dp_out_tokens_local[parity][:local_num_sample, 0].copy_(sampled)
            self.dp_out_tokens_local[parity][:local_num_sample, 1].copy_(ru_toks)
            self.dp_out_logprobs_local[parity][:local_num_sample, 0].copy_(
                sampled_lps.view(torch.int32)
            )
            self.dp_out_logprobs_local[parity][:local_num_sample, 1].copy_(ru_lps.view(torch.int32))
            self.dp_out_packed_local[parity][:local_num_sample, :2].copy_(
                self.dp_out_tokens_local[parity][:local_num_sample]
            )
            self.dp_out_packed_local[parity][:local_num_sample, 2:].copy_(
                self.dp_out_logprobs_local[parity][:local_num_sample]
            )
        self._dp_allgather_top2(dp_stride, parity)

    def _dp_allgather_top2(self, n_rows: int, parity: int) -> None:
        packed_all = self.dp_out_packed_all[parity][: self.dp_size * n_rows]
        self.dp_comm.all_gather_i32(self.dp_out_packed_local[parity][:n_rows], output=packed_all)
        self.out_tokens_npu[parity][: self.dp_size * n_rows].copy_(packed_all[:, :2])
        self.out_logprobs_npu[parity][: self.dp_size * n_rows].copy_(packed_all[:, 2:])

    def _compute_lm_head(
        self,
        hidden: torch.Tensor | None,
        *,
        out: torch.Tensor,
        qx: torch.Tensor | None = None,
        sx: torch.Tensor | None = None,
        for_dspark: bool = False,
    ) -> torch.Tensor:
        """Compute TP-sharded LM head logits (exact BF16 on backbone; W8A8 NZ on DSpark)."""
        if (
            for_dspark
            and self.dspark_lm_head_mxfp8 is not None
            and self.dspark_lm_head_mxfp8_sf is not None
        ):
            assert hidden is not None
            return ascend_ops.dense_mxfp8_gemm(
                hidden,
                self.dspark_lm_head_mxfp8,
                self.dspark_lm_head_mxfp8_sf,
            )
        if (
            for_dspark
            and self.dspark_lm_head_i8 is not None
            and self.dspark_lm_head_i8_scale is not None
        ):
            if qx is None or sx is None:
                assert hidden is not None
                qx, sx = ascend_ops.dense_dynamic_quant_i8(hidden)
            return ascend_ops.dense_w8a8_gemm(
                qx,
                self.dspark_lm_head_i8,
                self.dspark_lm_head_i8_scale,
                sx,
            )
        assert hidden is not None
        ascend_ops.dense_bf16_gemm(hidden, self.lm_head_weight.t(), out=out)
        return out

    def _run_decode_bucket_forward(
        self, bucket: int, parity: int, *, max_seq_len_bound: int = 128
    ) -> None:
        final_h = self._forward_backbone(
            rows=bucket,
            num_seqs=bucket,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=1,
            qsl_np=None,
        )
        logits = self._compute_lm_head(final_h, out=self.logits_buf[:bucket])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(bucket, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _run_verify_bucket_forward(
        self, bucket_seqs: int, width: int, parity: int, *, max_seq_len_bound: int = 512
    ) -> None:
        rows = bucket_seqs * width
        final_h = self._forward_backbone(
            rows=rows,
            num_seqs=bucket_seqs,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=width,
            qsl_np=None,
        )
        logits = self._compute_lm_head(final_h, out=self.logits_buf[:rows])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(rows, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _run_prefill_bucket_forward(
        self, pb: int, pw: int, parity: int, *, max_seq_len_bound: int = 512
    ) -> None:
        """Prefill NPUGraph forward computing LM head + Top-2 only on the `pb` sample rows."""
        rows = pb * pw
        final_h = self._forward_backbone(
            rows=rows,
            num_seqs=pb,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=pw,
            qsl_np=None,
        )
        sample_h = final_h.index_select(0, self._mixed_p_sample_npu[:pb])
        logits = self._compute_lm_head(sample_h, out=self.logits_buf[:pb])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(pb, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _run_mixed_bucket_forward(
        self,
        v_bucket: int,
        v_width: int,
        p_bucket: int,
        p_width: int,
        parity: int,
        *,
        max_seq_len_bound: int = 512,
    ) -> None:
        v_rows = v_bucket * v_width
        p_rows = p_bucket * p_width
        rows = v_rows + p_rows
        n_out = v_rows + p_bucket
        final_h = self._forward_backbone(
            rows=rows,
            num_seqs=v_bucket + p_bucket,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=0,
            qsl_np=None,
            mixed_spec=(v_bucket, v_width, p_bucket, p_width),
        )
        p_sample_h = final_h.index_select(0, self._mixed_p_sample_npu[:p_bucket])
        sample_h = torch.cat((final_h[:v_rows], p_sample_h), dim=0)
        logits = self._compute_lm_head(sample_h, out=self.logits_buf[:n_out])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(n_out, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _ensure_dp_moe_fallback_buffers(self) -> None:
        """Lazily allocate non-MegaMoE DP MoE gather/reduce scratch if fallback is ever entered."""
        dp_max_r = self._dp_max_r
        if self.moe_x_all_buf is None:
            self.moe_x_all_buf = torch.zeros(
                (dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
        if self.moe_local_all_buf is None:
            self.moe_local_all_buf = torch.zeros(
                (dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
        if self.moe_red_all_buf is None:
            self.moe_red_all_buf = torch.zeros(
                (dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
        max_moe_top_k = max(
            self.num_experts_per_tok,
            self.dspark_top_k,
            *(m.top_k for m in self.mtp_layers),
        )
        if self._moe_y_pad_buf is None:
            self._moe_y_pad_buf = torch.zeros(
                (dp_max_r * max_moe_top_k + 1, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        if self._gmm_mxfp4_enabled and (self.hidden_size % 64) == 0:
            from xengine_worker.ascend_config import mxfp8_router_packed_bytes

            dp_packed_cols = mxfp8_router_packed_bytes(self.hidden_size, max_moe_top_k)
            if self._moe_dp_packed_loc_buf is None:
                self._moe_dp_packed_loc_buf = torch.zeros(
                    (dp_max_r // max(self.dp_size, 1), dp_packed_cols),
                    dtype=torch.int8,
                    device=self.device,
                )
            if self._moe_dp_packed_all_buf is None:
                self._moe_dp_packed_all_buf = torch.zeros(
                    (dp_max_r, dp_packed_cols), dtype=torch.int8, device=self.device
                )
            if self._moe_pre_x_fp8_buf is None:
                self._moe_pre_x_fp8_buf = torch.zeros(
                    (dp_max_r, self.hidden_size), dtype=torch.int8, device=self.device
                )
            if self._moe_pre_x_sf_buf is None:
                self._moe_pre_x_sf_buf = torch.zeros(
                    (dp_max_r, self.hidden_size // 32), dtype=torch.int8, device=self.device
                )
            if self._moe_pre_topk_ids_buf is None:
                self._moe_pre_topk_ids_buf = torch.zeros(
                    (dp_max_r, max_moe_top_k),
                    dtype=torch.int32,
                    device=self.device,
                )
            if self._moe_pre_topk_w_buf is None:
                self._moe_pre_topk_w_buf = torch.zeros(
                    (dp_max_r, max_moe_top_k),
                    dtype=torch.float32,
                    device=self.device,
                )
            if self.dp_size == 2 and self.tp_size == 4 and (self.hidden_size % 1024) == 0:
                loc_max_r = dp_max_r // 2
                hier_q_bytes = (loc_max_r * dp_packed_cols + 3) // 4
                hier_e_q = (loc_max_r * self.hidden_size + 3) // 4
                if self._moe_hier_dp_send_buf is None:
                    self._moe_hier_dp_send_buf = torch.zeros(
                        (hier_q_bytes,), dtype=torch.int8, device=self.device
                    )
                if self._moe_hier_dp_recv_buf is None:
                    self._moe_hier_dp_recv_buf = torch.zeros(
                        (2 * hier_q_bytes,), dtype=torch.int8, device=self.device
                    )
                if self._moe_hier_tp_send_buf is None:
                    self._moe_hier_tp_send_buf = torch.zeros(
                        (hier_q_bytes,), dtype=torch.int8, device=self.device
                    )
                if self._moe_hier_rs_tp_buf is None:
                    self._moe_hier_rs_tp_buf = torch.zeros(
                        (2 * hier_e_q,), dtype=torch.bfloat16, device=self.device
                    )
                if self._moe_hier_rs_dp_buf is None:
                    self._moe_hier_rs_dp_buf = torch.zeros(
                        (hier_e_q,), dtype=torch.bfloat16, device=self.device
                    )

    def _run_dp_ep_moe_block(
        self,
        x_norm: torch.Tensor,
        *,
        rows: int,
        moe_backend: str,
        gate_weight_f32: torch.Tensor,
        gate_bias_f32: torch.Tensor,
        gate_bias_vl_f32: torch.Tensor | None,
        shared_w13_bf16: torch.Tensor,
        shared_w2_bf16: torch.Tensor,
        experts_w13_bf16: torch.Tensor | None,
        experts_w2_bf16: torch.Tensor | None,
        experts_w13_packed: torch.Tensor | None,
        experts_w13_scale: torch.Tensor | None,
        experts_w2_packed: torch.Tensor | None,
        experts_w2_scale: torch.Tensor | None,
        experts_w13_i8: torch.Tensor | None,
        experts_w13_i8_scale: torch.Tensor | None,
        experts_w13_i8_scale_f32: torch.Tensor | None,
        experts_w13_i8_offset: torch.Tensor | None,
        experts_w2_i8: torch.Tensor | None,
        experts_w2_i8_scale: torch.Tensor | None,
        experts_w2_i8_offset: torch.Tensor | None,
        experts_w13_mxfp4_nz: torch.Tensor | None,
        experts_w13_mxfp4_sf: torch.Tensor | None,
        experts_w2_mxfp4_nz: torch.Tensor | None,
        experts_w2_mxfp4_sf: torch.Tensor | None,
        top_k: int,
        expert_start_id: int,
        expert_end_id: int,
        sh_buf: torch.Tensor,
        is_image_mask: torch.Tensor | None = None,
        aux_ffn_sinkhorn: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
        ]
        | None = None,
    ) -> torch.Tensor:
        """Canonical DP x TP + EP MoE execution for 40L backbone & 3L DSpark.

        For `rows >= 64` on `DP=2 x TP=4 + EP=8`:
        - Overlaps `shared_experts` on `_aux_stream` across `DP2_AG + MoE + DP2_RS`.
        - Packs/unpacks `(x_fp8, x_sf, topk_ids, topk_w)` via 1-pass 32B-aligned Triton
          for any `0 < top_k <= num_experts_per_tok` (including DSpark `top_k=3`).
        - Executes minimal-collective `DP2_AG -> MoE -> DP2_RS -> +sh_out -> TP4_AR`.
        """
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_unpack_mxfp8_router,
        )

        self._ensure_dp_moe_fallback_buffers()
        assert (
            self.moe_x_all_buf is not None
            and self.moe_local_all_buf is not None
            and self.moe_red_all_buf is not None
        )
        tot_moe_rows = rows * self.dp_size
        x_all = self.moe_x_all_buf[:tot_moe_rows]
        moe_local_all = self.moe_local_all_buf[:tot_moe_rows]

        sh_out = sh_buf[:rows]
        if (
            self._aux_stream is not None
            and self._aux_ev_start is not None
            and self._aux_ev_done is not None
        ):
            cur_s = torch.npu.current_stream(self.device)
            self._aux_ev_start.record(cur_s)
            with torch.npu.stream(self._aux_stream):
                self._aux_stream.wait_event(self._aux_ev_start)
                sh_gu = (
                    torch.mm(x_norm, shared_w13_bf16)
                    if shared_w13_bf16.shape[0] == self.hidden_size
                    else torch.matmul(x_norm, shared_w13_bf16.t())
                )
                sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                if shared_w2_bf16.shape[1] == self.hidden_size:
                    torch.mm(sh_act, shared_w2_bf16, out=sh_out)
                else:
                    torch.matmul(sh_act, shared_w2_bf16.t(), out=sh_out)
                if aux_ffn_sinkhorn is not None:
                    (
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        s_pre,
                        s_post,
                        s_comb,
                        s_rstd,
                        s_proj,
                        s_fn_kn,
                    ) = aux_ffn_sinkhorn
                    ascend_ops.mhc_mixes_sinkhorn(
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        pre_out=s_pre,
                        post_out=s_post,
                        comb_out=s_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=s_rstd,
                        proj_out=s_proj,
                        hc_fn_kn_nd=s_fn_kn,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                self._aux_ev_done.record(self._aux_stream)
        else:
            if aux_ffn_sinkhorn is not None:
                (
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    s_pre,
                    s_post,
                    s_comb,
                    s_rstd,
                    s_proj,
                    s_fn_kn,
                ) = aux_ffn_sinkhorn
                ascend_ops.mhc_mixes_sinkhorn(
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    pre_out=s_pre,
                    post_out=s_post,
                    comb_out=s_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=s_rstd,
                    proj_out=s_proj,
                    hc_fn_kn_nd=s_fn_kn,
                )
            sh_gu = (
                torch.mm(x_norm, shared_w13_bf16)
                if shared_w13_bf16.shape[0] == self.hidden_size
                else torch.matmul(x_norm, shared_w13_bf16.t())
            )
            sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
            if shared_w2_bf16.shape[1] == self.hidden_size:
                torch.mm(sh_act, shared_w2_bf16, out=sh_out)
            else:
                torch.matmul(sh_act, shared_w2_bf16.t(), out=sh_out)

        use_fp8_dp_ag = (
            self._gmm_mxfp4_enabled
            and self._moe_dp_packed_loc_buf is not None
            and self._moe_dp_packed_all_buf is not None
            and rows >= 16
            and 0 < top_k <= self.num_experts_per_tok
            and (self.hidden_size % 64) == 0
        )
        pre_x_fp8_fb: torch.Tensor | None = None
        pre_x_sf_fb: torch.Tensor | None = None
        pre_topk_ids_fb: torch.Tensor | None = None
        pre_topk_w_fb: torch.Tensor | None = None
        use_hier_sys = False
        if use_fp8_dp_ag:
            assert (
                self._moe_dp_packed_loc_buf is not None and self._moe_dp_packed_all_buf is not None
            )
            use_triton_pack = (
                is_triton_mhc_available()
                and is_mxfp8_triton_aligned(self.hidden_size)
                and self._moe_pre_x_fp8_buf is not None
                and self._moe_pre_x_sf_buf is not None
                and self._moe_pre_topk_ids_buf is not None
                and self._moe_pre_topk_w_buf is not None
                and tot_moe_rows * top_k <= int(self._moe_pre_topk_ids_buf.numel())
                and (
                    tot_moe_rows * mxfp8_router_packed_bytes(self.hidden_size, top_k)
                    <= int(self._moe_dp_packed_all_buf.numel())
                )
            )
            if use_triton_pack:
                assert (
                    self._moe_pre_x_fp8_buf is not None
                    and self._moe_pre_x_sf_buf is not None
                    and self._moe_pre_topk_ids_buf is not None
                    and self._moe_pre_topk_w_buf is not None
                )
                packed_bytes = mxfp8_router_packed_bytes(self.hidden_size, top_k)
                n_loc_bytes = rows * packed_bytes
                packed_loc = self._moe_dp_packed_loc_buf.view(-1)[:n_loc_bytes].view(
                    rows, packed_bytes
                )
                ascend_ops.dsv41_router_topk_pack_mxfp8(
                    x_norm,
                    gate_weight_f32,
                    gate_bias_f32,
                    packed_loc,
                    top_k=top_k,
                    route_scale=self.routed_scaling_factor,
                    gate_bias_vl=(gate_bias_vl_f32 if is_image_mask is not None else None),
                    is_image_mask=is_image_mask,
                )
                use_hier_sys = (
                    rows >= 512
                    and (rows % 16) == 0
                    and not torch.npu.is_current_stream_capturing()
                    and self.dp_size == 2
                    and self.tp_size == 4
                    and expert_end_id > expert_start_id
                    and ((rows * self.hidden_size) % 4096) == 0
                    and ((n_loc_bytes // 4) % 32) == 0
                    and self._moe_hier_dp_send_buf is not None
                    and self._moe_hier_dp_recv_buf is not None
                    and self._moe_hier_tp_send_buf is not None
                    and self._moe_hier_rs_tp_buf is not None
                    and self._moe_hier_rs_dp_buf is not None
                )
                fp8_i8 = self._moe_pre_x_fp8_buf[:tot_moe_rows]
                sf_i8 = self._moe_pre_x_sf_buf[:tot_moe_rows]
                pre_topk_ids_fb = self._moe_pre_topk_ids_buf.view(-1)[: tot_moe_rows * top_k].view(
                    tot_moe_rows, top_k
                )
                pre_topk_w_fb = self._moe_pre_topk_w_buf.view(-1)[: tot_moe_rows * top_k].view(
                    tot_moe_rows, top_k
                )
                if use_hier_sys:
                    assert (
                        self._moe_hier_dp_send_buf is not None
                        and self._moe_hier_dp_recv_buf is not None
                        and self._moe_hier_tp_send_buf is not None
                    )
                    q_bytes = n_loc_bytes // 4
                    t_idx = self.tp_rank
                    dp_q_send = self._moe_hier_dp_send_buf[:q_bytes]
                    dp_q_send.copy_(packed_loc.view(-1)[t_idx * q_bytes : (t_idx + 1) * q_bytes])
                    dp_q_recv = self._moe_hier_dp_recv_buf[: 2 * q_bytes]
                    self.dp_comm.all_gather_bytes(dp_q_send, output=dp_q_recv)
                    if self.dp_rank == 1:
                        tp_q_src = dp_q_recv[:q_bytes]
                    else:
                        tp_q_src = self._moe_hier_tp_send_buf[:q_bytes]
                        tp_q_src.copy_(dp_q_recv[q_bytes : 2 * q_bytes])
                    peer_packed = self._moe_dp_packed_all_buf.view(-1)[:n_loc_bytes].view(
                        rows, packed_bytes
                    )
                    self.tp_comm.all_gather_bytes(tp_q_src, output=peer_packed.view(-1))
                    p0 = packed_loc if self.dp_rank == 0 else peer_packed
                    p1 = peer_packed if self.dp_rank == 0 else packed_loc
                    triton_unpack_mxfp8_router(
                        p0,
                        fp8_i8,
                        pre_topk_ids_fb,
                        pre_topk_w_fb,
                        hidden=self.hidden_size,
                        x_sf_out=sf_i8,
                        packed_peer=p1,
                    )
                else:
                    packed_all = self._moe_dp_packed_all_buf.view(-1)[
                        : tot_moe_rows * packed_bytes
                    ].view(tot_moe_rows, packed_bytes)
                    self.dp_comm.all_gather_bytes(packed_loc, output=packed_all)
                    triton_unpack_mxfp8_router(
                        packed_all,
                        fp8_i8,
                        pre_topk_ids_fb,
                        pre_topk_w_fb,
                        hidden=self.hidden_size,
                        x_sf_out=sf_i8,
                    )
                pre_x_fp8_fb = fp8_i8.view(torch.float8_e4m3fn)
                pre_x_sf_fb = sf_i8.view(tot_moe_rows, self.hidden_size // 64, 2).view(
                    torch.float8_e8m0fnu
                )
            else:
                import torch_npu

                loc_topk_w, loc_topk_ids = ascend_ops.dsv41_router_topk(
                    x_norm,
                    gate_weight_f32,
                    gate_bias_f32,
                    top_k=top_k,
                    route_scale=self.routed_scaling_factor,
                    gate_bias_vl=(gate_bias_vl_f32 if is_image_mask is not None else None),
                    is_image_mask=is_image_mask,
                )
                loc_x_fp8, loc_x_sf = torch_npu.npu_dynamic_mx_quant(
                    x_norm, dst_type=torch.float8_e4m3fn
                )
                h_dim = self.hidden_size
                sf_end = h_dim + h_dim // 32
                ids_end = sf_end + top_k * 4
                w_end = ids_end + top_k * 4
                packed_loc = self._moe_dp_packed_loc_buf.view(-1)[: rows * w_end].view(rows, w_end)
                packed_loc[:, :h_dim].copy_(loc_x_fp8.view(torch.int8))
                packed_loc[:, h_dim:sf_end].copy_(
                    loc_x_sf.view(torch.int8).reshape(rows, h_dim // 32)
                )
                packed_loc[:, sf_end:ids_end].copy_(
                    loc_topk_ids.contiguous().view(torch.int8).reshape(rows, top_k * 4)
                )
                packed_loc[:, ids_end:w_end].copy_(
                    loc_topk_w.contiguous().view(torch.int8).reshape(rows, top_k * 4)
                )
                packed_all = self._moe_dp_packed_all_buf.view(-1)[: tot_moe_rows * w_end].view(
                    tot_moe_rows, w_end
                )
                self.dp_comm.all_gather_bytes(packed_loc, output=packed_all)
                pre_x_fp8_fb = packed_all[:, :h_dim].contiguous().view(torch.float8_e4m3fn)
                pre_x_sf_fb = (
                    packed_all[:, h_dim:sf_end]
                    .contiguous()
                    .view(tot_moe_rows, h_dim // 64, 2)
                    .view(torch.float8_e8m0fnu)
                )
                pre_topk_ids_fb = (
                    packed_all[:, sf_end:ids_end]
                    .contiguous()
                    .view(torch.int32)
                    .view(tot_moe_rows, top_k)
                )
                pre_topk_w_fb = (
                    packed_all[:, ids_end:w_end]
                    .contiguous()
                    .view(torch.float32)
                    .view(tot_moe_rows, top_k)
                )
        else:
            self.dp_comm.all_gather_bf16(x_norm, output=x_all)
        ascend_ops.dsv41_moe_forward(
            x_all,
            gate_weight_f32=gate_weight_f32,
            gate_bias_f32=gate_bias_f32,
            shared_w13_bf16=shared_w13_bf16,
            shared_w2_bf16=shared_w2_bf16,
            experts_w13_bf16=experts_w13_bf16,
            experts_w2_bf16=experts_w2_bf16,
            experts_w13_packed=experts_w13_packed,
            experts_w13_scale=experts_w13_scale,
            experts_w2_packed=experts_w2_packed,
            experts_w2_scale=experts_w2_scale,
            experts_w13_i8=experts_w13_i8,
            experts_w13_i8_scale=experts_w13_i8_scale,
            experts_w13_i8_scale_f32=experts_w13_i8_scale_f32,
            experts_w13_i8_offset=experts_w13_i8_offset,
            experts_w2_i8=experts_w2_i8,
            experts_w2_i8_scale=experts_w2_i8_scale,
            experts_w2_i8_offset=experts_w2_i8_offset,
            experts_w13_mxfp4_nz=experts_w13_mxfp4_nz,
            experts_w13_mxfp4_sf=experts_w13_mxfp4_sf,
            experts_w2_mxfp4_nz=experts_w2_mxfp4_nz,
            experts_w2_mxfp4_sf=experts_w2_mxfp4_sf,
            top_k=top_k,
            route_scale=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            out=moe_local_all,
            moe_backend=moe_backend,
            expert_start_id=expert_start_id,
            expert_end_id=expert_end_id,
            run_shared=False,
            y_pad_buf=self._moe_y_pad_buf,
            gate_bias_vl=gate_bias_vl_f32 if is_image_mask is not None else None,
            is_image_mask=None,
            pre_x_fp8=pre_x_fp8_fb,
            pre_x_sf=pre_x_sf_fb,
            pre_topk_ids=pre_topk_ids_fb,
            pre_topk_w=pre_topk_w_fb,
            hier_tp4_dp2=use_hier_sys,
        )
        if use_hier_sys:
            assert self._moe_hier_rs_tp_buf is not None and self._moe_hier_rs_dp_buf is not None
            e_q = (rows * self.hidden_size) // 4
            rs_tp_out = self._moe_hier_rs_tp_buf[: 2 * e_q]
            self.tp_comm.reduce_scatter_bf16(moe_local_all.view(-1), output=rs_tp_out)
            rs_dp_out = self._moe_hier_rs_dp_buf[:e_q]
            self.dp_comm.reduce_scatter_bf16(rs_tp_out, output=rs_dp_out)
            if self._aux_stream is not None and self._aux_ev_done is not None:
                torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
            sh_rs_tp = self._moe_hier_rs_tp_buf[:e_q]
            self.tp_comm.reduce_scatter_bf16(sh_out.view(-1), output=sh_rs_tp)
            rs_dp_out.add_(sh_rs_tp)
            moe_red = self.sub_red_buf[:rows]
            self.tp_comm.all_gather_bf16(rs_dp_out, output=moe_red.view(-1))
            return moe_red
        if self._gmm_mxfp4_enabled and self.dp_size == 2 and self.dp_comm is not None and rows >= 1:
            moe_red = self.sub_red_buf[:rows]
            self.dp_comm.reduce_scatter_bf16(moe_local_all, output=moe_red)
            if self._aux_stream is not None and self._aux_ev_done is not None:
                torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
            moe_red.add_(sh_out)
            self.tp_comm.all_reduce_bf16(moe_red, output=moe_red)
            return moe_red
        if self._aux_stream is not None and self._aux_ev_done is not None:
            torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
        dp_lo = self.dp_rank * rows
        moe_local_all[dp_lo : dp_lo + rows].add_(sh_out)
        moe_red_all = self.moe_red_all_buf[:tot_moe_rows]
        self.comm.all_reduce_bf16(moe_local_all, output=moe_red_all)
        return moe_red_all[dp_lo : dp_lo + rows]

    def _run_sp8_ep8_moe_block(
        self,
        x_slice: torch.Tensor,
        *,
        m_chunk: int,
        moe_backend: str,
        gate_weight_f32: torch.Tensor,
        gate_bias_f32: torch.Tensor,
        gate_bias_vl_f32: torch.Tensor | None,
        shared_w13_sp_bf16: torch.Tensor,
        shared_w2_sp_bf16: torch.Tensor,
        experts_w13_mxfp4_nz: torch.Tensor | None,
        experts_w13_mxfp4_sf: torch.Tensor | None,
        experts_w2_mxfp4_nz: torch.Tensor | None,
        experts_w2_mxfp4_sf: torch.Tensor | None,
        top_k: int,
        expert_start_id: int,
        expert_end_id: int,
        sh_buf: torch.Tensor,
        sp_image_mask: torch.Tensor | None = None,
        aux_ffn_sinkhorn: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
        ]
        | None = None,
        valid_sp_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence-Parallel EP8 MoE (`EP8_AG -> MXFP4 GMM -> EP8_RS`, `Shared_SP` on `_aux_stream`).

        Eliminates redundant 4-lane cross-`SYS` `DP2_AG + DP2_RS + TP4_AR` traffic on
        `2x4 UB + SYS` topologies while running router, MXFP8 activation quantization,
        and `mHC` norms/mixes on `1/4` sequence-parallel shards (`m_chunk = rows // 4`).
        """
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_unpack_mxfp8_router,
        )

        self._ensure_dp_moe_fallback_buffers()
        assert (
            self.moe_x_all_buf is not None
            and self.moe_local_all_buf is not None
            and self._moe_dp_packed_loc_buf is not None
            and self._moe_dp_packed_all_buf is not None
            and self._ep8_sp_packed_dp2_buf is not None
            and self._ep8_sp_rs_tp_buf is not None
            and self._moe_pre_x_fp8_buf is not None
            and self._moe_pre_x_sf_buf is not None
            and self._moe_pre_topk_ids_buf is not None
            and self._moe_pre_topk_w_buf is not None
        )
        dp2_moe_rows = m_chunk * self.dp_size
        tot_moe_rows = m_chunk * self.world_size
        x_all_dummy = self.moe_x_all_buf[:tot_moe_rows]
        moe_local_all = self.moe_local_all_buf[:tot_moe_rows]
        sh_sp = sh_buf[:m_chunk]

        if (
            self._aux_stream is not None
            and self._aux_ev_start is not None
            and self._aux_ev_done is not None
        ):
            cur_s = torch.npu.current_stream(self.device)
            self._aux_ev_start.record(cur_s)
            with torch.npu.stream(self._aux_stream):
                self._aux_stream.wait_event(self._aux_ev_start)
                sh_gu = (
                    torch.mm(x_slice, shared_w13_sp_bf16)
                    if shared_w13_sp_bf16.shape[0] == self.hidden_size
                    else torch.matmul(x_slice, shared_w13_sp_bf16.t())
                )
                sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                if shared_w2_sp_bf16.shape[1] == self.hidden_size:
                    torch.mm(sh_act, shared_w2_sp_bf16, out=sh_sp)
                else:
                    torch.matmul(sh_act, shared_w2_sp_bf16.t(), out=sh_sp)
                if aux_ffn_sinkhorn is not None:
                    (
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        s_pre,
                        s_post,
                        s_comb,
                        s_rstd,
                        s_proj,
                        s_fn_kn,
                    ) = aux_ffn_sinkhorn
                    ascend_ops.mhc_mixes_sinkhorn(
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        pre_out=s_pre,
                        post_out=s_post,
                        comb_out=s_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=s_rstd,
                        proj_out=s_proj,
                        hc_fn_kn_nd=s_fn_kn,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                self._aux_ev_done.record(self._aux_stream)
        else:
            if aux_ffn_sinkhorn is not None:
                (
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    s_pre,
                    s_post,
                    s_comb,
                    s_rstd,
                    s_proj,
                    s_fn_kn,
                ) = aux_ffn_sinkhorn
                ascend_ops.mhc_mixes_sinkhorn(
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    pre_out=s_pre,
                    post_out=s_post,
                    comb_out=s_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=s_rstd,
                    proj_out=s_proj,
                    hc_fn_kn_nd=s_fn_kn,
                )
            sh_gu = (
                torch.mm(x_slice, shared_w13_sp_bf16)
                if shared_w13_sp_bf16.shape[0] == self.hidden_size
                else torch.matmul(x_slice, shared_w13_sp_bf16.t())
            )
            sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
            if shared_w2_sp_bf16.shape[1] == self.hidden_size:
                torch.mm(sh_act, shared_w2_sp_bf16, out=sh_sp)
            else:
                torch.matmul(sh_act, shared_w2_sp_bf16.t(), out=sh_sp)

        assert is_triton_mhc_available()
        packed_bytes = mxfp8_router_packed_bytes(self.hidden_size, top_k)
        packed_loc = self._moe_dp_packed_loc_buf.view(-1)[: m_chunk * packed_bytes].view(
            m_chunk, packed_bytes
        )
        ascend_ops.dsv41_router_topk_pack_mxfp8(
            x_slice,
            gate_weight_f32,
            gate_bias_f32,
            packed_loc,
            top_k=top_k,
            route_scale=self.routed_scaling_factor,
            valid_rows=valid_sp_rows,
            gate_bias_vl=(gate_bias_vl_f32 if sp_image_mask is not None else None),
            is_image_mask=sp_image_mask,
        )
        packed_dp2 = self._ep8_sp_packed_dp2_buf.view(-1)[: dp2_moe_rows * packed_bytes].view(
            dp2_moe_rows, packed_bytes
        )
        self.dp_comm.all_gather_bytes(packed_loc, output=packed_dp2)
        packed_all = self._moe_dp_packed_all_buf.view(-1)[: tot_moe_rows * packed_bytes].view(
            tot_moe_rows, packed_bytes
        )
        self.tp_comm.all_gather_bytes(packed_dp2, output=packed_all)
        fp8_i8 = self._moe_pre_x_fp8_buf[:tot_moe_rows]
        sf_i8 = self._moe_pre_x_sf_buf[:tot_moe_rows]
        all_topk_ids = self._moe_pre_topk_ids_buf.view(-1)[: tot_moe_rows * top_k].view(
            tot_moe_rows, top_k
        )
        all_topk_w = self._moe_pre_topk_w_buf.view(-1)[: tot_moe_rows * top_k].view(
            tot_moe_rows, top_k
        )
        triton_unpack_mxfp8_router(
            packed_all,
            fp8_i8,
            all_topk_ids,
            all_topk_w,
            hidden=self.hidden_size,
            x_sf_out=sf_i8,
        )
        ascend_ops.dsv41_moe_forward(
            x_all_dummy,
            gate_weight_f32=gate_weight_f32,
            gate_bias_f32=gate_bias_f32,
            shared_w13_bf16=shared_w13_sp_bf16,
            shared_w2_bf16=shared_w2_sp_bf16,
            experts_w13_bf16=None,
            experts_w2_bf16=None,
            experts_w13_packed=None,
            experts_w13_scale=None,
            experts_w2_packed=None,
            experts_w2_scale=None,
            experts_w13_i8=None,
            experts_w13_i8_scale=None,
            experts_w13_i8_scale_f32=None,
            experts_w13_i8_offset=None,
            experts_w2_i8=None,
            experts_w2_i8_scale=None,
            experts_w2_i8_offset=None,
            experts_w13_mxfp4_nz=experts_w13_mxfp4_nz,
            experts_w13_mxfp4_sf=experts_w13_mxfp4_sf,
            experts_w2_mxfp4_nz=experts_w2_mxfp4_nz,
            experts_w2_mxfp4_sf=experts_w2_mxfp4_sf,
            top_k=top_k,
            route_scale=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            out=moe_local_all,
            moe_backend=moe_backend,
            expert_start_id=expert_start_id,
            expert_end_id=expert_end_id,
            run_shared=False,
            y_pad_buf=self._moe_y_pad_buf,
            pre_x_fp8=fp8_i8.view(torch.float8_e4m3fn),
            pre_x_sf=sf_i8.view(tot_moe_rows, self.hidden_size // 64, 2).view(torch.float8_e8m0fnu),
            pre_topk_ids=all_topk_ids,
            pre_topk_w=all_topk_w,
        )
        moe_tp_rs = self._ep8_sp_rs_tp_buf[:dp2_moe_rows]
        self.tp_comm.reduce_scatter_bf16(moe_local_all, output=moe_tp_rs)
        moe_slice = self.sub_red_buf[:m_chunk]
        self.dp_comm.reduce_scatter_bf16(moe_tp_rs, output=moe_slice)
        if self._aux_stream is not None and self._aux_ev_done is not None:
            torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
        return moe_slice, sh_sp

    def _stage_mega_active_mask(
        self,
        *,
        pad_rows: int,
        parity: int,
        active_rows: int | None = None,
        active_indices: np.ndarray | None = None,
    ) -> None:
        """Async H2D stage `[m_chunk]` `DT_INT8` active mask (`1..512 B`) for `aclnnMegaMoe`.

        Caches `(pad_rows, active_rows)` across contiguous steps so steady-state `verify`
        and `decode` loops incur zero CPU/H2D overhead when the mask is unchanged.
        """
        if self._mega_active_mask_npu is None or self._h2d_mega_active_mask_cpu is None:
            return
        m_chunk = (pad_rows + self.tp_size - 1) // self.tp_size
        if m_chunk <= 0 or m_chunk > self._mega_moe_max_tok_per_die:
            return
        if active_indices is None:
            key = (pad_rows, active_rows)
            if self._last_mega_mask_key == key:
                return
            self._last_mega_mask_key = key
        else:
            self._last_mega_mask_key = None
        mask_np = build_mega_moe_active_mask_slice(
            pad_rows,
            self.tp_size,
            self.tp_rank,
            active_rows=active_rows,
            active_indices=active_indices,
        )
        h2d = self._h2d_mega_active_mask_cpu[parity][:m_chunk]
        h2d.copy_(torch.from_numpy(mask_np))
        self._mega_active_mask_npu[:m_chunk].copy_(h2d, non_blocking=True)

    def _drain_in_flight_npugraph(self) -> None:
        """Drain any in-flight NPUGraph replay before launching uncaptured HCCL/CCU collectives.

        On CANN 9.2.1 (`CCU_SCHED`), enqueuing uncaptured HCCL/P2P collectives (`eager:prefill`,
        `eager:mixed`, `_sync_kv_pages_across_dp`, or stochastic post-logits all-gather) onto a
        stream while a captured `NPUGraph.replay()` (main graph or async `dspark_drafter`
        `draft_graph`) is still executing deadlocks the hardware TaskScheduler across ranks.
        """
        if self._npugraph_in_flight:
            torch.npu.current_stream(self.device).synchronize()
            self._npugraph_in_flight = False
            if (
                self.dspark_drafter is not None
                and self.dspark_drafter._draft_d2h_pending is not None
            ):
                self.dspark_drafter.materialize_pending_d2h()

    def _warmup_fp8_sfa_kernels(self) -> None:
        """Pre-warm CANN 9.2+ `npu_sparse_flash_attention` bucketed shapes for FP8 KV prefill."""
        if (
            not self._kv_fp8_enabled
            or self.device.type != "npu"
            or self.head_dim != 512
            or not ascend_ops._detect_soc_version().startswith("Ascend950")
        ):
            return
        import torch_npu

        if not hasattr(torch_npu, "npu_sparse_flash_attention"):
            return
        max_topk = 128 + self.index_topk
        q_max = min(self._local_max_r, 4096)
        row_shapes = tuple(r for r in (2048, 4096) if r <= q_max)
        if not row_shapes:
            return
        max_b_w = min(1280, int(self._mla_gather_kv_buf.shape[0]) // 64)
        if max_b_w < 64:
            return
        q_dummy = torch.zeros(
            (max(row_shapes), self.local_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        kv_dummy = self._mla_gather_kv_buf[: max_b_w * 64].view(max_b_w * 64, 1, self.head_dim)
        idx_dummy = torch.zeros(
            (max(row_shapes), 1, max_topk), dtype=torch.int32, device=self.device
        )
        for r_w in row_shapes:
            act_q = torch.tensor([r_w], dtype=torch.int32, device=self.device)
            buckets_w = (64, 256, 384, 768, 1280)
            for b_w in buckets_w:
                if b_w > max_b_w:
                    continue
                kv_rows = b_w * 64
                act_kv = torch.tensor([kv_rows], dtype=torch.int32, device=self.device)
                _ = torch_npu.npu_sparse_flash_attention(
                    query=q_dummy[:r_w],
                    key=kv_dummy[:kv_rows],
                    value=kv_dummy[:kv_rows],
                    sparse_indices=idx_dummy[:r_w],
                    scale_value=self.sm_scale,
                    sparse_block_size=1,
                    actual_seq_lengths_query=act_q,
                    actual_seq_lengths_kv=act_kv,
                    layout_query="TND",
                    layout_kv="TND",
                    sparse_mode=0,
                    attention_mode=2,
                    return_softmax_lse=True,
                )
        del q_dummy, idx_dummy
        torch.npu.synchronize(self.device)
        torch.npu.empty_cache()

    def _warmup_per_row_kv_gather_kernels(self) -> None:
        """Pre-warm all `(eff_copy, eff_write_valid, rpp)` specializations of `triton_per_row_swa_mla_kv_gather`.

        NPUGraph startup capture only exercises `uniform_width` sequence-shared steps, so without
        explicit startup warmup, the first ragged `1 <= rows <= 128` `eager:prefill` remainder chunk
        in each `rpp in (1, 4, 16, 32)` bucket would incur a ~100-130 ms Triton JIT compile on live TTFT.
        """
        if (
            self.device.type != "npu"
            or self.head_dim != 512
            or self._mla_gather_kv_buf is None
            or self.kv_arena.storage_offset() != 0
            or self._mla_gather_kv_buf.storage_offset() != 0
            or not ascend_ops._detect_soc_version().startswith("Ascend950")
        ):
            return
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_per_row_swa_mla_kv_gather,
        )

        if not is_triton_mhc_available():
            return
        max_r = min(
            96,
            int(self._mla_gather_kv_buf.shape[0]) // 256,
            int(self._mla_per_row_valid_i8.numel()) // 256,
        )
        if max_r < 1:
            return
        swa_dummy = torch.zeros((max_r, 128), dtype=torch.int32, device=self.device)
        mla_dummy = torch.zeros((max_r, 256), dtype=torch.int32, device=self.device)
        # Cover all 4 rpp buckets (1: n<=224, 4: n<=1024, 16: n<=8192, 32: n>8192) across reachable flags.
        for r_w in (1, 4, 32, 96):
            if r_w > max_r:
                continue
            for copy_mla, write_valid in ((0, 0), (0, 1), (1, 1)):
                triton_per_row_swa_mla_kv_gather(
                    self.kv_arena,
                    swa_dummy[:r_w],
                    mla_dummy[:r_w],
                    self._mla_gather_kv_buf,
                    self._mla_per_row_valid_i8,
                    rows=r_w,
                    k_tot=256,
                    layer_swa_base=0,
                    mla_col_off=128,
                    copy_mla=copy_mla,
                    write_valid=write_valid,
                    kv_arena_scale=self.kv_arena_scale,
                )
        del swa_dummy, mla_dummy
        torch.npu.synchronize(self.device)
        torch.npu.empty_cache()

    def _capture_decode_graphs(self) -> None:
        """Capture full-40-layer `torch.npu.NPUGraph` across decode batch/context buckets."""
        capture_stream = torch.npu.Stream(device=self.device)
        graph_pool = torch.npu.graph_pool_handle()
        if self.has_mla_compressor:
            # Tiered NPUGraph capture for real weights (shared pool across all tiers/buckets!)
            tiers = [t for t in self.ascend_cfg.graph_tiers if t <= self.max_model_len]
            if not tiers:
                tiers = [self.max_model_len]
            self.decode_graph_tiers = tuple(tiers)
            max_b = (
                min(
                    max(1, (self.max_seqs + self.dp_size - 1) // self.dp_size),
                    int(self.bridge.superblock.max_decode_graph_seqs),
                )
                if self.use_dp_attn
                else self.max_graph_bucket
            )
            buckets = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 192, 256) if b <= max_b]
            if not buckets:
                buckets = [1]
            self._captured_buckets = tuple(buckets)
            # Use valid dummy indices for warmup/capture so Indexer/SWA stay in-bounds
            self.row_seq_ids_npu[: max(buckets)].copy_(
                torch.arange(max(buckets), dtype=torch.int64, device=self.device)
            )
            self.row_rel_pos_npu[: max(buckets)].zero_()
            self.positions_npu[: max(buckets)].fill_(1)
            for tier in self.decode_graph_tiers:
                for bucket in buckets:
                    with torch.npu.stream(capture_stream):
                        self._stage_mega_active_mask(pad_rows=bucket, parity=0)
                        self._run_decode_bucket_forward(bucket, 0, max_seq_len_bound=tier)
                    torch.npu.synchronize(self.device)
                    torch.npu.empty_cache()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, pool=graph_pool, stream=capture_stream):
                        self._run_decode_bucket_forward(bucket, 0, max_seq_len_bound=tier)
                    self.decode_graphs_by_tier[(tier, bucket)] = graph

            if self.dspark_drafter is not None:
                width = self.num_spec_tokens + 1
                v_buckets = [
                    b
                    for b in (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)
                    if b <= max_b and b * width <= self._local_max_r
                ]
                self._captured_verify_buckets = tuple(v_buckets)
                for tier in self.decode_graph_tiers:
                    for vb in v_buckets:
                        v_rows = vb * width
                        self.row_seq_ids_npu[:v_rows].copy_(
                            torch.arange(vb, dtype=torch.int64, device=self.device)
                            .unsqueeze(1)
                            .expand(vb, width)
                            .reshape(-1)
                        )
                        self.row_rel_pos_npu[:v_rows].copy_(
                            torch.arange(width, dtype=torch.int64, device=self.device)
                            .unsqueeze(0)
                            .expand(vb, width)
                            .reshape(-1)
                        )
                        self.positions_npu[:v_rows].copy_(
                            (torch.arange(width, dtype=torch.int32, device=self.device) + 1)
                            .unsqueeze(0)
                            .expand(vb, width)
                            .reshape(-1)
                        )
                        with torch.npu.stream(capture_stream):
                            self._stage_mega_active_mask(pad_rows=v_rows, parity=0)
                            self._run_verify_bucket_forward(vb, width, 0, max_seq_len_bound=tier)
                        torch.npu.synchronize(self.device)
                        torch.npu.empty_cache()
                        vg = torch.npu.NPUGraph()
                        with torch.npu.graph(vg, pool=graph_pool, stream=capture_stream):
                            self._run_verify_bucket_forward(vb, width, 0, max_seq_len_bound=tier)
                        self.verify_graphs_by_tier[(tier, vb)] = vg

                if self._high_batch_verify_width > 0:
                    w_hi = self._high_batch_verify_width
                    dp_min_vb = max(
                        1, (self.spec_high_batch_threshold + self.dp_size - 1) // self.dp_size
                    )
                    hi_buckets = [
                        b
                        for b in v_buckets
                        if b >= min(8, dp_min_vb) and b * w_hi <= self._local_max_r
                    ]
                    hi_tiers = tuple(t for t in self.decode_graph_tiers if t <= 8192)
                    for tier in hi_tiers:
                        for vb in hi_buckets:
                            v_rows = vb * w_hi
                            self.row_seq_ids_npu[:v_rows].copy_(
                                torch.arange(vb, dtype=torch.int64, device=self.device)
                                .unsqueeze(1)
                                .expand(vb, w_hi)
                                .reshape(-1)
                            )
                            self.row_rel_pos_npu[:v_rows].copy_(
                                torch.arange(w_hi, dtype=torch.int64, device=self.device)
                                .unsqueeze(0)
                                .expand(vb, w_hi)
                                .reshape(-1)
                            )
                            self.positions_npu[:v_rows].copy_(
                                (torch.arange(w_hi, dtype=torch.int32, device=self.device) + 1)
                                .unsqueeze(0)
                                .expand(vb, w_hi)
                                .reshape(-1)
                            )
                            with torch.npu.stream(capture_stream):
                                self._stage_mega_active_mask(pad_rows=v_rows, parity=0)
                                self._run_verify_bucket_forward(vb, w_hi, 0, max_seq_len_bound=tier)
                            torch.npu.synchronize(self.device)
                            torch.npu.empty_cache()
                            vg_hi = torch.npu.NPUGraph()
                            with torch.npu.graph(vg_hi, pool=graph_pool, stream=capture_stream):
                                self._run_verify_bucket_forward(vb, w_hi, 0, max_seq_len_bound=tier)
                            self.verify_graphs_high_batch[(tier, vb)] = vg_hi

            # Capture short/medium prefill NPUGraph buckets (`tier=512`, w=128/256) sharing
            # the same graph_pool to eliminate ~240ms eager Python dispatch overhead on
            # prefill steps interleaved with decode.
            short_tiers = tuple(t for t in self.decode_graph_tiers if t in (256, 512))
            if short_tiers:
                max_m_chunk_graph = 512
                prefill_specs: list[tuple[int, int, int]] = []
                for ptier in short_tiers:
                    p_candidates = (
                        (
                            (1, 128),
                            (1, 168),
                            (1, 192),
                            (2, 128),
                            (1, 256),
                            (3, 128),
                            (4, 128),
                            (2, 256),
                            (5, 128),
                            (6, 128),
                            (6, 168),
                            (8, 128),
                            (4, 256),
                            (6, 192),
                            (8, 168),
                            (8, 192),
                            (6, 256),
                            (8, 256),
                        )
                        if ptier == 256
                        else (
                            (1, 128),
                            (2, 128),
                            (1, 256),
                            (3, 128),
                            (4, 128),
                            (2, 256),
                            (5, 128),
                            (6, 128),
                            (8, 128),
                            (4, 256),
                            (6, 256),
                            (8, 256),
                        )
                    )
                    for pb, pw in p_candidates:
                        p_rows_cand = pb * pw
                        m_chunk_cand = (p_rows_cand + self.tp_size - 1) // self.tp_size
                        # Cap captured prefill NPUGraph m_chunk <= 512 (avoiding t384/1024 workspace bloat and CANN 9.3 507015).
                        if (
                            pb <= max_b
                            and p_rows_cand <= self._local_max_r
                            and m_chunk_cand <= max_m_chunk_graph
                        ):
                            prefill_specs.append((ptier, pb, pw))
                self._captured_prefill_specs = tuple(
                    sorted(prefill_specs, key=lambda s: (s[0], s[1] * s[2], s[1]))
                )
                for ptier, pb, pw in self._captured_prefill_specs:
                    p_rows = pb * pw
                    self.row_seq_ids_npu[:p_rows].copy_(
                        torch.arange(pb, dtype=torch.int64, device=self.device)
                        .unsqueeze(1)
                        .expand(pb, pw)
                        .reshape(-1)
                    )
                    self.row_rel_pos_npu[:p_rows].copy_(
                        torch.arange(pw, dtype=torch.int64, device=self.device)
                        .unsqueeze(0)
                        .expand(pb, pw)
                        .reshape(-1)
                    )
                    self.positions_npu[:p_rows].copy_(
                        torch.arange(pw, dtype=torch.int32, device=self.device)
                        .unsqueeze(0)
                        .expand(pb, pw)
                        .reshape(-1)
                    )
                    self._mixed_p_sample_npu[:pb].copy_(
                        torch.arange(pb, dtype=torch.int64, device=self.device) * pw + (pw - 1)
                    )
                    with torch.npu.stream(capture_stream):
                        self._stage_mega_active_mask(pad_rows=p_rows, parity=0)
                        self._run_prefill_bucket_forward(pb, pw, 0, max_seq_len_bound=ptier)
                    torch.npu.synchronize(self.device)
                    torch.npu.empty_cache()
                    pg = torch.npu.NPUGraph()
                    with torch.npu.graph(pg, pool=graph_pool, stream=capture_stream):
                        self._run_prefill_bucket_forward(pb, pw, 0, max_seq_len_bound=ptier)
                    self.prefill_graphs_by_spec[(ptier, pb, pw)] = pg
                if self.dspark_drafter is not None:
                    v_w = self.num_spec_tokens + 1
                    mixed_specs: list[tuple[int, int, int, int]] = []
                    for mtier in short_tiers:
                        m_candidates = (
                            (
                                (1, 1, 128),
                                (2, 1, 128),
                                (4, 1, 128),
                                (5, 1, 128),
                                (6, 1, 128),
                                (8, 1, 128),
                                (12, 1, 128),
                                (16, 1, 128),
                                (24, 1, 128),
                                (32, 1, 128),
                                (4, 2, 128),
                                (5, 2, 128),
                                (6, 2, 128),
                                (8, 2, 128),
                            )
                            if mtier == 256
                            else (
                                (2, 1, 128),
                                (4, 1, 128),
                                (5, 1, 128),
                                (6, 1, 128),
                                (8, 1, 128),
                                (12, 1, 128),
                                (16, 1, 128),
                                (24, 1, 128),
                                (32, 1, 128),
                                (4, 2, 128),
                                (5, 2, 128),
                                (6, 2, 128),
                                (8, 2, 128),
                                (2, 1, 256),
                                (4, 1, 256),
                                (4, 2, 256),
                                (6, 1, 256),
                                (8, 1, 256),
                                (8, 2, 256),
                                (8, 4, 256),
                                (16, 1, 256),
                                (16, 2, 256),
                                (16, 4, 256),
                            )
                        )
                        for vb, pb, pw in m_candidates:
                            m_rows_cand = vb * v_w + pb * pw
                            m_chunk_cand = (m_rows_cand + self.tp_size - 1) // self.tp_size
                            if (
                                vb + pb <= max_b
                                and m_rows_cand <= self._local_max_r
                                and m_chunk_cand <= 512
                            ):
                                mixed_specs.append((mtier, vb, pb, pw))
                    self._captured_mixed_specs = tuple(
                        sorted(
                            mixed_specs,
                            key=lambda s: (s[0], s[1] * v_w + s[2] * s[3], s[1], s[2]),
                        )
                    )
                    for mtier, vb, pb, pw in self._captured_mixed_specs:
                        v_rows = vb * v_w
                        p_rows = pb * pw
                        m_rows = v_rows + p_rows
                        self.row_seq_ids_npu[:v_rows].copy_(
                            torch.arange(vb, dtype=torch.int64, device=self.device)
                            .unsqueeze(1)
                            .expand(vb, v_w)
                            .reshape(-1)
                        )
                        self.row_seq_ids_npu[v_rows:m_rows].copy_(
                            (torch.arange(pb, dtype=torch.int64, device=self.device) + vb)
                            .unsqueeze(1)
                            .expand(pb, pw)
                            .reshape(-1)
                        )
                        self.row_rel_pos_npu[:v_rows].copy_(
                            torch.arange(v_w, dtype=torch.int64, device=self.device)
                            .unsqueeze(0)
                            .expand(vb, v_w)
                            .reshape(-1)
                        )
                        self.row_rel_pos_npu[v_rows:m_rows].copy_(
                            torch.arange(pw, dtype=torch.int64, device=self.device)
                            .unsqueeze(0)
                            .expand(pb, pw)
                            .reshape(-1)
                        )
                        self.positions_npu[:v_rows].copy_(
                            (torch.arange(v_w, dtype=torch.int32, device=self.device) + 1)
                            .unsqueeze(0)
                            .expand(vb, v_w)
                            .reshape(-1)
                        )
                        self.positions_npu[v_rows:m_rows].copy_(
                            torch.arange(pw, dtype=torch.int32, device=self.device)
                            .unsqueeze(0)
                            .expand(pb, pw)
                            .reshape(-1)
                        )
                        self._mixed_p_sample_npu[:pb].copy_(
                            torch.arange(pb, dtype=torch.int64, device=self.device) * pw
                            + (v_rows + pw - 1)
                        )
                        with torch.npu.stream(capture_stream):
                            self._stage_mega_active_mask(pad_rows=m_rows, parity=0)
                            self._run_mixed_bucket_forward(
                                vb, v_w, pb, pw, 0, max_seq_len_bound=mtier
                            )
                        torch.npu.synchronize(self.device)
                        torch.npu.empty_cache()
                        mg = torch.npu.NPUGraph()
                        with torch.npu.graph(mg, pool=graph_pool, stream=capture_stream):
                            self._run_mixed_bucket_forward(
                                vb, v_w, pb, pw, 0, max_seq_len_bound=mtier
                            )
                        self.mixed_graphs_by_spec[(mtier, vb, pb, pw)] = mg
                    self.dspark_drafter.capture_graphs(graph_pool, capture_stream)

            torch.npu.synchronize(self.device)
            # Clear dummy state written during graph warmup/capture
            self.kv_arena.view(torch.uint8).zero_()
            if self.kv_arena_scale is not None:
                self.kv_arena_scale.fill_(1.0)
            for t in self.indexer_k_cache:
                t.zero_()
            if self.comp_even_state is not None:
                self.comp_even_state.zero_()
            self._last_mega_mask_key = None
            return

        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_graph_bucket]
        if not buckets:
            buckets = [1]
        for bucket in buckets:
            with torch.npu.stream(capture_stream):
                # Warmup on capture stream (required before HCCL-inside-NPUGraph capture)
                self._stage_mega_active_mask(pad_rows=bucket, parity=0)
                self._run_decode_bucket_forward(bucket, 0)
            torch.npu.synchronize(self.device)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=capture_stream):
                self._run_decode_bucket_forward(bucket, 0)
            self.decode_graphs[bucket] = graph
        torch.npu.synchronize(self.device)

    @torch.inference_mode()
    def encode_multimodal(self, plan: StepPlanView, header: StepHeader) -> int:
        """Execute `StepOpcode::EncodeMultimodal`: run DeepSeek-V4.1 ViT + Aligner for one slot."""
        req_slot = int(header.num_seqs)
        path_len = int(header.num_encoder_tokens)
        cached_prefix = int(header.num_decoder_rows)
        if path_len == 0:
            self._slot_mm_states.pop(req_slot, None)
            self._slot_mm_fresh.discard(req_slot)
            return 1
        if self.vision_tower is None:
            raise RuntimeError(
                "received StepOpcode::EncodeMultimodal on a text-only DeepSeekV41AscendStepRunner"
            )
        manifest_path = plan.mm_manifest_path(path_len)
        manifest = load_staged_manifest(manifest_path)
        self._mm_start_event.record()
        state = self.vision_tower.encode_manifest(manifest, cached_prefix_tokens=cached_prefix)
        self._mm_end_event.record()
        self._mm_end_event.synchronize()
        self._slot_mm_states[req_slot] = state
        self._slot_mm_fresh.add(req_slot)
        return max(1, int(self._mm_start_event.elapsed_time(self._mm_end_event) * 1000.0))

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        launched = self.launch(plan, header)
        return self.finish(launched)

    def launch(self, plan: StepPlanView, header: StepHeader) -> _AscendLaunchedStep:
        parity = self._step_parity
        self._step_parity ^= 1

        num_seqs = int(header.num_seqs)
        total_tokens = int(header.num_encoder_tokens)
        num_sample = int(header.num_sample_rows)
        is_spec_step = (header.is_dspark_verify != 0) or (
            self.spec_method == "ngram"
            and self.num_spec_tokens > 0
            and (header.flags & STEP_FLAG_DECODE_ONLY) != 0
        )
        is_decode_only = (header.flags & STEP_FLAG_DECODE_ONLY) != 0 and not is_spec_step
        use_dev_tok = is_decode_only and (header.flags & STEP_FLAG_DEVICE_TOKENS) != 0
        use_sampling = (header.flags & STEP_FLAG_SAMPLING) != 0
        use_penalty = (header.flags & STEP_FLAG_PENALTY) != 0
        use_logit_mask = (header.flags & STEP_FLAG_LOGIT_MASK) != 0
        is_multimodal = (header.flags & STEP_FLAG_MULTIMODAL) != 0

        if self.use_dp_attn and not is_multimodal:
            return self._launch_dp2(plan, header, parity)
        if total_tokens > self._local_max_r:
            raise RuntimeError(
                f"Non-DP step received total_tokens={total_tokens} exceeding local workspace "
                f"capacity _local_max_r={self._local_max_r} (is_multimodal={is_multimodal})"
            )

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        sample_rows_np = plan.sample_row_indices(num_sample)
        sample_slots_np = slot_np[sample_rows_np] if num_sample > 0 else np.empty(0, dtype=np.int32)
        seq_slots_np = slot_np[q_start_np[:num_seqs]]
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.bt_width]
        active_mla_pt = (pt_np[seq_slots_np, :] + 1).astype(np.int32)

        q_lens = np.diff(q_start_np)
        p_min = pos_np[q_start_np[:num_seqs]].astype(np.int64)
        p_max = pos_np[q_start_np[1:] - 1].astype(np.int64)
        swa_pt = (
            self.swa_pool.map_active_windows(active_mla_pt, p_min, p_max)
            if self.swa_pool is not None
            else active_mla_pt
        )

        row_seq_ids = np.repeat(np.arange(num_seqs, dtype=np.int64), q_lens)
        row_rel_pos = np.arange(total_tokens, dtype=np.int64) - np.repeat(
            q_start_np[:num_seqs].astype(np.int64), q_lens
        )
        row_comp_slots = (slot_np.astype(np.int64) + 1).clip(0, self.max_seqs)
        c_hi = np.clip(pos_np.astype(np.int64) // 128, 0, self.bt_width - 1)
        phys_write_pages = swa_pt[row_seq_ids, c_hi].astype(np.int64)
        swa_write_slots = np.where(
            phys_write_pages > 0, (phys_write_pages * 128) + (pos_np.astype(np.int64) % 128), 0
        )
        mla_write_pages = active_mla_pt[row_seq_ids, c_hi].astype(np.int64)
        max_seq_len_bound = int(p_max.max()) + 1 if num_seqs > 0 else 128

        self.start_events[parity].record()
        flash_completed = (
            self._stage_flash_offload_step(
                active_mla_pt=active_mla_pt,
                mla_write_pages=mla_write_pages,
                pos_np=pos_np,
                q_start_np=q_start_np,
                num_seqs=num_seqs,
            )
            if self.flash_offload is not None and num_seqs > 0
            else []
        )

        h2d_slots = self._h2d_slots_cpu[parity][:num_seqs]
        h2d_slots.copy_(torch.from_numpy(seq_slots_np.astype(np.int64, copy=False)))
        self.slots_npu[:num_seqs].copy_(h2d_slots, non_blocking=True)
        if use_dev_tok:
            s_idx = self.slots_npu[:num_seqs]
            torch.index_select(self.slot_last_tok_npu, 0, s_idx, out=self.token_ids_npu[:num_seqs])
            torch.index_select(self.slot_lb_npu, 0, s_idx, out=self.lookback_npu[:num_seqs])
        else:
            h2d_tok = self._h2d_tok_cpu[parity][:total_tokens]
            h2d_tok.copy_(torch.from_numpy(tok_np.astype(np.int32, copy=False)))
            self.token_ids_npu[:total_tokens].copy_(h2d_tok, non_blocking=True)
        h2d_pos = self._h2d_pos_cpu[parity][:total_tokens]
        h2d_pos.copy_(torch.from_numpy(pos_np.astype(np.int32, copy=False)))
        self.positions_npu[:total_tokens].copy_(h2d_pos, non_blocking=True)
        h2d_rs = self._h2d_row_seq_cpu[parity][:total_tokens]
        h2d_rs.copy_(torch.from_numpy(row_seq_ids))
        self.row_seq_ids_npu[:total_tokens].copy_(h2d_rs, non_blocking=True)
        h2d_rr = self._h2d_row_rel_cpu[parity][:total_tokens]
        h2d_rr.copy_(torch.from_numpy(row_rel_pos))
        self.row_rel_pos_npu[:total_tokens].copy_(h2d_rr, non_blocking=True)
        h2d_rc = self._h2d_row_comp_cpu[parity][:total_tokens]
        h2d_rc.copy_(torch.from_numpy(row_comp_slots))
        self.row_comp_slots_npu[:total_tokens].copy_(h2d_rc, non_blocking=True)
        if (
            is_spec_step
            and total_tokens > 0
            and self.dspark_drafter is not None
            and not self._has_cpu_engram
        ):
            self.dspark_drafter.resolve_device_tokens(
                self.token_ids_npu[:total_tokens],
                self.row_comp_slots_npu[:total_tokens],
                self.row_rel_pos_npu[:total_tokens],
            )
        h2d_sw = self._h2d_swa_write_cpu[parity][:total_tokens]
        h2d_sw.copy_(torch.from_numpy(swa_write_slots))
        self.swa_write_slots_npu[:total_tokens].copy_(h2d_sw, non_blocking=True)
        h2d_mw = self._h2d_mla_write_cpu[parity][:total_tokens]
        h2d_mw.copy_(torch.from_numpy(mla_write_pages))
        self.mla_write_pages_npu[:total_tokens].copy_(h2d_mw, non_blocking=True)
        h2d_sbt = self._h2d_swa_bt_cpu[parity][:num_seqs]
        h2d_sbt.copy_(torch.from_numpy(swa_pt.astype(np.int32, copy=False)))
        self.swa_bt_npu[:num_seqs].copy_(h2d_sbt, non_blocking=True)
        h2d_mbt = self._h2d_mla_bt_cpu[parity][:num_seqs]
        h2d_mbt.copy_(torch.from_numpy(active_mla_pt))
        self.mla_bt_npu[:num_seqs].copy_(h2d_mbt, non_blocking=True)
        if self.has_engram:
            if use_dev_tok and self._has_cpu_engram:
                # Drain previous step's D2H copy so CPU-resident Engram sees exact sampled token
                if self._prev_launched_parity >= 0 and self._prev_sample_slots:
                    self.end_events[self._prev_launched_parity].synchronize()
                    prev_toks = self.out_io_cpu_tokens[self._prev_launched_parity][
                        : len(self._prev_sample_slots)
                    ].tolist()
                    for i, ps in enumerate(self._prev_sample_slots):
                        self._slot_last_tok_cpu[ps] = int(prev_toks[i][0])
                dev_tok_cpu = self._slot_last_tok_cpu[seq_slots_np].copy()
                dev_lb_cpu = self._slot_lb_cpu[seq_slots_np].copy()
                self._last_tok_cpu = torch.from_numpy(dev_tok_cpu)
                self._last_lb_cpu = torch.from_numpy(dev_lb_cpu)
                # Advance CPU lookback mirror for next step
                for s_i, sl in enumerate(seq_slots_np):
                    self._slot_lb_cpu[sl, 0:2] = dev_lb_cpu[s_i, 1:3]
                    self._slot_lb_cpu[sl, 2] = dev_tok_cpu[s_i]
            else:
                lb_np = plan.engram_prev_window(num_seqs).astype(np.int32, copy=True)
                self._last_tok_cpu = torch.from_numpy(tok_np.astype(np.int32, copy=True))
                self._last_lb_cpu = torch.from_numpy(lb_np)
                if not use_dev_tok:
                    h2d_lb = self._h2d_lb_cpu[parity][:num_seqs]
                    h2d_lb.copy_(self._last_lb_cpu)
                    self.lookback_npu[:num_seqs].copy_(h2d_lb, non_blocking=True)
                # Record trailing 3 tokens per sequence into CPU lookback mirror
                for s_i in range(num_seqs):
                    sl = int(seq_slots_np[s_i])
                    s_beg = int(q_start_np[s_i])
                    s_end = int(q_start_np[s_i + 1])
                    seq_hist = np.concatenate([lb_np[s_i], tok_np[s_beg:s_end].astype(np.int32)])
                    self._slot_lb_cpu[sl] = seq_hist[-3:]
            self._last_seq_ids_cpu = torch.from_numpy(row_seq_ids.copy())
            self._last_rel_pos_cpu = torch.from_numpy(row_rel_pos.copy())

        use_graph = (
            is_decode_only
            and not use_sampling
            and not use_penalty
            and not use_logit_mask
            and total_tokens == num_seqs
            and not self._has_cpu_engram
            and (bool(self.decode_graphs) or bool(self.decode_graphs_by_tier))
        )
        verify_width = self.num_spec_tokens + 1
        base_verify_ok = (
            is_spec_step
            and self.dspark_drafter is not None
            and not (use_sampling or use_penalty or use_logit_mask)
            and not self._has_cpu_engram
            and bool(self.verify_graphs_by_tier)
        )
        is_uniform_verify = (
            base_verify_ok
            and total_tokens == num_seqs * verify_width
            and num_sample == total_tokens
            and bool(np.all(q_lens == verify_width))
        )
        is_ragged_verify = (
            base_verify_ok
            and not is_uniform_verify
            and can_use_ragged_verify_graph(
                q_start_np=q_start_np,
                q_lens=q_lens,
                pos_np=pos_np,
                seq_lens_np=plan.seq_lens(num_seqs),
                sample_rows_np=sample_rows_np,
                total_tokens=total_tokens,
                width=verify_width,
                max_seq_len=self.max_model_len,
                bt_width=self.bt_width,
            )
        )
        if not is_decode_only:
            for s_i in range(num_seqs):
                beg = int(q_start_np[s_i])
                if int(pos_np[beg]) == 0:
                    s_slot = int(slot_np[beg])
                    if s_slot in self._slot_mm_fresh:
                        self._slot_mm_fresh.discard(s_slot)
                    elif not is_multimodal:
                        self._slot_mm_states.pop(s_slot, None)
        graph: torch.npu.NPUGraph | None = None
        bucket = total_tokens
        ragged_pad_idx_t: torch.Tensor | None = None
        obs_key = ""
        if is_multimodal:
            graph = None
        elif is_uniform_verify or is_ragged_verify:
            cand_vb = next(
                (b for b in getattr(self, "_captured_verify_buckets", ()) if b >= num_seqs),
                None,
            )
            if cand_vb is not None:
                want_hi = (
                    self._high_batch_verify_width > 0
                    and num_seqs > 0
                    and int(q_lens.max()) <= self._high_batch_verify_width
                    and (
                        num_seqs >= self.spec_high_batch_threshold
                        or bool(np.all(q_lens == self._high_batch_verify_width))
                    )
                )
                for tier in self.decode_graph_tiers:
                    if (
                        want_hi
                        and max_seq_len_bound <= tier
                        and (tier, cand_vb) in self.verify_graphs_high_batch
                    ):
                        verify_width = self._high_batch_verify_width
                        is_uniform_verify = (
                            total_tokens == num_seqs * verify_width
                            and num_sample == total_tokens
                            and bool(np.all(q_lens == verify_width))
                        )
                        is_ragged_verify = not is_uniform_verify
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_high_batch[(tier, cand_vb)]
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}:w{verify_width}"
                        break
                    if max_seq_len_bound <= tier and (tier, cand_vb) in self.verify_graphs_by_tier:
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_by_tier[(tier, cand_vb)]
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}"
                        break
        elif use_graph:
            if self.decode_graphs_by_tier:
                cand_b = next((b for b in self._captured_buckets if b >= total_tokens), None)
                if cand_b is not None:
                    for tier in self.decode_graph_tiers:
                        if (
                            max_seq_len_bound <= tier
                            and (tier, cand_b) in self.decode_graphs_by_tier
                        ):
                            bucket = cand_b
                            graph = self.decode_graphs_by_tier[(tier, cand_b)]
                            obs_key = f"graph:decode:t{tier}:b{cand_b}"
                            break
            elif self.decode_graphs:
                cand_b = select_decode_bucket(total_tokens, self.max_graph_bucket)
                graph = self.decode_graphs.get(cand_b)
                if graph is not None:
                    bucket = cand_b
                    obs_key = f"graph:decode:b{cand_b}"
        if not obs_key:
            if is_decode_only:
                mode_tag = "decode"
            elif is_spec_step:
                if is_uniform_verify or is_ragged_verify:
                    mode_tag = "verify"
                elif num_seqs > 1 and bool(np.any(q_lens <= verify_width)):
                    mode_tag = "mixed"
                else:
                    mode_tag = "prefill"
            else:
                mode_tag = "prefill"
            obs_key = f"eager:{mode_tag}"

        main_x_out: torch.Tensor | None = None
        if graph is not None:
            if is_ragged_verify:
                # Scatter ragged [total_tokens] into uniform [cand_vb * verify_width] slots
                # with dummy zero write slots for padded positions (no KV/comp mutation).
                pad_map_np = (row_seq_ids * verify_width + row_rel_pos).astype(np.int64)
                h2d_pm = self._h2d_sample_idx_cpu[parity][:total_tokens]
                h2d_pm.copy_(torch.from_numpy(pad_map_np))
                ragged_pad_idx_t = self._sample_idx_npu[:total_tokens]
                ragged_pad_idx_t.copy_(h2d_pm, non_blocking=True)
                p_tok = self.token_ids_npu[:total_tokens].clone()
                p_pos = self.positions_npu[:total_tokens].clone()
                p_rs = self.row_seq_ids_npu[:total_tokens].clone()
                p_rr = self.row_rel_pos_npu[:total_tokens].clone()
                p_rc = self.row_comp_slots_npu[:total_tokens].clone()
                p_sw = self.swa_write_slots_npu[:total_tokens].clone()
                p_mw = self.mla_write_pages_npu[:total_tokens].clone()
                self.token_ids_npu[:bucket].zero_()
                self.positions_npu[:bucket].zero_()
                self.row_seq_ids_npu[:bucket].zero_()
                self.row_rel_pos_npu[:bucket].zero_()
                self.row_comp_slots_npu[:bucket].zero_()
                self.swa_write_slots_npu[:bucket].zero_()
                self.mla_write_pages_npu[:bucket].zero_()
                self.token_ids_npu.index_copy_(0, ragged_pad_idx_t, p_tok)
                self.positions_npu.index_copy_(0, ragged_pad_idx_t, p_pos)
                self.row_seq_ids_npu.index_copy_(0, ragged_pad_idx_t, p_rs)
                self.row_rel_pos_npu.index_copy_(0, ragged_pad_idx_t, p_rr)
                self.row_comp_slots_npu.index_copy_(0, ragged_pad_idx_t, p_rc)
                self.swa_write_slots_npu.index_copy_(0, ragged_pad_idx_t, p_sw)
                self.mla_write_pages_npu.index_copy_(0, ragged_pad_idx_t, p_mw)
            elif bucket > total_tokens:
                self.token_ids_npu[total_tokens:bucket].zero_()
                self.positions_npu[total_tokens:bucket].zero_()
                self.row_seq_ids_npu[total_tokens:bucket].zero_()
                self.row_rel_pos_npu[total_tokens:bucket].zero_()
                self.row_comp_slots_npu[total_tokens:bucket].zero_()
                self.swa_write_slots_npu[total_tokens:bucket].zero_()
                self.mla_write_pages_npu[total_tokens:bucket].zero_()
            if is_ragged_verify:
                self._stage_mega_active_mask(
                    pad_rows=bucket, parity=parity, active_indices=pad_map_np
                )
            else:
                self._stage_mega_active_mask(
                    pad_rows=bucket, parity=parity, active_rows=total_tokens
                )
            if self.flash_offload is not None:
                self.flash_offload.wait_h2d_on_compute_stream()
            graph.replay()
            self._npugraph_in_flight = True
            if ragged_pad_idx_t is not None:
                if self.dspark_main_x_buf is not None:
                    main_x_out = self.dspark_main_x_buf.index_select(0, ragged_pad_idx_t)
                self.out_tokens_npu[parity][:num_sample].copy_(
                    self.out_tokens_npu[0].index_select(0, ragged_pad_idx_t)
                )
                self.out_logprobs_npu[parity][:num_sample].copy_(
                    self.out_logprobs_npu[0].index_select(0, ragged_pad_idx_t)
                )
            else:
                if self.dspark_main_x_buf is not None:
                    main_x_out = self.dspark_main_x_buf[:total_tokens]
                if parity != 0:
                    self.out_tokens_npu[parity][:num_sample].copy_(
                        self.out_tokens_npu[0][:num_sample]
                    )
                    self.out_logprobs_npu[parity][:num_sample].copy_(
                        self.out_logprobs_npu[0][:num_sample]
                    )
        else:
            self._drain_in_flight_npugraph()
            uniform_w = (
                int(q_lens[0])
                if (
                    num_seqs > 0 and 1 <= int(q_lens[0]) <= 16 and bool(np.all(q_lens == q_lens[0]))
                )
                else 0
            )
            self._stage_mega_active_mask(
                pad_rows=total_tokens, parity=parity, active_rows=total_tokens
            )
            final_h = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                max_seq_len_bound=max_seq_len_bound,
                uniform_width=uniform_w,
                qsl_np=None if (uniform_w >= 1 and not is_multimodal) else q_start_np,
                pos_np=None if (uniform_w >= 1 and not is_multimodal) else pos_np,
                slot_np=slot_np if is_multimodal else None,
                is_multimodal=is_multimodal,
                allow_flash_on_demand=(self.flash_offload is not None),
            )
            if self.dspark_main_x_buf is not None:
                main_x_out = self.dspark_main_x_buf[:total_tokens]
            if num_sample > 0:
                h2d_sidx = self._h2d_sample_idx_cpu[parity][:num_sample]
                h2d_sidx.copy_(torch.from_numpy(sample_rows_np.astype(np.int64, copy=False)))
                sample_idx = self._sample_idx_npu[:num_sample]
                sample_idx.copy_(h2d_sidx, non_blocking=True)
                sample_h = final_h.index_select(0, sample_idx)
                logits = self._compute_lm_head(sample_h, out=self.logits_buf[:num_sample])
                if use_sampling or use_penalty or use_logit_mask:
                    if use_penalty and self._penalty_state is None:
                        self._penalty_state = SlotPenaltyState(
                            self.max_seqs + 1, device=self.device
                        )
                    full_logits = self._gather_tp_logits_for_sampler(logits[:num_sample])
                    stage_and_sample_stochastic_logits(
                        plan=plan,
                        logits=full_logits,
                        count=num_sample,
                        vocab_size=self.vocab_size,
                        world_size=1,
                        tp_group=None,
                        temp_np=self._temp_np[parity],
                        top_p_np=self._top_p_np[parity],
                        top_k_np=self._top_k_np[parity],
                        seed_np=self._seed_np[parity],
                        temp_cpu=self._temp_cpu[parity],
                        top_p_cpu=self._top_p_cpu[parity],
                        top_k_cpu=self._top_k_cpu[parity],
                        seed_cpu=self._seed_cpu[parity],
                        temp_gpu=self._temp_npu[parity],
                        top_p_gpu=self._top_p_npu[parity],
                        top_k_gpu=self._top_k_npu[parity],
                        seed_gpu=self._seed_npu[parity],
                        out_tokens_gpu=self.out_tokens_npu[parity],
                        out_logprobs_gpu=self.out_logprobs_npu[parity],
                        use_penalty=use_penalty,
                        penalty_state=self._penalty_state,
                        sample_slots_np=sample_slots_np,
                        slots_stage_np=self._pen_slots_np[parity],
                        pres_stage_np=self._pen_pres_np[parity],
                        freq_stage_np=self._pen_freq_np[parity],
                        reset_stage_np=self._pen_reset_np[parity],
                        slots_cpu=self._pen_slots_cpu[parity],
                        pres_cpu=self._pen_pres_cpu[parity],
                        freq_cpu=self._pen_freq_cpu[parity],
                        reset_cpu=self._pen_reset_cpu[parity],
                        slots_gpu=self._pen_slots_npu[parity],
                        pres_gpu=self._pen_pres_npu[parity],
                        freq_gpu=self._pen_freq_npu[parity],
                        reset_gpu=self._pen_reset_npu[parity],
                        use_logit_mask=use_logit_mask,
                    )
                else:
                    self.tp_comm.top2_argmax(
                        logits,
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[parity],
                        out_logprobs=self.out_logprobs_npu[parity],
                    )

        if self.flash_offload is not None:
            self._flash_has_prev_hits = max_seq_len_bound > self.index_topk
            if flash_completed:
                self.flash_offload.rolling_writeback_completed_pages(flash_completed)
        # Commit sampled tokens & lookback into device-resident slot state for next decode step
        if num_sample > 0 and not is_spec_step:
            h2d_ss = self._h2d_samp_slots_cpu[parity][:num_sample]
            h2d_ss.copy_(torch.from_numpy(sample_slots_np.astype(np.int64, copy=False)))
            samp_slots_t = self._samp_slots_npu[:num_sample]
            samp_slots_t.copy_(h2d_ss, non_blocking=True)
            self.slot_last_tok_npu.index_copy_(
                0, samp_slots_t, self.out_tokens_npu[parity][:num_sample, 0]
            )
            if is_decode_only and total_tokens == num_seqs:
                s_idx = self.slots_npu[:num_seqs]
                self.next_lb_npu[:num_seqs, 0:2].copy_(self.lookback_npu[:num_seqs, 1:3])
                self.next_lb_npu[:num_seqs, 2].copy_(self.token_ids_npu[:num_seqs])
                self.slot_lb_npu.index_copy_(0, s_idx, self.next_lb_npu[:num_seqs])
            elif self.has_engram:
                h2d_slb = self._h2d_slot_lb_cpu[parity]
                h2d_slb.copy_(torch.from_numpy(self._slot_lb_cpu))
                self.slot_lb_npu.copy_(h2d_slb, non_blocking=True)

        if (self.is_result_rank or self._has_cpu_engram or is_spec_step) and num_sample > 0:
            self.out_io_cpu_tokens[parity][:num_sample].copy_(
                self.out_tokens_npu[parity][:num_sample], non_blocking=True
            )
            self.out_io_cpu_logprobs[parity][:num_sample].copy_(
                self.out_logprobs_npu[parity][:num_sample], non_blocking=True
            )
        self.end_events[parity].record()
        self._prev_launched_parity = parity
        self._prev_sample_slots = [int(s) for s in sample_slots_np[:num_sample]]

        spec_ctx = (
            _AscendSpecVerifyContext(
                num_sample=num_sample,
                sample_rows_np=sample_rows_np.copy(),
                slot_np=slot_np.copy(),
                tok_np=tok_np.copy(),
                pos_np=pos_np.copy(),
                q_start_np=q_start_np.copy(),
                pt_np=pt_np.copy(),
                main_x_out=main_x_out,
            )
            if is_spec_step and num_sample > 0
            else None
        )
        return _AscendLaunchedStep(
            parity=parity,
            num_out=num_sample,
            sample_slots_out=self._prev_sample_slots,
            spec_ctx=spec_ctx,
            obs_key=obs_key,
        )

    def _launch_dp2(
        self, plan: StepPlanView, header: StepHeader, parity: int
    ) -> _AscendLaunchedStep:
        """DP=2 x TP=8 Attention + EP=16 MoE step launch (static slot % 2 ownership)."""
        num_seqs = int(header.num_seqs)
        total_tokens = int(header.num_encoder_tokens)
        num_sample = int(header.num_sample_rows)
        is_spec_step = (header.is_dspark_verify != 0) or (
            self.spec_method == "ngram"
            and self.num_spec_tokens > 0
            and (header.flags & STEP_FLAG_DECODE_ONLY) != 0
        )
        is_decode_only = (header.flags & STEP_FLAG_DECODE_ONLY) != 0 and not is_spec_step
        use_dev_tok = is_decode_only and (header.flags & STEP_FLAG_DEVICE_TOKENS) != 0
        use_sampling = (header.flags & STEP_FLAG_SAMPLING) != 0
        use_penalty = (header.flags & STEP_FLAG_PENALTY) != 0
        use_logit_mask = (header.flags & STEP_FLAG_LOGIT_MASK) != 0
        need_stochastic = use_sampling or use_penalty or use_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        sample_rows_np = plan.sample_row_indices(num_sample)
        sample_slots_np = slot_np[sample_rows_np] if num_sample > 0 else np.empty(0, dtype=np.int32)
        seq_slots_np = slot_np[q_start_np[:num_seqs]]
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.bt_width]
        q_lens = np.diff(q_start_np)
        p_max_all = pos_np[q_start_np[1:] - 1].astype(np.int64)
        max_seq_len_bound = int(p_max_all.max()) + 1 if num_seqs > 0 else 128

        if self._dp_page_valid_mask is not None and num_seqs > 0:
            self._track_dp2_kv_pages(seq_slots_np, q_start_np, pos_np, pt_np, num_seqs)

        # Partition sequences by slot_id % dp_size == dp_rank (deterministic across all 16 ranks)
        dp_seqs_by_rank = [
            [i for i in range(num_seqs) if (int(seq_slots_np[i]) % self.dp_size) == d]
            for d in range(self.dp_size)
        ]
        dp_rows = max((sum(int(q_lens[i]) for i in seqs) for seqs in dp_seqs_by_rank), default=1)
        dp_rows = max(dp_rows, 1)
        if dp_rows > self._local_max_r:
            raise RuntimeError(
                f"_launch_dp2 received dp_rows={dp_rows} exceeding per-DP workspace capacity "
                f"_local_max_r={self._local_max_r} (max_step_tokens={self.max_step_tokens}, dp_size={self.dp_size})"
            )
        dp_seqs = max((len(seqs) for seqs in dp_seqs_by_rank), default=1)
        dp_seqs = max(dp_seqs, 1)

        local_seq_idxs = dp_seqs_by_rank[self.dp_rank]
        local_num_seqs = len(local_seq_idxs)

        if local_num_seqs > 0:
            loc_seq_slots = seq_slots_np[local_seq_idxs]
            loc_mla_pt = (pt_np[loc_seq_slots, :] + 1).astype(np.int32)
            loc_q_lens = q_lens[local_seq_idxs]
            loc_p_min = np.array(
                [int(pos_np[q_start_np[i]]) for i in local_seq_idxs], dtype=np.int64
            )
            loc_p_max = np.array(
                [int(pos_np[q_start_np[i + 1] - 1]) for i in local_seq_idxs], dtype=np.int64
            )
            loc_swa_pt = (
                self.swa_pool.map_active_windows(loc_mla_pt, loc_p_min, loc_p_max)
                if self.swa_pool is not None
                else loc_mla_pt
            )

            tok_parts: list[np.ndarray] = []
            pos_parts: list[np.ndarray] = []
            slot_parts: list[np.ndarray] = []
            global_to_local_row: dict[int, int] = {}
            cur_r = 0
            for gi in local_seq_idxs:
                sb = int(q_start_np[gi])
                se = int(q_start_np[gi + 1])
                tok_parts.append(tok_np[sb:se])
                pos_parts.append(pos_np[sb:se])
                slot_parts.append(slot_np[sb:se])
                for gr in range(sb, se):
                    global_to_local_row[gr] = cur_r
                    cur_r += 1
            loc_tok = np.concatenate(tok_parts)
            loc_pos = np.concatenate(pos_parts)
            loc_slot = np.concatenate(slot_parts)
            local_rows = len(loc_tok)
            loc_q_start = np.zeros(local_num_seqs + 1, dtype=np.int64)
            np.cumsum(loc_q_lens, out=loc_q_start[1:])
            loc_row_seq_ids = np.repeat(np.arange(local_num_seqs, dtype=np.int64), loc_q_lens)
            loc_row_rel_pos = np.arange(local_rows, dtype=np.int64) - np.repeat(
                loc_q_start[:local_num_seqs], loc_q_lens
            )
            loc_row_comp_slots = (loc_slot.astype(np.int64) + 1).clip(0, self.max_seqs)
            loc_c_hi = np.clip(loc_pos.astype(np.int64) // 128, 0, self.bt_width - 1)
            loc_phys_wp = loc_swa_pt[loc_row_seq_ids, loc_c_hi].astype(np.int64)
            loc_swa_write = np.where(
                loc_phys_wp > 0, (loc_phys_wp * 128) + (loc_pos.astype(np.int64) % 128), 0
            )
            loc_mla_write = loc_mla_pt[loc_row_seq_ids, loc_c_hi].astype(np.int64)
            loc_sample_rows_list = [
                global_to_local_row[int(gr)]
                for gr in sample_rows_np
                if int(gr) in global_to_local_row
            ]
            loc_sample_slots_list = [
                int(sample_slots_np[idx])
                for idx, gr in enumerate(sample_rows_np)
                if int(gr) in global_to_local_row
            ]
            loc_sample_plan_idxs = [
                idx for idx, gr in enumerate(sample_rows_np) if int(gr) in global_to_local_row
            ]
        else:
            loc_seq_slots = np.empty(0, dtype=np.int32)
            local_rows = 0
            loc_sample_rows_list = []
            loc_sample_slots_list = []
            loc_sample_plan_idxs = []

        local_num_sample = len(loc_sample_rows_list)
        dp_sample_rows = max(
            (
                sum(1 for s in sample_slots_np if (int(s) % self.dp_size) == d)
                for d in range(self.dp_size)
            ),
            default=1,
        )
        dp_sample_rows = max(dp_sample_rows, 1)

        self.start_events[parity].record()
        flash_completed_dp = (
            self._stage_flash_offload_step(
                active_mla_pt=loc_mla_pt,
                mla_write_pages=loc_mla_write,
                pos_np=loc_pos,
                q_start_np=loc_q_start,
                num_seqs=local_num_seqs,
            )
            if self.flash_offload is not None and local_num_seqs > 0
            else []
        )

        if local_num_seqs > 0:
            h2d_slots = self._h2d_slots_cpu[parity][:local_num_seqs]
            h2d_slots.copy_(torch.from_numpy(loc_seq_slots.astype(np.int64, copy=False)))
            self.slots_npu[:local_num_seqs].copy_(h2d_slots, non_blocking=True)
            if use_dev_tok:
                s_idx = self.slots_npu[:local_num_seqs]
                torch.index_select(
                    self.slot_last_tok_npu, 0, s_idx, out=self.token_ids_npu[:local_num_seqs]
                )
                torch.index_select(
                    self.slot_lb_npu, 0, s_idx, out=self.lookback_npu[:local_num_seqs]
                )
            else:
                h2d_tok = self._h2d_tok_cpu[parity][:local_rows]
                h2d_tok.copy_(torch.from_numpy(loc_tok.astype(np.int32, copy=False)))
                self.token_ids_npu[:local_rows].copy_(h2d_tok, non_blocking=True)
            h2d_pos = self._h2d_pos_cpu[parity][:local_rows]
            h2d_pos.copy_(torch.from_numpy(loc_pos.astype(np.int32, copy=False)))
            self.positions_npu[:local_rows].copy_(h2d_pos, non_blocking=True)
            h2d_rs = self._h2d_row_seq_cpu[parity][:local_rows]
            h2d_rs.copy_(torch.from_numpy(loc_row_seq_ids))
            self.row_seq_ids_npu[:local_rows].copy_(h2d_rs, non_blocking=True)
            h2d_rr = self._h2d_row_rel_cpu[parity][:local_rows]
            h2d_rr.copy_(torch.from_numpy(loc_row_rel_pos))
            self.row_rel_pos_npu[:local_rows].copy_(h2d_rr, non_blocking=True)
            h2d_rc = self._h2d_row_comp_cpu[parity][:local_rows]
            h2d_rc.copy_(torch.from_numpy(loc_row_comp_slots))
            self.row_comp_slots_npu[:local_rows].copy_(h2d_rc, non_blocking=True)
            if (
                is_spec_step
                and local_rows > 0
                and self.dspark_drafter is not None
                and not self._has_cpu_engram
            ):
                self.dspark_drafter.resolve_device_tokens(
                    self.token_ids_npu[:local_rows],
                    self.row_comp_slots_npu[:local_rows],
                    self.row_rel_pos_npu[:local_rows],
                )
            h2d_sw = self._h2d_swa_write_cpu[parity][:local_rows]
            h2d_sw.copy_(torch.from_numpy(loc_swa_write))
            self.swa_write_slots_npu[:local_rows].copy_(h2d_sw, non_blocking=True)
            h2d_mw = self._h2d_mla_write_cpu[parity][:local_rows]
            h2d_mw.copy_(torch.from_numpy(loc_mla_write))
            self.mla_write_pages_npu[:local_rows].copy_(h2d_mw, non_blocking=True)
            h2d_sbt = self._h2d_swa_bt_cpu[parity][:local_num_seqs]
            h2d_sbt.copy_(torch.from_numpy(loc_swa_pt.astype(np.int32, copy=False)))
            self.swa_bt_npu[:local_num_seqs].copy_(h2d_sbt, non_blocking=True)
            h2d_mbt = self._h2d_mla_bt_cpu[parity][:local_num_seqs]
            h2d_mbt.copy_(torch.from_numpy(loc_mla_pt))
            self.mla_bt_npu[:local_num_seqs].copy_(h2d_mbt, non_blocking=True)

            if self.has_engram and not use_dev_tok:
                lb_all = plan.engram_prev_window(num_seqs).astype(np.int32, copy=False)
                loc_lb = lb_all[local_seq_idxs].copy()
                h2d_lb = self._h2d_lb_cpu[parity][:local_num_seqs]
                h2d_lb.copy_(torch.from_numpy(loc_lb))
                self.lookback_npu[:local_num_seqs].copy_(h2d_lb, non_blocking=True)
                for si, gi in enumerate(local_seq_idxs):
                    sl = int(seq_slots_np[gi])
                    sb = int(q_start_np[gi])
                    se = int(q_start_np[gi + 1])
                    seq_hist = np.concatenate([loc_lb[si], tok_np[sb:se].astype(np.int32)])
                    self._slot_lb_cpu[sl] = seq_hist[-3:]

        verify_width = self.num_spec_tokens + 1
        max_vb = self._captured_verify_buckets[-1] if self._captured_verify_buckets else 0
        use_verify_graph = (
            is_spec_step
            and not need_stochastic
            and num_seqs > 0
            and dp_seqs <= max_vb
            and not self._has_cpu_engram
            and bool(self.verify_graphs_by_tier)
            and can_use_ragged_verify_graph(
                q_start_np=q_start_np,
                q_lens=q_lens,
                pos_np=pos_np,
                seq_lens_np=plan.seq_lens(num_seqs),
                sample_rows_np=sample_rows_np,
                total_tokens=total_tokens,
                width=verify_width,
                max_seq_len=self.max_model_len,
                bt_width=self.bt_width,
            )
        )
        use_decode_graph = (
            is_decode_only
            and total_tokens == num_seqs
            and not self._has_cpu_engram
            and bool(self.decode_graphs_by_tier)
        )
        graph: torch.npu.NPUGraph | None = None
        is_verify_graph = False
        is_prefill_graph = False
        is_mixed_graph = False
        mixed_v_bucket = 0
        mixed_p_bucket = 0
        mixed_p_width = 0
        mixed_out_stride = 0
        mixed_v_by_dp: list[list[int]] = []
        mixed_p_by_dp: list[list[int]] = []
        is_ragged_verify_local = False
        bucket = dp_rows
        graph_seqs = dp_seqs
        obs_key = ""
        if use_verify_graph:
            cand_vb = next((b for b in self._captured_verify_buckets if b >= dp_seqs), None)
            if cand_vb is not None:
                want_hi = (
                    self._high_batch_verify_width > 0
                    and num_seqs > 0
                    and int(q_lens.max()) <= self._high_batch_verify_width
                    and (
                        num_seqs >= self.spec_high_batch_threshold
                        or bool(np.all(q_lens == self._high_batch_verify_width))
                    )
                )
                for tier in self.decode_graph_tiers:
                    if (
                        want_hi
                        and max_seq_len_bound <= tier
                        and (tier, cand_vb) in self.verify_graphs_high_batch
                    ):
                        verify_width = self._high_batch_verify_width
                        graph_seqs = cand_vb
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_high_batch[(tier, cand_vb)]
                        is_verify_graph = True
                        is_ragged_verify_local = local_num_seqs > 0 and not bool(
                            np.all(loc_q_lens == verify_width)
                        )
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}:w{verify_width}"
                        break
                    if max_seq_len_bound <= tier and (tier, cand_vb) in self.verify_graphs_by_tier:
                        graph_seqs = cand_vb
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_by_tier[(tier, cand_vb)]
                        is_verify_graph = True
                        is_ragged_verify_local = local_num_seqs > 0 and not bool(
                            np.all(loc_q_lens == verify_width)
                        )
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}"
                        break
        elif use_decode_graph:
            cand_b = next((b for b in self._captured_buckets if b >= dp_rows), None)
            if cand_b is not None:
                for tier in self.decode_graph_tiers:
                    if max_seq_len_bound <= tier and (tier, cand_b) in self.decode_graphs_by_tier:
                        graph_seqs = cand_b
                        bucket = cand_b
                        graph = self.decode_graphs_by_tier[(tier, cand_b)]
                        obs_key = f"graph:decode:t{tier}:b{cand_b}"
                        break
        elif (
            is_spec_step
            and not need_stochastic
            and not is_decode_only
            and not self._has_cpu_engram
            and num_seqs > 1
            and bool(self._captured_mixed_specs)
        ):
            sample_set = set(int(r) for r in sample_rows_np)
            v_by_dp: list[list[int]] = [[] for _ in range(self.dp_size)]
            p_by_dp: list[list[int]] = [[] for _ in range(self.dp_size)]
            max_p_len = 0
            valid_mixed = True
            for d_i, seqs_d in enumerate(dp_seqs_by_rank):
                for gi in seqs_d:
                    ql = int(q_lens[gi])
                    sb = int(q_start_np[gi])
                    se = int(q_start_np[gi + 1])
                    is_v = (
                        ql <= verify_width
                        and int(pos_np[sb]) > 0
                        and all(r in sample_set for r in range(sb, se))
                    )
                    if is_v:
                        v_by_dp[d_i].append(gi)
                    else:
                        if ql > 0 and (se - 1) in sample_set:
                            # Prefill sequence completing its prompt in this step
                            p_by_dp[d_i].append(gi)
                            if ql > max_p_len:
                                max_p_len = ql
                        elif ql > 0 and all(r not in sample_set for r in range(sb, se)):
                            # Partial prefill chunk (no sample row)
                            p_by_dp[d_i].append(gi)
                            if ql > max_p_len:
                                max_p_len = ql
                        else:
                            valid_mixed = False
                            break
                if not valid_mixed:
                    break
            max_v = max((len(v) for v in v_by_dp), default=0)
            max_p = max((len(p) for p in p_by_dp), default=0)
            if valid_mixed and max_v > 0 and max_p > 0:
                for mtier, vb, pb, pw in self._captured_mixed_specs:
                    if (
                        max_seq_len_bound <= mtier
                        and max_v <= vb
                        and max_p <= pb
                        and max_p_len <= pw
                    ):
                        graph = self.mixed_graphs_by_spec[(mtier, vb, pb, pw)]
                        is_mixed_graph = True
                        mixed_v_bucket = vb
                        mixed_p_bucket = pb
                        mixed_p_width = pw
                        mixed_v_by_dp = v_by_dp
                        mixed_p_by_dp = p_by_dp
                        graph_seqs = vb + pb
                        bucket = vb * verify_width + pb * pw
                        mixed_out_stride = vb * verify_width + pb
                        obs_key = f"graph:mixed:t{mtier}:v{vb}:p{pb}:w{pw}"
                        break
        if (
            graph is None
            and not need_stochastic
            and not is_decode_only
            and not self._has_cpu_engram
            and num_seqs > 0
            and bool(self._captured_prefill_specs)
        ):
            # Sample-only prefill graphs emit 1 row per sequence (each sequence's last row).
            # Fail closed to eager if any sequence requests non-last or multiple sample rows.
            last_rows_set = {int(q_start_np[gi + 1]) - 1 for gi in range(num_seqs)}
            can_prefill_sample_only = all(int(r) in last_rows_set for r in sample_rows_np)
            if can_prefill_sample_only:
                max_qlen = int(q_lens.max())
                max_pf_samp = int(self._mixed_p_sample_npu.shape[0])
                for ptier, pb, pw in self._captured_prefill_specs:
                    if (
                        max_seq_len_bound <= ptier
                        and dp_seqs <= pb
                        and pb <= max_pf_samp
                        and max_qlen <= pw
                    ):
                        graph_seqs = pb
                        bucket = pb * pw
                        verify_width = pw
                        graph = self.prefill_graphs_by_spec[(ptier, pb, pw)]
                        is_prefill_graph = True
                        is_ragged_verify_local = local_num_seqs > 0 and not bool(
                            np.all(loc_q_lens == pw)
                        )
                        obs_key = f"graph:prefill:t{ptier}:b{pb}:w{pw}"
                        break
        if not obs_key:
            if is_decode_only:
                mode_tag = "decode"
            elif is_spec_step:
                if use_verify_graph:
                    mode_tag = "verify"
                elif num_seqs > 1 and bool(np.any(q_lens <= verify_width)):
                    mode_tag = "mixed"
                else:
                    mode_tag = "prefill"
            else:
                mode_tag = "prefill"
            obs_key = f"eager:{mode_tag}"

        pad_rows = bucket if graph is not None else dp_rows
        pad_seqs = graph_seqs if graph is not None else dp_seqs
        if is_mixed_graph:
            v_rows_m = mixed_v_bucket * verify_width
            loc_v = mixed_v_by_dp[self.dp_rank]
            loc_p = mixed_p_by_dp[self.dp_rank]
            gi_to_loc_si = {gi: li for li, gi in enumerate(local_seq_idxs)}
            gi_to_new_si: dict[int, int] = {}
            gi_to_row_base: dict[int, int] = {}
            for vi, gi in enumerate(loc_v):
                gi_to_new_si[gi] = vi
                gi_to_row_base[gi] = vi * verify_width
            for pi, gi in enumerate(loc_p):
                gi_to_new_si[gi] = mixed_v_bucket + pi
                gi_to_row_base[gi] = v_rows_m + pi * mixed_p_width
            if local_rows > 0:
                pad_map_np = np.empty(local_rows, dtype=np.int64)
                new_rs_np = np.empty(local_rows, dtype=np.int64)
                cur_lr = 0
                for gi in local_seq_idxs:
                    ql = int(q_lens[gi])
                    rbase = gi_to_row_base[gi]
                    nsi = gi_to_new_si[gi]
                    pad_map_np[cur_lr : cur_lr + ql] = rbase + np.arange(ql, dtype=np.int64)
                    new_rs_np[cur_lr : cur_lr + ql] = nsi
                    cur_lr += ql
                h2d_pm = self._h2d_sample_idx_cpu[parity][:local_rows]
                h2d_pm.copy_(torch.from_numpy(pad_map_np))
                ragged_pad_idx_t = self._sample_idx_npu[:local_rows]
                ragged_pad_idx_t.copy_(h2d_pm, non_blocking=True)
                h2d_nrs = self._h2d_row_seq_cpu[parity][:local_rows]
                h2d_nrs.copy_(torch.from_numpy(new_rs_np))
                p_tok = self.token_ids_npu[:local_rows].clone()
                p_pos = self.positions_npu[:local_rows].clone()
                p_rr = self.row_rel_pos_npu[:local_rows].clone()
                p_rc = self.row_comp_slots_npu[:local_rows].clone()
                p_sw = self.swa_write_slots_npu[:local_rows].clone()
                p_mw = self.mla_write_pages_npu[:local_rows].clone()
                self.token_ids_npu[:pad_rows].zero_()
                self.positions_npu[:pad_rows].zero_()
                self.row_seq_ids_npu[:pad_rows].zero_()
                self.row_rel_pos_npu[:pad_rows].zero_()
                self.row_comp_slots_npu[:pad_rows].zero_()
                self.swa_write_slots_npu[:pad_rows].zero_()
                self.mla_write_pages_npu[:pad_rows].zero_()
                self.token_ids_npu.index_copy_(0, ragged_pad_idx_t, p_tok)
                self.positions_npu.index_copy_(0, ragged_pad_idx_t, p_pos)
                self.row_seq_ids_npu.index_copy_(
                    0, ragged_pad_idx_t, h2d_nrs.to(self.device, non_blocking=True)
                )
                self.row_rel_pos_npu.index_copy_(0, ragged_pad_idx_t, p_rr)
                self.row_comp_slots_npu.index_copy_(0, ragged_pad_idx_t, p_rc)
                self.swa_write_slots_npu.index_copy_(0, ragged_pad_idx_t, p_sw)
                self.mla_write_pages_npu.index_copy_(0, ragged_pad_idx_t, p_mw)
            else:
                self.token_ids_npu[:pad_rows].zero_()
                self.positions_npu[:pad_rows].zero_()
                self.row_seq_ids_npu[:pad_rows].zero_()
                self.row_rel_pos_npu[:pad_rows].zero_()
                self.row_comp_slots_npu[:pad_rows].zero_()
                self.swa_write_slots_npu[:pad_rows].zero_()
                self.mla_write_pages_npu[:pad_rows].zero_()
            # Remap block tables to `[0..vb-1]` (verify) and `[vb..vb+pb-1]` (prefill)
            if local_num_seqs > 0:
                old_swa = self.swa_bt_npu[:local_num_seqs].clone()
                old_mla = self.mla_bt_npu[:local_num_seqs].clone()
                self.swa_bt_npu[:pad_seqs].zero_()
                self.mla_bt_npu[:pad_seqs].zero_()
                for gi, nsi in gi_to_new_si.items():
                    osi = gi_to_loc_si[gi]
                    self.swa_bt_npu[nsi].copy_(old_swa[osi])
                    self.mla_bt_npu[nsi].copy_(old_mla[osi])
            else:
                self.swa_bt_npu[:pad_seqs].zero_()
                self.mla_bt_npu[:pad_seqs].zero_()
            p_samp_np = np.array(
                [
                    v_rows_m + pi * mixed_p_width + (int(q_lens[loc_p[pi]]) - 1)
                    if pi < len(loc_p)
                    else v_rows_m + pi * mixed_p_width
                    for pi in range(mixed_p_bucket)
                ],
                dtype=np.int64,
            )
            self._mixed_p_sample_cpu[parity][:mixed_p_bucket].copy_(torch.from_numpy(p_samp_np))
            self._mixed_p_sample_npu[:mixed_p_bucket].copy_(
                self._mixed_p_sample_cpu[parity][:mixed_p_bucket], non_blocking=True
            )
        elif (is_verify_graph or is_prefill_graph) and is_ragged_verify_local:
            pad_map_np = (loc_row_seq_ids * verify_width + loc_row_rel_pos).astype(np.int64)
            h2d_pm = self._h2d_sample_idx_cpu[parity][:local_rows]
            h2d_pm.copy_(torch.from_numpy(pad_map_np))
            ragged_pad_idx_t = self._sample_idx_npu[:local_rows]
            ragged_pad_idx_t.copy_(h2d_pm, non_blocking=True)
            p_tok = self.token_ids_npu[:local_rows].clone()
            p_pos = self.positions_npu[:local_rows].clone()
            p_rs = self.row_seq_ids_npu[:local_rows].clone()
            p_rr = self.row_rel_pos_npu[:local_rows].clone()
            p_rc = self.row_comp_slots_npu[:local_rows].clone()
            p_sw = self.swa_write_slots_npu[:local_rows].clone()
            p_mw = self.mla_write_pages_npu[:local_rows].clone()
            self.token_ids_npu[:pad_rows].zero_()
            self.positions_npu[:pad_rows].zero_()
            self.row_seq_ids_npu[:pad_rows].zero_()
            self.row_rel_pos_npu[:pad_rows].zero_()
            self.row_comp_slots_npu[:pad_rows].zero_()
            self.swa_write_slots_npu[:pad_rows].zero_()
            self.mla_write_pages_npu[:pad_rows].zero_()
            self.token_ids_npu.index_copy_(0, ragged_pad_idx_t, p_tok)
            self.positions_npu.index_copy_(0, ragged_pad_idx_t, p_pos)
            self.row_seq_ids_npu.index_copy_(0, ragged_pad_idx_t, p_rs)
            self.row_rel_pos_npu.index_copy_(0, ragged_pad_idx_t, p_rr)
            self.row_comp_slots_npu.index_copy_(0, ragged_pad_idx_t, p_rc)
            self.swa_write_slots_npu.index_copy_(0, ragged_pad_idx_t, p_sw)
            self.mla_write_pages_npu.index_copy_(0, ragged_pad_idx_t, p_mw)
        elif pad_rows > local_rows:
            self.token_ids_npu[local_rows:pad_rows].zero_()
            self.positions_npu[local_rows:pad_rows].zero_()
            self.row_seq_ids_npu[local_rows:pad_rows].zero_()
            self.row_rel_pos_npu[local_rows:pad_rows].zero_()
            self.row_comp_slots_npu[local_rows:pad_rows].zero_()
            self.swa_write_slots_npu[local_rows:pad_rows].zero_()
            self.mla_write_pages_npu[local_rows:pad_rows].zero_()
        if not is_mixed_graph and pad_seqs > local_num_seqs:
            self.swa_bt_npu[local_num_seqs:pad_seqs].zero_()
            self.mla_bt_npu[local_num_seqs:pad_seqs].zero_()
            self.lookback_npu[local_num_seqs:pad_seqs].fill_(-1)

        if is_prefill_graph:
            p_samp_np = np.array(
                [
                    li * verify_width + (int(loc_q_lens[li]) - 1)
                    if li < local_num_seqs
                    else li * verify_width
                    for li in range(graph_seqs)
                ],
                dtype=np.int64,
            )
            self._mixed_p_sample_cpu[parity][:graph_seqs].copy_(torch.from_numpy(p_samp_np))
            self._mixed_p_sample_npu[:graph_seqs].copy_(
                self._mixed_p_sample_cpu[parity][:graph_seqs], non_blocking=True
            )

        if is_mixed_graph:
            self._stage_mega_active_mask(
                pad_rows=pad_rows,
                parity=parity,
                active_rows=0 if local_rows == 0 else None,
                active_indices=pad_map_np if local_rows > 0 else None,
            )
        elif (is_verify_graph or is_prefill_graph) and is_ragged_verify_local:
            self._stage_mega_active_mask(
                pad_rows=pad_rows, parity=parity, active_indices=pad_map_np
            )
        else:
            self._stage_mega_active_mask(pad_rows=pad_rows, parity=parity, active_rows=local_rows)

        if graph is not None:
            if self.flash_offload is not None:
                self.flash_offload.wait_h2d_on_compute_stream()
            graph.replay()
            self._npugraph_in_flight = True
            graph_out_stride = (
                mixed_out_stride if is_mixed_graph else (graph_seqs if is_prefill_graph else bucket)
            )
            if (
                need_stochastic
                and not is_verify_graph
                and not is_prefill_graph
                and not is_mixed_graph
            ):
                self._drain_in_flight_npugraph()
                self._sample_dp2_stochastic_post_logits(
                    plan=plan,
                    logits=self.logits_buf,
                    num_sample=num_sample,
                    local_num_sample=local_num_sample,
                    dp_stride=graph_out_stride,
                    parity=parity,
                    loc_sample_plan_idxs=loc_sample_plan_idxs,
                    loc_sample_slots_list=loc_sample_slots_list,
                    use_penalty=use_penalty,
                    use_logit_mask=use_logit_mask,
                )
            elif parity != 0:
                if (
                    local_num_sample > 0
                    and not is_spec_step
                    and not is_verify_graph
                    and not is_prefill_graph
                    and not is_mixed_graph
                ):
                    self.dp_out_tokens_local[parity][:local_num_sample].copy_(
                        self.dp_out_tokens_local[0][:local_num_sample]
                    )
                self.out_tokens_npu[parity][: self.dp_size * graph_out_stride].copy_(
                    self.out_tokens_npu[0][: self.dp_size * graph_out_stride]
                )
                self.out_logprobs_npu[parity][: self.dp_size * graph_out_stride].copy_(
                    self.out_logprobs_npu[0][: self.dp_size * graph_out_stride]
                )
            dp_stride = graph_out_stride
        else:
            self._drain_in_flight_npugraph()
            uniform_w = (
                int(q_lens[0])
                if (
                    is_spec_step
                    and num_seqs > 0
                    and 1 <= int(q_lens[0]) <= 16
                    and bool(np.all(q_lens == q_lens[0]))
                    and len({len(s) for s in dp_seqs_by_rank}) == 1
                )
                else (1 if (is_decode_only and total_tokens == num_seqs) else 0)
            )
            qsl_local: np.ndarray | None = None
            pos_local: np.ndarray | None = None
            if uniform_w == 0:
                qsl_local = np.full(dp_seqs + 1, local_rows, dtype=np.int64)
                if local_num_seqs > 0:
                    qsl_local[: local_num_seqs + 1] = loc_q_start
                else:
                    qsl_local[0] = 0
                pos_local = loc_pos if local_num_seqs > 0 else np.zeros(0, dtype=np.int32)
            final_h = self._forward_backbone(
                rows=dp_rows,
                num_seqs=dp_seqs,
                max_seq_len_bound=max_seq_len_bound,
                uniform_width=uniform_w,
                qsl_np=qsl_local,
                pos_np=pos_local,
                allow_flash_on_demand=(self.flash_offload is not None),
            )
            s_rows_pad = np.zeros(dp_sample_rows, dtype=np.int64)
            if local_num_sample > 0:
                s_rows_pad[:local_num_sample] = loc_sample_rows_list
            h2d_sidx = self._h2d_sample_idx_cpu[parity][:dp_sample_rows]
            h2d_sidx.copy_(torch.from_numpy(s_rows_pad))
            sample_idx = self._sample_idx_npu[:dp_sample_rows]
            sample_idx.copy_(h2d_sidx, non_blocking=True)
            sample_h = final_h.index_select(0, sample_idx)
            logits = self._compute_lm_head(sample_h, out=self.logits_buf[:dp_sample_rows])
            if need_stochastic:
                self._sample_dp2_stochastic_post_logits(
                    plan=plan,
                    logits=logits,
                    num_sample=num_sample,
                    local_num_sample=local_num_sample,
                    dp_stride=dp_sample_rows,
                    parity=parity,
                    loc_sample_plan_idxs=loc_sample_plan_idxs,
                    loc_sample_slots_list=loc_sample_slots_list,
                    use_penalty=use_penalty,
                    use_logit_mask=use_logit_mask,
                )
            else:
                self.tp_comm.top2_argmax(
                    logits,
                    vocab_per_rank=self.vocab_per_rank,
                    out_tokens=self.dp_out_tokens_local[parity],
                    out_logprobs=self.dp_out_logprobs_local[parity],
                    out_packed=self.dp_out_packed_local[parity],
                )
                self._dp_allgather_top2(dp_sample_rows, parity)
            dp_stride = dp_sample_rows

        if self.flash_offload is not None:
            self._flash_has_prev_hits = local_num_seqs > 0 and max_seq_len_bound > self.index_topk
            if flash_completed_dp:
                self.flash_offload.rolling_writeback_completed_pages(flash_completed_dp)
        # Commit local sampled tokens & lookback into device-resident slot state
        if local_num_sample > 0 and not is_spec_step:
            h2d_ss = self._h2d_samp_slots_cpu[parity][:local_num_sample]
            h2d_ss.copy_(torch.from_numpy(np.asarray(loc_sample_slots_list, dtype=np.int64)))
            samp_slots_t = self._samp_slots_npu[:local_num_sample]
            samp_slots_t.copy_(h2d_ss, non_blocking=True)
            if is_verify_graph or is_prefill_graph:
                samp_pad_np = np.asarray(
                    [
                        int(loc_row_seq_ids[lr])
                        if is_prefill_graph
                        else int(loc_row_seq_ids[lr]) * verify_width + int(loc_row_rel_pos[lr])
                        for lr in loc_sample_rows_list
                    ],
                    dtype=np.int64,
                )
                h2d_sp = self._h2d_sample_idx_cpu[parity][:local_num_sample]
                h2d_sp.copy_(torch.from_numpy(samp_pad_np))
                sp_idx = self._sample_idx_npu[:local_num_sample]
                sp_idx.copy_(h2d_sp, non_blocking=True)
                samp_toks = self.dp_out_tokens_local[0].index_select(0, sp_idx)[:, 0]
            else:
                samp_toks = self.dp_out_tokens_local[parity][:local_num_sample, 0]
            self.slot_last_tok_npu.index_copy_(0, samp_slots_t, samp_toks)
        if local_num_seqs > 0 and not is_spec_step:
            if is_decode_only and total_tokens == num_seqs:
                s_idx = self.slots_npu[:local_num_seqs]
                self.next_lb_npu[:local_num_seqs, 0:2].copy_(
                    self.lookback_npu[:local_num_seqs, 1:3]
                )
                self.next_lb_npu[:local_num_seqs, 2].copy_(self.token_ids_npu[:local_num_seqs])
                self.slot_lb_npu.index_copy_(0, s_idx, self.next_lb_npu[:local_num_seqs])
            elif self.has_engram:
                h2d_slb = self._h2d_slot_lb_cpu[parity]
                h2d_slb.copy_(torch.from_numpy(self._slot_lb_cpu))
                self.slot_lb_npu.copy_(h2d_slb, non_blocking=True)

        dp_out_indices: list[tuple[int, int]] = []
        if is_mixed_graph:
            v_rows_m = mixed_v_bucket * verify_width
            v_pos_by_dp = [{gi: vi for vi, gi in enumerate(vs)} for vs in mixed_v_by_dp]
            p_pos_by_dp = [{gi: pi for pi, gi in enumerate(ps)} for ps in mixed_p_by_dp]
            row_to_gi = np.repeat(np.arange(num_seqs, dtype=np.intp), q_lens)
            for gr in sample_rows_np:
                gr_i = int(gr)
                gi = int(row_to_gi[gr_i])
                rel = gr_i - int(q_start_np[gi])
                si = int(slot_np[gr_i])
                d = si % self.dp_size
                if gi in v_pos_by_dp[d]:
                    dp_out_indices.append(
                        (si, d * dp_stride + v_pos_by_dp[d][gi] * verify_width + rel)
                    )
                else:
                    dp_out_indices.append((si, d * dp_stride + v_rows_m + p_pos_by_dp[d][gi]))
        elif is_prefill_graph:
            pos_by_dp = [{gi: li for li, gi in enumerate(seqs)} for seqs in dp_seqs_by_rank]
            row_to_gi = np.repeat(np.arange(num_seqs, dtype=np.intp), q_lens)
            for gr in sample_rows_np:
                gr_i = int(gr)
                gi = int(row_to_gi[gr_i])
                si = int(slot_np[gr_i])
                d = si % self.dp_size
                dp_out_indices.append((si, d * dp_stride + pos_by_dp[d][gi]))
        elif is_verify_graph:
            pos_by_dp = [{gi: li for li, gi in enumerate(seqs)} for seqs in dp_seqs_by_rank]
            row_to_gi = np.repeat(np.arange(num_seqs, dtype=np.intp), q_lens)
            for gr in sample_rows_np:
                gr_i = int(gr)
                gi = int(row_to_gi[gr_i])
                rel = gr_i - int(q_start_np[gi])
                si = int(slot_np[gr_i])
                d = si % self.dp_size
                dp_out_indices.append((si, d * dp_stride + pos_by_dp[d][gi] * verify_width + rel))
        else:
            counts_by_dp = [0] * self.dp_size
            for s in sample_slots_np:
                si = int(s)
                d = si % self.dp_size
                dp_out_indices.append((si, d * dp_stride + counts_by_dp[d]))
                counts_by_dp[d] += 1

        n_copy = self.dp_size * dp_stride
        if (self.is_result_rank or is_spec_step) and num_sample > 0:
            self.out_io_cpu_tokens[parity][:n_copy].copy_(
                self.out_tokens_npu[parity][:n_copy], non_blocking=True
            )
            self.out_io_cpu_logprobs[parity][:n_copy].copy_(
                self.out_logprobs_npu[parity][:n_copy], non_blocking=True
            )
        self.end_events[parity].record()
        self._prev_launched_parity = parity
        self._prev_sample_slots = [int(s) for s in sample_slots_np[:num_sample]]

        spec_ctx = (
            _AscendSpecVerifyContext(
                num_sample=num_sample,
                sample_rows_np=sample_rows_np.copy(),
                slot_np=slot_np.copy(),
                tok_np=tok_np.copy(),
                pos_np=pos_np.copy(),
                q_start_np=q_start_np.copy(),
                pt_np=pt_np.copy(),
                main_x_out=None,
            )
            if is_spec_step and num_sample > 0
            else None
        )
        return _AscendLaunchedStep(
            parity=parity,
            num_out=n_copy if num_sample > 0 else 0,
            sample_slots_out=self._prev_sample_slots,
            dp_out_indices=dp_out_indices,
            spec_ctx=spec_ctx,
            obs_key=obs_key,
        )

    def _record_obs(
        self,
        obs_key: str,
        exec_us: int,
        *,
        verified: list[Any] | None = None,
    ) -> None:
        if self._obs_path is None:
            return
        self._obs_steps += 1
        key = obs_key or "unknown"
        self._obs_counts[key] = self._obs_counts.get(key, 0) + 1
        self._obs_us_sum[key] = self._obs_us_sum.get(key, 0) + exec_us
        if verified is not None:
            self._obs_spec_verify_steps += 1
            for item in verified:
                n_drafted = max(0, len(item.rows) - 1)
                if n_drafted > 0:
                    n_emitted = len(item.accepted_tokens)
                    self._obs_spec_accepted_tokens += max(0, n_emitted - 1)
                    self._obs_spec_draft_tokens += n_drafted
        if (self._obs_steps & 31) == 0:
            self._flush_obs()

    def _flush_obs(self) -> None:
        if self._obs_path is None:
            return
        payload = {
            "steps": self._obs_steps,
            "tiers": list(self.decode_graph_tiers),
            "buckets": list(getattr(self, "_captured_buckets", ())),
            "verify_buckets": list(getattr(self, "_captured_verify_buckets", ())),
            "num_spec_tokens": self.num_spec_tokens,
            "counts": dict(sorted(self._obs_counts.items())),
            "mean_us": {
                k: round(self._obs_us_sum[k] / c, 1)
                for k, c in sorted(self._obs_counts.items())
                if c > 0
            },
            "spec_verify_steps": self._obs_spec_verify_steps,
            "spec_draft_tokens": self._obs_spec_draft_tokens,
            "spec_accepted_tokens": self._obs_spec_accepted_tokens,
            "spec_alpha": (
                round(self._obs_spec_accepted_tokens / self._obs_spec_draft_tokens, 4)
                if self._obs_spec_draft_tokens > 0
                else 0.0
            ),
        }
        if self.flash_offload is not None:
            payload["flash_offload"] = {
                "hot_hbm_pages": self.flash_offload.hot_hbm_pages,
                "num_logical_pages": self.flash_offload.num_logical_pages,
                "bytes_per_page": self.flash_offload.bytes_per_page,
                "hot_hits": self.flash_offload.hot_hits,
                "cold_reloads_h2d": self.flash_offload.cold_reloads_h2d,
                "eager_on_demand_reloads_h2d": self.flash_offload.eager_on_demand_reloads_h2d,
                "rolling_backs_d2h": self.flash_offload.rolling_backs_d2h,
                "clean_evictions": self.flash_offload.clean_evictions,
                "dirty_evictions_d2h": self.flash_offload.dirty_evictions_d2h,
            }
        tmp = self._obs_path.with_suffix(self._obs_path.suffix + ".tmp")
        self._obs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self._obs_path)

    def finish(self, launched: _AscendLaunchedStep) -> tuple[list[SeqResult], int]:
        p = launched.parity
        self.end_events[p].synchronize()
        exec_us = max(0, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
        if self.dspark_drafter is not None:
            self.dspark_drafter.materialize_pending_d2h()
        if launched.spec_ctx is not None:
            ctx = launched.spec_ctx
            if launched.dp_out_indices is not None:
                flat_idxs = np.fromiter(
                    (fi for _, fi in launched.dp_out_indices),
                    dtype=np.intp,
                    count=ctx.num_sample,
                )
                pred_np = self.out_io_cpu_tokens[p][flat_idxs, 0].numpy()
                lp_np = self.out_io_cpu_logprobs[p][flat_idxs, 0].numpy()
            else:
                pred_np = self.out_io_cpu_tokens[p][: ctx.num_sample, 0].numpy()
                lp_np = self.out_io_cpu_logprobs[p][: ctx.num_sample, 0].numpy()
            tok_resolved = (
                self.dspark_drafter.resolve_host_tokens(ctx.tok_np, ctx.slot_np, ctx.q_start_np)
                if self.dspark_drafter is not None
                else ctx.tok_np
            )
            verified = verify_batch(
                predictions=pred_np,
                logprob_bits=lp_np,
                token_ids=tok_resolved,
                sample_rows=ctx.sample_rows_np,
                query_start_loc=ctx.q_start_np,
                req_slot_ids=ctx.slot_np,
            )
            self._record_obs(launched.obs_key, exec_us, verified=verified)
            drafts: dict[int, list[int]] = {}
            if self.dspark_drafter is not None:
                drafts = self.dspark_drafter.draft(
                    verified,
                    main_x_out=ctx.main_x_out,
                    positions_np=ctx.pos_np,
                    req_slot_ids_np=ctx.slot_np,
                    query_start_loc_np=ctx.q_start_np,
                    page_table_np=ctx.pt_np,
                )
            results = seq_results(verified, drafts) if self.is_result_rank else []
            return results, exec_us
        self._record_obs(launched.obs_key, exec_us)
        if not self.is_result_rank or launched.num_out == 0:
            return [], exec_us

        toks = self.out_io_cpu_tokens[p][: launched.num_out].tolist()
        lps = self.out_io_cpu_logprobs[p][: launched.num_out].tolist()
        results: list[SeqResult] = []
        if launched.dp_out_indices is not None:
            for slot_id, flat_idx in launched.dp_out_indices:
                results.append(
                    SeqResult(
                        req_slot=slot_id,
                        accepted_token=int(toks[flat_idx][0]),
                        accepted_logprob_bits=int(lps[flat_idx][0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks[flat_idx][1]),
                        runner_up_logprob_bits=int(lps[flat_idx][1]) & 0xFFFF_FFFF,
                    )
                )
        else:
            for i, slot_id in enumerate(launched.sample_slots_out):
                results.append(
                    SeqResult(
                        req_slot=slot_id,
                        accepted_token=int(toks[i][0]),
                        accepted_logprob_bits=int(lps[i][0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks[i][1]),
                        runner_up_logprob_bits=int(lps[i][1]) & 0xFFFF_FFFF,
                    )
                )
        return results, exec_us

    def _sync_kv_pages_across_dp(self, phys_pages: list[int]) -> None:
        """Replicate `phys_pages` across `dp_group` via bit-exact `int32` HCCL `SUM`."""
        if (
            not phys_pages
            or self._dp_page_valid_mask is None
            or self._dp_kv_sync_i32 is None
            or self.dp_group is None
        ):
            return
        sync_u8 = self._dp_kv_sync_i32.view(torch.uint8)
        all_dp_mask = (1 << self.dp_size) - 1
        drained_for_sync = False
        for phys_p in phys_pages:
            mask = int(self._dp_page_valid_mask[phys_p])
            if mask == 0 or mask == all_dp_mask:
                continue
            if not drained_for_sync:
                self._drain_in_flight_npugraph()
                drained_for_sync = True
            owner_dp = 0
            for d in range(self.dp_size):
                if (mask >> d) & 1:
                    owner_dp = d
                    break
            if self.dp_rank == owner_dp:
                off = 0
                for fv in self._dp_kv_flat_views:
                    bpb = int(fv.shape[1])
                    sync_u8[off : off + bpb].copy_(fv[phys_p])
                    off += bpb
                if off < int(sync_u8.shape[0]):
                    sync_u8[off:].zero_()
            else:
                self._dp_kv_sync_i32.zero_()
            dist.all_reduce(self._dp_kv_sync_i32, op=dist.ReduceOp.SUM, group=self.dp_group)
            if self.dp_rank != owner_dp:
                off = 0
                for fv in self._dp_kv_flat_views:
                    bpb = int(fv.shape[1])
                    fv[phys_p].copy_(sync_u8[off : off + bpb])
                    off += bpb
            self._dp_page_valid_mask[phys_p] = all_dp_mask

    def _track_dp2_kv_pages(
        self,
        seq_slots_np: np.ndarray,
        q_start_np: np.ndarray,
        pos_np: np.ndarray,
        pt_np: np.ndarray,
        num_seqs: int,
    ) -> None:
        """Sync any cross-DP prefix-cache hit pages before launch & update writer ownership."""
        mask_arr = self._dp_page_valid_mask
        if mask_arr is None:
            return
        need_sync: list[int] = []
        seen_sync: set[int] = set()
        for gi in range(num_seqs):
            sb = int(q_start_np[gi])
            se = int(q_start_np[gi + 1])
            if se <= sb:
                continue
            slot = int(seq_slots_np[gi])
            reader_bit = 1 << (slot % self.dp_size)
            seq_p_min = int(pos_np[sb])
            prior_blocks = min(self.bt_width, (seq_p_min + 127) // 128)
            for b in range(prior_blocks):
                phys_p = int(pt_np[slot, b]) + 1
                if 0 < phys_p < self.total_128_blocks:
                    m = int(mask_arr[phys_p])
                    if m != 0 and (m & reader_bit) == 0 and phys_p not in seen_sync:
                        seen_sync.add(phys_p)
                        need_sync.append(phys_p)
        if need_sync:
            self._sync_kv_pages_across_dp(need_sync)
        for gi in range(num_seqs):
            sb = int(q_start_np[gi])
            se = int(q_start_np[gi + 1])
            if se <= sb:
                continue
            slot = int(seq_slots_np[gi])
            writer_bit = 1 << (slot % self.dp_size)
            b_lo = max(0, int(pos_np[sb]) // 128)
            b_hi = min(self.bt_width - 1, int(pos_np[se - 1]) // 128)
            for b in range(b_lo, b_hi + 1):
                phys_p = int(pt_np[slot, b]) + 1
                if 0 < phys_p < self.total_128_blocks:
                    mask_arr[phys_p] = writer_bit

    @torch.inference_mode()
    def execute_kv_transfer(self, plan: StepPlanView, header: StepHeader) -> int:
        if self.dram_kv_tier is None:
            raise RuntimeError(
                "Received StepOpcode::KvTransfer but HostDramKvTier is disabled "
                "(set --dram-kv-blocks > 0)"
            )
        count = int(header.num_seqs)
        if count <= 0:
            return 1
        raw_hbm_ids = plan.token_ids(count)
        for i in range(count):
            rid = int(raw_hbm_ids[i])
            if not (0 <= rid < self.num_kv_pages):
                raise ValueError(
                    f"KvTransfer raw hbm_page_id={rid} out of bounds [0, {self.num_kv_pages})"
                )
        phys_hbm_ids = raw_hbm_ids.astype(np.int32) + 1
        dram_ids = plan.positions(count)
        directions = plan.req_slot_ids(count)

        self.start_events[0].record()
        if self._dp_page_valid_mask is not None:
            all_dp_mask = (1 << self.dp_size) - 1
            d2h_sync: list[int] = []
            seen: set[int] = set()
            for i in range(count):
                if int(directions[i]) == KV_TRANSFER_DIR_D2H:
                    p = int(phys_hbm_ids[i])
                    m = int(self._dp_page_valid_mask[p])
                    if m not in (0, all_dp_mask) and p not in seen:
                        seen.add(p)
                        d2h_sync.append(p)
            if d2h_sync:
                self._sync_kv_pages_across_dp(d2h_sync)

        self.dram_kv_tier.execute_transfers(phys_hbm_ids, dram_ids, directions, count)

        if self._dp_page_valid_mask is not None:
            all_dp_mask = (1 << self.dp_size) - 1
            for i in range(count):
                if int(directions[i]) == KV_TRANSFER_DIR_H2D:
                    self._dp_page_valid_mask[int(phys_hbm_ids[i])] = all_dp_mask

        self.end_events[0].record()
        self.end_events[0].synchronize()
        exec_us = max(1, int(self.start_events[0].elapsed_time(self.end_events[0]) * 1000.0))
        self._record_obs("kv_transfer", exec_us)
        return exec_us

    def _stage_flash_offload_step(
        self,
        *,
        active_mla_pt: np.ndarray,
        mla_write_pages: np.ndarray,
        pos_np: np.ndarray,
        q_start_np: np.ndarray,
        num_seqs: int,
    ) -> list[int]:
        """Admit write pages & prefetch prioritized MLA read pages onto `_h2d_stream`."""
        if self.flash_offload is None or num_seqs <= 0 or mla_write_pages.size == 0:
            return []

        write_pages: list[int] = []
        seen_w: set[int] = set()
        completed_pages: list[int] = []
        seen_c: set[int] = set()
        for idx_r in range(mla_write_pages.size):
            lp = int(mla_write_pages[idx_r])
            if 1 <= lp <= self.num_kv_pages:
                if lp not in seen_w:
                    seen_w.add(lp)
                    write_pages.append(lp)
                if (int(pos_np[idx_r]) & 127) == 127 and lp not in seen_c:
                    seen_c.add(lp)
                    completed_pages.append(lp)

        reachable_set: set[int] = set()
        seq_max_b: list[int] = []
        for s_i in range(num_seqs):
            sb = int(q_start_np[s_i])
            se = int(q_start_np[s_i + 1])
            if se <= sb:
                seq_max_b.append(-1)
                continue
            max_b = min(self.bt_width - 1, max(0, int(pos_np[se - 1]) // 128))
            seq_max_b.append(max_b)
            for b in range(max_b + 1):
                lp = int(active_mla_pt[s_i, b])
                if 1 <= lp <= self.num_kv_pages:
                    reachable_set.add(lp)

        read_pages: list[int] = []
        seen_r: set[int] = set(seen_w)

        def _push_read(cand: int) -> None:
            if 1 <= cand <= self.num_kv_pages and cand not in seen_r:
                seen_r.add(cand)
                read_pages.append(cand)

        # Priority 1: Immediate local tail context (`max_b, max_b - 1`) + Attention Sink (`0`)
        for s_i in range(num_seqs):
            max_b = seq_max_b[s_i]
            if max_b < 0:
                continue
            for b in (max_b, max_b - 1, 0):
                if 0 <= b <= max_b:
                    _push_read(int(active_mla_pt[s_i, b]))

        # Priority 2: Previous step's Sparse Indexer pages ranked by descending attention score
        if self._flash_has_prev_hits and self._flash_page_hits_cpu is not None:
            hits_np = self._flash_page_hits_cpu.numpy()
            scores_1_to_n = hits_np[1 : self.num_kv_pages + 1]
            nz_idx = np.flatnonzero(scores_1_to_n > 0.0)
            if nz_idx.size > 0:
                ranked_lps = nz_idx[np.argsort(-scores_1_to_n[nz_idx], kind="stable")] + 1
                for raw_lp in ranked_lps:
                    lp = int(raw_lp)
                    if lp in reachable_set:
                        _push_read(lp)

        # Priority 3: Remaining recent-to-old historical blocks up to Hot Cache capacity
        budget = self.flash_offload.hot_hbm_pages
        if len(seen_r) < budget:
            for s_i in range(num_seqs):
                max_b = seq_max_b[s_i]
                for b in range(max_b - 2, 0, -1):
                    if len(seen_r) >= budget:
                        break
                    _push_read(int(active_mla_pt[s_i, b]))

        self.flash_offload.stage_step_residency(
            active_write_pages=write_pages,
            required_read_pages=read_pages,
        )
        return completed_pages

    def recapture_graphs(self) -> list[str]:
        """Drop and recapture Ascend NPUGraphs in place without reloading model weights."""
        if not self.ascend_cfg.enable_npugraph:
            return []
        torch.npu.synchronize(self.device)
        if dist.is_initialized():
            dist.barrier()
        self.decode_graphs.clear()
        self.decode_graphs_by_tier.clear()
        self.verify_graphs_by_tier.clear()
        self.verify_graphs_high_batch.clear()
        self.prefill_graphs_by_spec.clear()
        self.mixed_graphs_by_spec.clear()
        if self.dspark_drafter is not None:
            self.dspark_drafter.draft_graphs.clear()
            self.dspark_drafter.draft_graphs_high_batch.clear()
        gc.collect()
        torch.npu.empty_cache()
        self._capture_decode_graphs()
        if dist.is_initialized():
            dist.barrier()
        stages: list[str] = []
        if self.decode_graphs or self.decode_graphs_by_tier:
            stages.append("decode")
        if self.verify_graphs_by_tier:
            stages.append("verify")
        if self.dspark_drafter is not None and self.dspark_drafter.draft_graphs:
            stages.append("dspark")
        return stages

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._flush_obs()
        if self.flash_offload is not None:
            self.flash_offload.close()
        if self.dram_kv_tier is not None:
            self.dram_kv_tier.close()
        self.comm.close(abort=abort)
        self.decode_graphs.clear()
