# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native zero-vLLM SM120 (`RTX 6000D`, CC 12.0) step runner for DeepSeek-V4.1-Flash.

Implements the complete 40-layer DeepSeek-V4.1-Flash backbone directly over
standalone `flashinfer` (`mm_mxfp8` / `b12x.moe.fused_moe`), native SM120 Triton
kernels (`dsv41_native_ops`), `HostMappedShmAllReduce` / `HostMappedShmArgmax`,
`HostDramKvTier` (SWA-decoupled DRAM L2 offload), and pure `torch.cuda.CUDAGraph`
decode buckets — with ZERO `vllm` runtime imports (`requires_vllm=False`):
- Parallel threaded `safetensors` TP=4/8 loading with native MXFP8 (`F8_E4M3` +
  `F8_E8M0`) linear weights and `b12x` MXFP4 (`fp4_e8m0_k32`) routed experts
- Zero-copy UVA pinned-host Engram V2 tables (saves ~25 GiB HBM per GPU)
- Unified BF16 `kv_arena` + `_SwaPagePool` + paged `indexer_k_cache`
- Rollback-free `cr=2` Compressor 8-slot ring + Lightning Indexer + candidate blocks
- Pure `torch.cuda.CUDAGraph` decode buckets (no `BreakableCUDAGraph` / `WorkspaceManager`)
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
import gc
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from xengine_worker import dsv41_pxb as pxb
from xengine_worker.dsv41_capture import (
    plan_long_decode_tiers,
    plan_long_verify_tiers,
    plan_prefill_graph_tiers,
    select_prefill_graph,
    select_tiered_graph,
)
from xengine_worker.dsv41_kv import ArenaCost, available_bytes
from xengine_worker.dsv41_tail import TailKey, prefill_tail_key, reserve_tail
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.ep_placement import (
    EpDispatchLut,
    EpDispatchRemap,
    NodeScopedEpPlan,
    build_ep_dispatch_lut,
    compute_node_scoped_ep_plan,
    remap_dispatch_slots_zero_migration,
)
from evokernels.sm120.dsv41_native_ops import (
    B12xMxfp4MoeExecutor,
    B12xMxfp4MoeWeights,
    Mxfp8LinearWeight,
    Sm120WorkspaceArena,
    all_causal_slots_sm120,
    stable_mm,
    apply_rope_inplace_sm120,
    dsv41_router_topk_sm120,
    engram_gated_residual_sm120,
    engram_lookup_dequant_sm120,
    ep_remap_topk_sm120,
    fused_indexer_k_norm_rope_fp8_store_sm120,
    fused_indexer_q_rope_fp8_scale_sm120,
    fused_qkv_norm_rope_kvstore_swa_sm120,
    indexer_paged_score_fp8_sm120,
    indexer_select_topk_and_candidates_sm120,
    mhc_mixes_sinkhorn_sm120,
    mhc_post_collapse_rmsnorm_sm120,
    mhc_pre_rmsnorm_sm120,
    mxfp8_linear,
    mxfp8_linear_from_quant,
    prepare_b12x_mxfp4_moe_weights,
    prepare_mxfp8_linear_weight,
    quantize_mxfp8_activations,
    rmsnorm_bf16_sm120,
    sparse_attn_sm120_forward,
    stage_local_experts,
    update_prefill_compressor_ring_gpu_sm120,
    swiglu_limit_from_fused_w13_sm120,
)
from evokernels.sm120.shm_allreduce import (
    HostMappedShmAllGather,
    HostMappedShmAllReduce,
    HostMappedShmArgmax,
    HostMappedShmArMhc,
)
from xengine_worker.p2p_probe import P2pTopologyReport, configure_adaptive_p2p_env
from xengine_worker.kv_dram_tier import HostDramKvTier
from xengine_worker.shared_l2 import (
    KV_TRANSFER_DIR_L2_PULL,
    KV_TRANSFER_DIR_L2_PUT,
    SharedL2Config,
    SharedL2KvClient,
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
from xengine_worker.models.deepseek_v41_sm120_dspark import DeepSeekV41Sm120DSparkDrafter
from xengine_worker.models._fp8_scale_utils import (
    slice_fp8_scale_safetensor as _slice_fp8_scale_safetensor,
)
from xengine_worker.multimodal import (
    DeepSeekV41VisionConfig,
    DeepSeekV41VisionTower,
    SlotMultimodalState,
    load_staged_manifest,
    merge_deepseek_multimodal_prefill,
)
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
class _Sm120CompressorWeights:
    compress_ratio: int
    comp_idx: int
    norm_weight: torch.Tensor
    wkv_weight: torch.Tensor
    wgate_weight: torch.Tensor | None
    wkv_gate_bf16: torch.Tensor | None


@dataclass
class _Sm120IndexerWeights:
    owns_k: bool
    kv_src_idx: int
    compress_ratio: int
    is_candidate_source: bool
    uses_candidates: bool
    wq_b: Mxfp8LinearWeight
    weights_proj_bf16: torch.Tensor
    wk_bf16: torch.Tensor | None
    k_norm_weight: torch.Tensor | None


@dataclass
class _Sm120EngramWeights:
    layer_hash_idx: int
    vocab_start_idx: int
    vocab_end_idx: int
    embed_weight_u8: torch.Tensor  # pinned host memory (UVA zero-copy!)
    embed_scale_u8: torch.Tensor  # pinned host memory (UVA zero-copy!)
    qk_prod_f32: torch.Tensor
    wkv: Mxfp8LinearWeight


@dataclass
class _Sm120LayerWeights:
    layer_idx: int
    compress_ratio: int
    kv_src_idx: int
    arena_swa_layer_idx: int
    attn_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    hc_attn_fn_bf16: torch.Tensor
    hc_attn_base_f32: torch.Tensor
    hc_attn_scale_f32: torch.Tensor
    hc_ffn_fn_bf16: torch.Tensor
    hc_ffn_base_f32: torch.Tensor
    hc_ffn_scale_f32: torch.Tensor
    attn_sink_f32: torch.Tensor
    q_norm_weight: torch.Tensor
    kv_norm_weight: torch.Tensor
    wq_a_kv: Mxfp8LinearWeight
    wq_b: Mxfp8LinearWeight
    wo_a_groups: tuple[Mxfp8LinearWeight, ...]
    wo_b: Mxfp8LinearWeight
    compressor: _Sm120CompressorWeights | None
    indexer: _Sm120IndexerWeights | None
    engram: _Sm120EngramWeights | None
    gate_weight_bf16: torch.Tensor
    gate_bias_f32: torch.Tensor
    gate_bias_vl_f32: torch.Tensor | None
    shared_w13: Mxfp8LinearWeight
    shared_w2: Mxfp8LinearWeight
    moe_weights: B12xMxfp4MoeWeights
    top_k: int
    wkv_only: Mxfp8LinearWeight | None = None


@dataclass
class _Sm120FusedSpecRoundContext:
    num_seqs: int
    width: int
    max_ctx: int
    seq_slots_np: np.ndarray
    pos_starts_np: np.ndarray


@dataclass
class _Sm120LaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_spec_step: bool = False
    num_sample: int = 0
    sample_rows_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    tok_np: np.ndarray | None = None
    pos_np: np.ndarray | None = None
    q_start_np: np.ndarray | None = None
    pt_np: np.ndarray | None = None
    main_x_out: torch.Tensor | None = None
    fused_spec_ctx: _Sm120FusedSpecRoundContext | None = None


class DeepSeekV41Sm120StepRunner:
    """Zero-vLLM native SM120 step runner for DeepSeek-V4.1-Flash (`TP=4/8`)."""

    backend_name: str = "sm120"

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
        t0 = time.monotonic()
        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.geometry = bridge.superblock.geometry
        self.world_size = int(self.geometry.world_size)
        if self.world_size not in (4, 8):
            raise ValueError(
                f"DeepSeekV41Sm120StepRunner requires world_size in (4, 8), got {self.world_size}"
            )
        self.pp_size: int = 1
        self.is_first_pp: bool = True
        self.is_last_pp: bool = True
        self.is_result_rank: bool = self.rank == 0
        self._closed: bool = False

        self.runtime_config = (
            WorkerRuntimeConfig.from_env() if runtime_config is None else runtime_config
        )
        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)

        self.p2p_report: P2pTopologyReport = configure_adaptive_p2p_env(
            rank=self.rank,
            world_size=self.world_size,
            device_index=self.rank,
            dist_init_file=dist_init_file,
        )
        if self.p2p_report.pxb_shm_enabled:
            os.environ.setdefault("NCCL_SHM_USE_CUDA_MEMCPY", "1")
            os.environ.setdefault("NCCL_SHM_MEMCPY_MODE", "3")

        # Initialize Gloo exchange group + NCCL collective group (zero vllm.distributed!).
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                init_method=f"file://{dist_init_file}",
                rank=self.rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=600),
            )
        self.nccl_group = dist.group.WORLD
        self.exchange_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=600))
        _warm_nccl = torch.zeros(1024, dtype=torch.bfloat16, device=self.device)
        dist.all_reduce(_warm_nccl, group=self.nccl_group)
        torch.cuda.synchronize(self.device)
        del _warm_nccl

        # Parse `config.json`
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tcfg = raw_cfg.get("text_config", raw_cfg)
        self.vocab_size = int(tcfg["vocab_size"])
        self.vocab_per_rank = self.vocab_size // self.world_size
        self.hidden_size = int(tcfg["hidden_size"])
        torch.backends.cuda.preferred_blas_library("cublaslt")
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, False)
        self.moe_inter_size = int(tcfg["moe_intermediate_size"])
        self.inter_per_rank = self.moe_inter_size // self.world_size
        # SM120 b12x MXFP8 requires full BK128 tiles for the shared down projection.
        self.shared_pad_k = (-self.inter_per_rank) % 128
        self.num_layers = int(tcfg["num_hidden_layers"])
        self.num_heads = int(tcfg["num_attention_heads"])
        self.local_heads = self.num_heads // self.world_size
        self.head_dim = int(tcfg["head_dim"])
        self.rope_dim = int(tcfg["qk_rope_head_dim"])
        self.q_lora_rank = int(tcfg["q_lora_rank"])
        self.o_groups = int(tcfg["o_groups"])
        self.o_local_groups = self.o_groups // self.world_size
        self.o_lora_rank = int(tcfg["o_lora_rank"])
        self.window_size = int(tcfg["sliding_window"])
        self.norm_eps = float(tcfg.get("rms_norm_eps", 1.0e-20))
        self.sm_scale = float(self.head_dim**-0.5)

        self.n_routed_experts = int(tcfg["n_routed_experts"])
        self.num_experts_per_tok = int(tcfg["num_experts_per_tok"])
        self.routed_scaling_factor = float(tcfg.get("routed_scaling_factor", 1.5))
        self.swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))

        # Node-Scoped EP MoE placement (`--ep-placement-scope node`): each GPU stores
        # disjoint full-width (`moe_inter_size = 2304`, zero MXFP4 padding) base experts
        # plus optional redundant hot-expert slots with zero-migration LUT switching.
        self.ep_placement_scope: str = self.runtime_config.ep_placement_scope
        self.ep_extra_slots_per_gpu: int = max(0, int(self.runtime_config.ep_active_extra_replicas))
        self.ep_plan: NodeScopedEpPlan | None = None
        self.ep_remap: EpDispatchRemap | None = None
        self.ep_lut: EpDispatchLut | None = None
        self.ep_replica_counts_gpu: torch.Tensor | None = None
        self.ep_owner_ranks_gpu: torch.Tensor | None = None
        self.ep_local_slots_gpu: torch.Tensor | None = None
        self._ep_max_replicas_cap: int = 1
        if self.ep_placement_scope == "node":
            self.ep_plan = compute_node_scoped_ep_plan(
                num_experts=self.n_routed_experts,
                gpus_per_node=self.world_size,
                extra_slots_per_gpu=self.ep_extra_slots_per_gpu,
            )
            self._ep_max_replicas_cap = max(1, 1 + self.ep_extra_slots_per_gpu)
            self.ep_remap = remap_dispatch_slots_zero_migration(
                self.ep_plan,
                participating_nodes=1,
                active_extra_replicas=self.ep_extra_slots_per_gpu,
            )
            self.ep_lut = build_ep_dispatch_lut(
                self.ep_remap,
                num_experts=self.n_routed_experts,
                max_replicas_cap=self._ep_max_replicas_cap,
            )
            self.ep_replica_counts_gpu = torch.tensor(
                self.ep_lut.replica_counts, dtype=torch.int32, device=self.device
            )
            self.ep_owner_ranks_gpu = torch.tensor(
                self.ep_lut.owner_ranks, dtype=torch.int32, device=self.device
            )
            self.ep_local_slots_gpu = torch.tensor(
                self.ep_lut.local_slots, dtype=torch.int32, device=self.device
            )

        self.kv_source_layers = tuple(int(x) for x in tcfg["kv_source_layer_ids"])
        self.index_source_layers = tuple(int(x) for x in tcfg["index_source_layer_ids"])
        self.index_n_heads = int(tcfg["index_n_heads"])
        self.index_local_heads = self.index_n_heads // self.world_size
        self.index_head_dim = int(tcfg["index_head_dim"])
        self.index_topk = int(tcfg["index_topk"])
        self.index_weight_scale = float((self.index_head_dim**-0.5) * (self.index_n_heads**-0.5))
        self.candidate_source_layer = int(tcfg.get("candidate_source_layer_id", -1))
        self.candidate_topk_blocks = int(tcfg.get("candidate_topk_blocks", 2048))
        self.candidate_block_size = int(tcfg.get("candidate_block_size", 8))
        self.compress_ratios = tuple(int(x) for x in tcfg["compress_ratios"])

        self.hc_mult = int(tcfg.get("hc_mult", 4))
        self.hc_sinkhorn_iters = int(tcfg.get("hc_sinkhorn_iters", 20))
        self.hc_eps = float(tcfg.get("hc_eps", 1.0e-6))

        self.engram_layer_ids = tuple(int(x) for x in tcfg.get("engram_layer_ids", ()))
        self.engram_num_embeddings = tuple(int(x) for x in tcfg.get("engram_num_embeddings", ()))
        self.engram_max_ngram = int(tcfg.get("engram_max_ngram_size", 4))
        self.engram_n_heads = int(tcfg.get("engram_n_heads", 8))
        self.engram_head_dim = int(tcfg.get("engram_head_dim", 256))
        self.engram_pad_id = int(tcfg.get("engram_pad_token_id", 2))
        self.engram_vocab_size = int(tcfg.get("engram_vocab_size", 16000000))
        self.engram_compressed_vocab = int(tcfg.get("engram_compressed_vocab_size", 99092))

        self.spec_method = self.runtime_config.spec_method
        self.num_spec_tokens = int(self.runtime_config.num_spec_tokens)
        self.num_mtp_layers = int(tcfg.get("num_nextn_predict_layers", 0))
        self.dspark_enabled = (
            self.spec_method == "dspark"
            and self.num_spec_tokens > 0
            and self.num_mtp_layers > 0
        )
        self.dspark_noise_token_id = int(tcfg.get("dspark_noise_token_id", 128799))
        self.dspark_target_layers = tuple(
            int(x) for x in tcfg.get("dspark_target_layer_ids", (37, 38, 39))
        )
        self.dspark_markov_rank = int(tcfg.get("dspark_markov_rank", 256))
        self.dspark_n_experts = int(tcfg.get("dspark_n_routed_experts", 128))
        self.dspark_top_k = int(tcfg.get("dspark_num_experts_per_tok", 3))
        self.mtp_layers: list[_Sm120LayerWeights] = []
        self.dspark_main_proj: Mxfp8LinearWeight | None = None
        self.dspark_main_norm_weight: torch.Tensor | None = None
        self.dspark_final_norm_weight: torch.Tensor | None = None
        self.dspark_markov_embed_bf16: torch.Tensor | None = None
        self.dspark_markov_head_bf16_t: torch.Tensor | None = None
        self.dspark_scratch_arena_base: list[int] = []
        self.mtp_moe_executor: B12xMxfp4MoeExecutor | None = None
        self.dspark_drafter: DeepSeekV41Sm120DSparkDrafter | None = None

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.sm120_policy_load_result,
        )

        # Geometry & KV sizing
        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        self.num_kv_pages = int(num_kv_pages)
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            int(self.geometry.max_pages_per_seq) * 128,
        )
        self.bt_width = min(
            int(self.geometry.max_pages_per_seq),
            (self.max_model_len + 127) // 128,
        )
        self.decode_graph_max_seq_len = min(self.max_model_len, 4096)
        self.max_graph_bucket = min(
            self.max_seqs, int(bridge.superblock.max_decode_graph_seqs)
        )
        self.decode_buckets: tuple[int, ...] = tuple(
            b for b in DECODE_GRAPH_BUCKETS if 0 < b <= self.max_graph_bucket
        )
        self.long_decode_tier_specs: tuple[tuple[int, tuple[int, ...]], ...] = (
            plan_long_decode_tiers(
                decode_graph_max_seq_len=self.decode_graph_max_seq_len,
                base_long_max_seq_len=self.runtime_config.dsv41_sm120_graph_max_len,
                max_model_len=self.max_model_len,
                decode_buckets=self.decode_buckets,
                explicit_graph_max_len=self.runtime_config.explicit_dsv41_sm120_graph_max_len,
            )
        )
        self.long_decode_graph_max_seq_len = (
            self.long_decode_tier_specs[-1][0]
            if self.long_decode_tier_specs
            else min(self.max_model_len, self.runtime_config.dsv41_sm120_graph_max_len)
        )

        # SM120 Host-mapped SHM Collectives + Argmax + AllGather
        ar_cap = max(self.max_step_tokens, 512) * max(self.hidden_size, pxb.ENGRAM_HIDDEN)
        self.shm_ar = HostMappedShmAllReduce(
            name=allreduce_name,
            rank=self.rank,
            world_size=self.world_size,
            capacity_elements=ar_cap,
            blocks=allreduce_blocks,
            threads=allreduce_threads,
            exchange_group=self.exchange_group,
            enable_pxb_p2p=self.p2p_report.pxb_shm_enabled,
            pxb_max_elements=ar_cap,
            enable_pxb_bfp=self.runtime_config.shm_pxb_bfp_mode,
        )
        self.shm_max_ar_numel = self.runtime_config.effective_shm_max_ar_numel(
            pxb.default_shm_max_ar_numel(
                pxb_enabled=self.shm_ar.pxb_enabled,
                max_step_tokens=self.max_step_tokens,
                hidden_size=self.hidden_size,
            )
        )
        self.prefill_ar: HostMappedShmAllReduce | None = None
        if self.runtime_config.dsv41_pxb_prefill:
            if not (
                self.world_size == pxb.OWNERS
                and self.hidden_size == pxb.HIDDEN
                and self.shm_ar.blocks == pxb.BASE_BLOCKS
                and self.shm_ar.pxb_enabled
                and self.runtime_config.shm_pxb_bfp_mode == 1
                and self.max_step_tokens >= pxb.MIN_ROWS
            ):
                raise ValueError("PXB prefill requires TP8, H=5120, PXB BFP=1 and 8 base blocks")
            # The pipeline needs independent ring counters for all 56 blocks.
            self.prefill_ar = HostMappedShmAllReduce(
                name=f"{allreduce_name}_prefill",
                rank=self.rank,
                world_size=self.world_size,
                capacity_elements=min(self.max_step_tokens, pxb.MAX_ROWS) * pxb.HIDDEN,
                blocks=pxb.PIPE_BLOCKS,
                threads=self.shm_ar.threads,
                exchange_group=self.exchange_group,
                enable_pxb_p2p=True,
                enable_pxb_bfp=1,
            )
            if not self.prefill_ar.pxb_enabled:
                self.prefill_ar.close(abort=True)
                self.prefill_ar = None
                raise RuntimeError("PXB prefill ring unavailable")
        elif (
            not self.runtime_config.dsv41_stable_prefill
            and self.world_size == pxb.OWNERS
            and self.shm_ar.pxb_enabled
            and self.runtime_config.shm_pxb_bfp_mode == 1
            and self.shm_ar.blocks == pxb.BASE_BLOCKS
            and self.max_step_tokens > pxb.PIPE_MIN_ROWS
            and self.shm_max_ar_numel > pxb.PIPE_MIN_ROWS * self.hidden_size
        ):
            self.prefill_ar = HostMappedShmAllReduce(
                name=f"{allreduce_name}_prefill",
                rank=self.rank,
                world_size=self.world_size,
                capacity_elements=ar_cap,
                blocks=pxb.PIPE_BLOCKS,
                threads=self.shm_ar.threads,
                exchange_group=self.exchange_group,
                enable_pxb_p2p=True,
                pxb_max_elements=ar_cap,
                enable_pxb_bfp=1,
            )
            if not self.prefill_ar.pxb_enabled:
                self.prefill_ar.close(abort=True)
                self.prefill_ar = None
        self.ar_mhc: HostMappedShmArMhc | None = None
        if (
            not self.runtime_config.dsv41_stable_prefill
            and self.world_size == pxb.OWNERS
            and self.hidden_size == pxb.HIDDEN
            and self.shm_ar.pxb_enabled
            and self.runtime_config.shm_pxb_bfp_mode == 1
        ):
            cand_ar_mhc = HostMappedShmArMhc(
                name=f"{allreduce_name}_armhc",
                rank=self.rank,
                world_size=self.world_size,
                exchange_group=self.exchange_group,
            )
            if cand_ar_mhc.pxb_enabled:
                self.ar_mhc = cand_ar_mhc
            else:
                cand_ar_mhc.close(abort=False)
        self.shm_ag = HostMappedShmAllGather(
            name=f"{allreduce_name}_ag",
            rank=self.rank,
            world_size=self.world_size,
            capacity_input_elements=max(self.max_seqs, 64) * self.vocab_per_rank,
            blocks=allreduce_blocks,
            threads=allreduce_threads,
            exchange_group=self.exchange_group,
        )
        self.argmax_channel = HostMappedShmArgmax(
            name=f"{allreduce_name}_argmax",
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            exchange_group=self.exchange_group,
            max_rows_per_step=max(self.max_step_tokens, 256),
        )

        # RoPE tables (`swa` base=10000; `compress` base=160000 YaRN factor=16)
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
        self.swa_cos_sin_gpu = torch.from_numpy(swa_cs_np).to(self.device)
        self.comp_cos_sin_gpu = torch.from_numpy(comp_cs_np).to(self.device)

        # Engram V2 compressed token map & prime tables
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
        self.engram_token_map_gpu = torch.from_numpy(tok_map_np).to(self.device)
        self.engram_mult_gpu = torch.from_numpy(mult_np).to(self.device)
        self.engram_primes_gpu = torch.from_numpy(primes_np).to(self.device)
        self.engram_offsets_gpu = torch.from_numpy(offsets_np).to(self.device)

        self.vision_cfg: DeepSeekV41VisionConfig | None = DeepSeekV41VisionConfig.from_model_dir(
            self.model_dir
        )
        self.image_token_id: int = (
            self.vision_cfg.image_token_id if self.vision_cfg is not None else -1
        )
        if 0 <= self.image_token_id < self.engram_token_map_gpu.shape[0]:
            self.engram_token_map_gpu[self.image_token_id] = -1

        # Load weights directly from safetensors into MXFP8 + b12x MXFP4 + UVA pinned Engram
        self._load_all_weights()

        self.vision_tower: DeepSeekV41VisionTower | None = (
            DeepSeekV41VisionTower.load_from_model_dir(
                self.model_dir,
                self.vision_cfg,
                device=self.device,
                dtype=torch.bfloat16,
            )
            if (self.vision_cfg is not None and not self.runtime_config.disable_vision)
            else None
        )
        self._slot_mm_states: dict[int, SlotMultimodalState] = {}
        self._slot_mm_fresh: set[int] = set()

        self._dspark_scratch_stride = (
            max(self.max_seqs, self.max_graph_bucket, 64) * 8 if self.dspark_enabled and self.mtp_layers else 0
        )
        if not self.runtime_config.kv_budget_fraction:
            self._allocate_kv(self.runtime_config.swa_kv_pages)
        self._allocate_workspaces()

        # Prepare shared b12x MXFP4 MoE executor across all 40 layers
        verify_width = self.num_spec_tokens + 1 if self.num_spec_tokens > 0 else 1
        verify_warm_rows = (
            tuple(b * verify_width for b in self.decode_buckets if b * verify_width <= min(256, self.max_step_tokens))
            if self.spec_method in ("dspark", "ngram") and self.num_spec_tokens > 0
            else ()
        )
        self.all_keys_bound = min(
            self.index_topk,
            self.candidate_topk_blocks * self.candidate_block_size,
            self.decode_graph_max_seq_len,
        )
        self.prefill_graph_tier_specs: tuple[tuple[int, tuple[int, ...]], ...] = (
            ()
            if (
                not self.decode_buckets
                or self.runtime_config.dsv41_stable_prefill
                or self.runtime_config.dsv41_pxb_prefill
            )
            else plan_prefill_graph_tiers(
                max_step_tokens=self.max_step_tokens,
                all_keys_bound=self.all_keys_bound,
                decode_graph_max_seq_len=self.decode_graph_max_seq_len,
                long_decode_tiers=self.long_decode_tier_specs,
                dspark_enabled=self.dspark_enabled,
            )
        )
        prefill_warm_rows = tuple(
            sorted({b for _, bs in self.prefill_graph_tier_specs for b in bs})
        )
        moe_warmup = tuple(
            sorted(
                {
                    *self.decode_buckets,
                    *verify_warm_rows,
                    *prefill_warm_rows,
                    1,
                    2,
                    4,
                    8,
                    12,
                    16,
                    24,
                    32,
                    48,
                    64,
                    128,
                    256,
                    512,
                    min(1024, self.max_step_tokens),
                    min(2048, self.max_step_tokens),
                    min(3072, self.max_step_tokens),
                    self.max_step_tokens,
                }
            )
        )
        self.moe_executor = B12xMxfp4MoeExecutor(
            [lw.moe_weights for lw in self.layers] + self.staged_weights,
            max_tokens=self.max_step_tokens,
            warmup_token_counts=moe_warmup,
            device=self.device,
        )
        if self.dspark_enabled and self.mtp_layers:
            max_draft_rows = min(512, self.max_step_tokens)
            k_d = self.num_spec_tokens
            mtp_warmup = tuple(
                sorted(
                    {
                        b * k_d
                        for b in self.decode_buckets
                        if 0 < b * k_d <= max_draft_rows
                    }
                    | {k_d}
                )
            )
            self.mtp_moe_executor = B12xMxfp4MoeExecutor(
                [ml.moe_weights for ml in self.mtp_layers],
                max_tokens=max_draft_rows,
                warmup_token_counts=mtp_warmup,
                device=self.device,
            )
            self.dspark_drafter = DeepSeekV41Sm120DSparkDrafter(self)

        # Warm up all kernels & capture pure torch.cuda.CUDAGraph decode / verify / draft buckets
        self.tail_graphs: dict[TailKey, torch.cuda.CUDAGraph] = {}
        self.tail_seen: dict[TailKey, int] = {}
        self.tail_budget = self.runtime_config.dsv41_tail_graphs if self.dspark_enabled else 0
        self.tail_recent: deque[TailKey] = deque(maxlen=2 * self.tail_budget)
        if self.tail_budget:
            self.tail_pool = torch.cuda.graph_pool_handle()
            self.tail_stream = torch.cuda.Stream(device=self.device)
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.all_keys_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.long_decode_tiers: list[tuple[int, dict[int, torch.cuda.CUDAGraph]]] = []
        self.long_decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.long_verify_tiers: list[tuple[int, dict[int, torch.cuda.CUDAGraph]]] = []
        self.long_verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graph_main_x: dict[int, torch.Tensor | None] = {}
        self.prefill_graph_tiers: list[tuple[int, dict[int, torch.cuda.CUDAGraph]]] = []
        if self.runtime_config.kv_budget_fraction:
            self._calibrate_kv()
        self._capture_all_graphs()
        self._register_static_audit_routes()
        if self.runtime_config.dsv41_pxb_prefill:
            from xengine_worker.dsv41_layout import copy_layout

            self._layout_copy = copy_layout
            # Warm both alignment specializations before accepting requests.
            for rows in (pxb.MIN_ROWS, pxb.MIN_ROWS + 1):
                src = torch.zeros((rows, pxb.HIDDEN), device=self.device, dtype=torch.bfloat16)
                tmp = torch.empty_like(src)
                copy_layout(src, tmp, pack=True)
                copy_layout(tmp, src, pack=False)
            del src, tmp
        self.exec_auditor.set_stage("serving")

        dist.barrier(group=self.exchange_group)
        if self.rank == 0:
            alloc_gib = torch.cuda.memory_allocated(self.device) / (1024.0**3)
            ep_desc = (
                f"node(slots={self.ep_plan.slots_per_gpu},extra={self.ep_extra_slots_per_gpu},inter={self.moe_inter_size})"
                if self.ep_plan is not None
                else f"group(tp={self.world_size},inter={self.inter_per_rank})"
            )
            prefill_ar_desc = (
                f"owner_pxb{pxb.PIPE_BLOCKS}"
                if (self.prefill_ar is not None and self.runtime_config.dsv41_pxb_prefill)
                else (f"pipe_pxb{pxb.PIPE_BLOCKS}" if self.prefill_ar is not None else "off")
            )
            long_tiers_desc = [
                f"{tl}:{list(tg.keys())}" for tl, tg in self.long_decode_tiers
            ]
            prefill_tiers_desc = [
                f"{tl}:{sorted(tg.keys())}" for tl, tg in self.prefill_graph_tiers
            ]
            print(
                f"[DeepSeekV41Sm120StepRunner] ready (zero-vLLM, requires_vllm=False): "
                f"world_size={self.world_size} max_model_len={self.max_model_len} "
                f"kv_pages={self.num_kv_pages} swa_pages={self.num_swa_pages} "
                f"dram_blocks={self.runtime_config.dram_kv_blocks} "
                f"ep_scope={ep_desc} prefill_ar={prefill_ar_desc} "
                f"ar_mhc={'on' if self.ar_mhc is not None else 'off'} "
                f"shm_max_ar_numel={self.shm_max_ar_numel} dspark={self.dspark_enabled} "
                f"buckets={list(self.decode_graphs.keys())} "
                f"long_tiers={long_tiers_desc} "
                f"prefill_tiers={prefill_tiers_desc} "
                f"verify_buckets={sorted(self.verify_graphs.keys())} "
                f"hbm_alloc={alloc_gib:.2f}GiB init_s={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    def update_ep_active_extra_replicas(
        self, active_extra_replicas: int, *, participating_nodes: int = 1
    ) -> EpDispatchRemap:
        """Update active Node-Scoped EP dispatch LUTs in-place with zero weight migration."""
        if self.ep_plan is None:
            raise RuntimeError("update_ep_active_extra_replicas requires --ep-placement-scope node")
        remap = remap_dispatch_slots_zero_migration(
            self.ep_plan,
            participating_nodes=participating_nodes,
            active_extra_replicas=active_extra_replicas,
        )
        lut = build_ep_dispatch_lut(
            remap,
            num_experts=self.n_routed_experts,
            max_replicas_cap=self._ep_max_replicas_cap,
        )
        assert self.ep_replica_counts_gpu is not None
        assert self.ep_owner_ranks_gpu is not None
        assert self.ep_local_slots_gpu is not None
        self.ep_replica_counts_gpu.copy_(
            torch.tensor(lut.replica_counts, dtype=torch.int32, device=self.device)
        )
        self.ep_owner_ranks_gpu.copy_(
            torch.tensor(lut.owner_ranks, dtype=torch.int32, device=self.device)
        )
        self.ep_local_slots_gpu.copy_(
            torch.tensor(lut.local_slots, dtype=torch.int32, device=self.device)
        )
        self.ep_remap = remap
        self.ep_lut = lut
        return remap

    # -----------------------------------------------------------------------
    # Parallel Safetensors Weight Loading (Zero vLLM)
    # -----------------------------------------------------------------------

    def _load_all_weights(self) -> None:
        from safetensors import safe_open

        t_load = time.monotonic()
        idx_path = self.model_dir / "model.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

        r = self.rank
        vpr = self.vocab_per_rank
        ipr = self.inter_per_rank
        local_q_rows = self.local_heads * self.head_dim
        full_q_dim = self.num_heads * self.head_dim
        full_o_lora_dim = self.o_groups * self.o_lora_rank
        local_o_lora = self.o_local_groups * self.o_lora_rank

        self.staged_weights: list[B12xMxfp4MoeWeights] = []
        self.mapped_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        host_layers = self.runtime_config.dsv41_host_expert_layers
        if host_layers and (self.ep_plan is None or host_layers > self.num_layers):
            raise ValueError("Host expert layers require node EP and cannot exceed model depth")
        if host_layers:
            from evokernels.sm120.shm_allreduce import get_host_mapped_allreduce_extension

            mapped_view = get_host_mapped_allreduce_extension().mapped_expert_view
        use_node_ep = self.ep_plan is not None
        ep_resident = self.ep_plan.resident_experts(r) if self.ep_plan is not None else ()
        local_num_experts = len(ep_resident) if use_node_ep else self.n_routed_experts
        moe_inter_local = self.moe_inter_size if use_node_ep else ipr
        exp_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for lid in range(self.num_layers):
            # Keep block scales resident. Place packed bytes directly in pinned
            # memory during loading, before any per-layer GPU repacking.
            storage = {"device": "cpu", "pin_memory": True} if lid < host_layers else {"device": self.device}
            exp_buffers[lid] = (
                torch.empty((local_num_experts, 2 * moe_inter_local, self.hidden_size // 2), dtype=torch.uint8, **storage),
                torch.empty((local_num_experts, 2 * moe_inter_local, self.hidden_size // 32), dtype=torch.uint8, device=self.device),
                torch.empty((local_num_experts, self.hidden_size, moe_inter_local // 2), dtype=torch.uint8, **storage),
                torch.empty((local_num_experts, self.hidden_size, moe_inter_local // 32), dtype=torch.uint8, device=self.device),
            )
        mtp_exp_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        if self.dspark_enabled:
            for stg in range(self.num_mtp_layers):
                mtp_exp_buffers[stg] = (
                    torch.empty((self.dspark_n_experts, 2 * ipr, self.hidden_size // 2), dtype=torch.uint8, device=self.device),
                    torch.empty((self.dspark_n_experts, 2 * ipr, self.hidden_size // 32), dtype=torch.uint8, device=self.device),
                    torch.empty((self.dspark_n_experts, self.hidden_size, ipr // 2), dtype=torch.uint8, device=self.device),
                    torch.empty((self.dspark_n_experts, self.hidden_size, ipr // 32), dtype=torch.uint8, device=self.device),
                )

        # Preallocate pinned-host Engram shards (UVA zero-copy!)
        engram_host_bufs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for eng_idx, lid in enumerate(self.engram_layer_ids):
            tot_rows = self.engram_num_embeddings[eng_idx]
            part_rows = (tot_rows + self.world_size - 1) // self.world_size
            engram_host_bufs[lid] = (
                torch.zeros((part_rows, 256), dtype=torch.uint8, pin_memory=True),
                torch.zeros((part_rows, 8), dtype=torch.uint8, pin_memory=True),
            )

        tasks_by_shard: dict[str, list[tuple[str, Any]]] = {}

        def _add_task(key: str, spec: Any) -> None:
            tasks_by_shard.setdefault(weight_map[key], []).append((key, spec))

        def _add_opt(key: str, spec: Any) -> None:
            if key in weight_map:
                _add_task(key, spec)

        _add_task("embed.weight", ("full",))
        _add_task("norm.weight", ("full",))
        _add_task("head.weight", ("row_slice", r * vpr, (r + 1) * vpr))

        kv_src_map = {lid: i for i, lid in enumerate(self.kv_source_layers)}
        cr2_comp_idx = 0
        comp_idx_map: dict[int, int] = {}
        for lid in self.kv_source_layers:
            if self.compress_ratios[lid] == 2:
                comp_idx_map[lid] = cr2_comp_idx
                cr2_comp_idx += 1
            else:
                comp_idx_map[lid] = -1

        for lid in range(self.num_layers):
            prefix = f"layers.{lid}"
            _add_task(f"{prefix}.attn_norm.weight", ("full",))
            _add_task(f"{prefix}.ffn_norm.weight", ("full",))
            for sub in ("attn", "ffn"):
                _add_task(f"{prefix}.hc_{sub}_fn", ("full",))
                _add_task(f"{prefix}.hc_{sub}_base", ("full",))
                _add_task(f"{prefix}.hc_{sub}_scale", ("full",))

            _add_task(
                f"{prefix}.attn.attn_sink",
                ("row_slice", r * self.local_heads, (r + 1) * self.local_heads),
            )
            _add_task(f"{prefix}.attn.wq_a.weight", ("full",))
            _add_task(f"{prefix}.attn.wq_a.scale", ("full",))
            _add_task(f"{prefix}.attn.q_norm.weight", ("full",))
            _add_task(
                f"{prefix}.attn.wq_b.weight",
                ("row_slice", r * local_q_rows, (r + 1) * local_q_rows),
            )
            _add_task(
                f"{prefix}.attn.wq_b.scale",
                ("scale_row_slice", r * local_q_rows, (r + 1) * local_q_rows, full_q_dim, self.q_lora_rank),
            )
            _add_task(f"{prefix}.attn.wkv.weight", ("full",))
            _add_task(f"{prefix}.attn.wkv.scale", ("full",))
            _add_task(f"{prefix}.attn.kv_norm.weight", ("full",))
            _add_task(
                f"{prefix}.attn.wo_a.weight",
                ("row_slice", r * local_o_lora, (r + 1) * local_o_lora),
            )
            _add_task(
                f"{prefix}.attn.wo_a.scale",
                ("scale_row_slice", r * local_o_lora, (r + 1) * local_o_lora, full_o_lora_dim, 4096),
            )
            _add_task(
                f"{prefix}.attn.wo_b.weight",
                ("col_slice", r * local_o_lora, (r + 1) * local_o_lora),
            )
            _add_task(
                f"{prefix}.attn.wo_b.scale",
                ("scale_col_slice", r * local_o_lora, (r + 1) * local_o_lora, self.hidden_size, full_o_lora_dim),
            )

            if lid in kv_src_map:
                _add_task(f"{prefix}.attn.compressor.norm.weight", ("full",))
                _add_task(f"{prefix}.attn.compressor.wkv.weight", ("full",))
                if self.compress_ratios[lid] > 1:
                    _add_task(f"{prefix}.attn.compressor.wgate.weight", ("full",))

            if lid in self.index_source_layers:
                # Replicate all 32 indexer heads (~50 MiB total across 8 layers) to
                # eliminate all 8x FP32 NCCL AllReduces from the decode hot path.
                _add_task(f"{prefix}.attn.indexer.wq_b.weight", ("full",))
                _add_task(f"{prefix}.attn.indexer.wq_b.scale", ("full",))
                _add_task(f"{prefix}.attn.indexer.weights_proj.weight", ("full",))
                if lid in kv_src_map:
                    _add_task(f"{prefix}.attn.indexer.wk.weight", ("full",))
                    _add_task(f"{prefix}.attn.indexer.k_norm.weight", ("full",))

            if lid in self.engram_layer_ids:
                eng_idx = self.engram_layer_ids.index(lid)
                tot_rows = self.engram_num_embeddings[eng_idx]
                part_rows = (tot_rows + self.world_size - 1) // self.world_size
                lo_e = min(r * part_rows, tot_rows)
                hi_e = min((r + 1) * part_rows, tot_rows)
                _add_task(f"{prefix}.engram.embed.weight", ("engram_host_w", lid, lo_e, hi_e))
                _add_task(f"{prefix}.engram.embed.scale", ("engram_host_s", lid, lo_e, hi_e))
                _add_task(f"{prefix}.engram.q_weight", ("full",))
                _add_task(f"{prefix}.engram.k_weight", ("full",))
                _add_task(f"{prefix}.engram.wkv.weight", ("full",))
                _add_task(f"{prefix}.engram.wkv.scale", ("full",))

            _add_task(f"{prefix}.ffn.gate.weight", ("full",))
            _add_task(f"{prefix}.ffn.gate.bias", ("full",))
            _add_opt(f"{prefix}.ffn.gate.bias_vl", ("full",))
            for sw in ("w1", "w3"):
                _add_task(
                    f"{prefix}.ffn.shared_experts.{sw}.weight",
                    ("row_slice", r * ipr, (r + 1) * ipr),
                )
                _add_task(
                    f"{prefix}.ffn.shared_experts.{sw}.scale",
                    ("scale_row_slice", r * ipr, (r + 1) * ipr, self.moe_inter_size, self.hidden_size),
                )
            _add_task(
                f"{prefix}.ffn.shared_experts.w2.weight",
                ("col_slice", r * ipr, (r + 1) * ipr),
            )
            _add_task(
                f"{prefix}.ffn.shared_experts.w2.scale",
                ("scale_col_slice", r * ipr, (r + 1) * ipr, self.hidden_size, self.moe_inter_size),
            )
            if use_node_ep:
                for local_slot, e_id in enumerate(ep_resident):
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w1.weight", ("ep_w13_p", lid, local_slot, 0))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w1.scale", ("ep_w13_s", lid, local_slot, 0))
                    _add_task(
                        f"{prefix}.ffn.experts.{e_id}.w3.weight",
                        ("ep_w13_p", lid, local_slot, moe_inter_local),
                    )
                    _add_task(
                        f"{prefix}.ffn.experts.{e_id}.w3.scale",
                        ("ep_w13_s", lid, local_slot, moe_inter_local),
                    )
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w2.weight", ("ep_w2_p", lid, local_slot))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w2.scale", ("ep_w2_s", lid, local_slot))
            else:
                for e_id in range(self.n_routed_experts):
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w1.weight", ("exp_w13_p", lid, e_id, 0))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w1.scale", ("exp_w13_s", lid, e_id, 0))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w3.weight", ("exp_w13_p", lid, e_id, ipr))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w3.scale", ("exp_w13_s", lid, e_id, ipr))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w2.weight", ("exp_w2_p", lid, e_id))
                    _add_task(f"{prefix}.ffn.experts.{e_id}.w2.scale", ("exp_w2_s", lid, e_id))

        if self.dspark_enabled:
            _add_task("mtp.0.main_proj.weight", ("full",))
            _add_task("mtp.0.main_proj.scale", ("full",))
            _add_task("mtp.0.main_norm.weight", ("full",))
            last_m = f"mtp.{self.num_mtp_layers - 1}"
            _add_task(f"{last_m}.norm.weight", ("full",))
            _add_task(f"{last_m}.markov_head.embed.weight", ("full",))
            _add_task(
                f"{last_m}.markov_head.head.weight",
                ("row_slice", r * vpr, (r + 1) * vpr),
            )
            for stg in range(self.num_mtp_layers):
                mprefix = f"mtp.{stg}"
                _add_task(f"{mprefix}.attn_norm.weight", ("full",))
                _add_task(f"{mprefix}.ffn_norm.weight", ("full",))
                for sub in ("attn", "ffn"):
                    _add_task(f"{mprefix}.hc_{sub}_fn", ("full",))
                    _add_task(f"{mprefix}.hc_{sub}_base", ("full",))
                    _add_task(f"{mprefix}.hc_{sub}_scale", ("full",))
                _add_task(
                    f"{mprefix}.attn.attn_sink",
                    ("row_slice", r * self.local_heads, (r + 1) * self.local_heads),
                )
                _add_task(f"{mprefix}.attn.wq_a.weight", ("full",))
                _add_task(f"{mprefix}.attn.wq_a.scale", ("full",))
                _add_task(f"{mprefix}.attn.q_norm.weight", ("full",))
                _add_task(
                    f"{mprefix}.attn.wq_b.weight",
                    ("row_slice", r * local_q_rows, (r + 1) * local_q_rows),
                )
                _add_task(
                    f"{mprefix}.attn.wq_b.scale",
                    ("scale_row_slice", r * local_q_rows, (r + 1) * local_q_rows, full_q_dim, self.q_lora_rank),
                )
                _add_task(f"{mprefix}.attn.wkv.weight", ("full",))
                _add_task(f"{mprefix}.attn.wkv.scale", ("full",))
                _add_task(f"{mprefix}.attn.kv_norm.weight", ("full",))
                _add_task(
                    f"{mprefix}.attn.wo_a.weight",
                    ("row_slice", r * local_o_lora, (r + 1) * local_o_lora),
                )
                _add_task(
                    f"{mprefix}.attn.wo_a.scale",
                    ("scale_row_slice", r * local_o_lora, (r + 1) * local_o_lora, full_o_lora_dim, 4096),
                )
                _add_task(
                    f"{mprefix}.attn.wo_b.weight",
                    ("col_slice", r * local_o_lora, (r + 1) * local_o_lora),
                )
                _add_task(
                    f"{mprefix}.attn.wo_b.scale",
                    ("scale_col_slice", r * local_o_lora, (r + 1) * local_o_lora, self.hidden_size, full_o_lora_dim),
                )
                _add_task(f"{mprefix}.ffn.gate.weight", ("full",))
                _add_task(f"{mprefix}.ffn.gate.bias", ("full",))
                for sw in ("w1", "w3"):
                    _add_task(
                        f"{mprefix}.ffn.shared_experts.{sw}.weight",
                        ("row_slice", r * ipr, (r + 1) * ipr),
                    )
                    _add_task(
                        f"{mprefix}.ffn.shared_experts.{sw}.scale",
                        ("scale_row_slice", r * ipr, (r + 1) * ipr, self.moe_inter_size, self.hidden_size),
                    )
                _add_task(
                    f"{mprefix}.ffn.shared_experts.w2.weight",
                    ("col_slice", r * ipr, (r + 1) * ipr),
                )
                _add_task(
                    f"{mprefix}.ffn.shared_experts.w2.scale",
                    ("scale_col_slice", r * ipr, (r + 1) * ipr, self.hidden_size, self.moe_inter_size),
                )
                for e_id in range(self.dspark_n_experts):
                    _add_task(f"{mprefix}.ffn.experts.{e_id}.w1.weight", ("mtp_w13_p", stg, e_id, 0))
                    _add_task(f"{mprefix}.ffn.experts.{e_id}.w1.scale", ("mtp_w13_s", stg, e_id, 0))
                    _add_task(f"{mprefix}.ffn.experts.{e_id}.w3.weight", ("mtp_w13_p", stg, e_id, ipr))
                    _add_task(f"{mprefix}.ffn.experts.{e_id}.w3.scale", ("mtp_w13_s", stg, e_id, ipr))
                    _add_task(f"{mprefix}.ffn.experts.{e_id}.w2.weight", ("mtp_w2_p", stg, e_id))
                    _add_task(f"{mprefix}.ffn.experts.{e_id}.w2.scale", ("mtp_w2_s", stg, e_id))

        loaded_cpu: dict[str, torch.Tensor] = {}

        def load_shared_w2(layer_prefix: str) -> Mxfp8LinearWeight:
            # Both the main model and DSpark consume the same padded SwiGLU buffer.
            base = f"{layer_prefix}.ffn.shared_experts.w2"
            weight = prepare_mxfp8_linear_weight(
                loaded_cpu.pop(f"{base}.weight"),
                loaded_cpu.pop(f"{base}.scale"),
                device=self.device,
                pad_k=self.shared_pad_k,
            )
            if weight.in_features != self.inter_per_rank + self.shared_pad_k:
                raise ValueError(f"{base} input width does not match the shared expert buffer")
            return weight

        def _load_shard_cpu(
            shard_item: tuple[str, list[tuple[str, Any]]],
        ) -> list[tuple[str, Any, torch.Tensor | None]]:
            shard_file, entries = shard_item
            out_items: list[tuple[str, Any, torch.Tensor | None]] = []
            with safe_open(str(self.model_dir / shard_file), framework="pt", device="cpu") as f:
                for key, spec in entries:
                    kind = spec[0]
                    sl = f.get_slice(key)
                    if kind == "full":
                        out_items.append((key, spec, sl[:].contiguous()))
                    elif kind == "row_slice":
                        out_items.append((key, spec, sl[spec[1] : spec[2]].contiguous()))
                    elif kind == "col_slice":
                        out_items.append((key, spec, sl[:, spec[1] : spec[2]].contiguous()))
                    elif kind in ("scale_row_slice", "scale_col_slice"):
                        _, lo_s, hi_s, full_out_s, full_in_s = spec
                        out_items.append(
                            (
                                key,
                                spec,
                                _slice_fp8_scale_safetensor(
                                    sl,
                                    key=key,
                                    kind=kind,
                                    lo=lo_s,
                                    hi=hi_s,
                                    full_out_features=full_out_s,
                                    full_in_features=full_in_s,
                                ),
                            )
                        )
                    elif kind == "engram_host_w":
                        _, eng_lid, lo_e, hi_e = spec
                        if hi_e > lo_e:
                            engram_host_bufs[eng_lid][0][: hi_e - lo_e].copy_(
                                sl[lo_e:hi_e].contiguous().view(torch.uint8)
                            )
                        out_items.append((key, spec, None))
                    elif kind == "engram_host_s":
                        _, eng_lid, lo_e, hi_e = spec
                        if hi_e > lo_e:
                            engram_host_bufs[eng_lid][1][: hi_e - lo_e].copy_(
                                sl[lo_e:hi_e].contiguous().view(torch.uint8)
                            )
                        out_items.append((key, spec, None))
                    elif kind in ("exp_w13_p", "exp_w13_s", "mtp_w13_p", "mtp_w13_s"):
                        out_items.append(
                            (key, spec, sl[r * ipr : (r + 1) * ipr].contiguous().view(torch.uint8))
                        )
                    elif kind in ("exp_w2_p", "mtp_w2_p"):
                        out_items.append(
                            (
                                key,
                                spec,
                                sl[:, r * (ipr // 2) : (r + 1) * (ipr // 2)].contiguous().view(torch.uint8),
                            )
                        )
                    elif kind in ("exp_w2_s", "mtp_w2_s"):
                        out_items.append(
                            (
                                key,
                                spec,
                                sl[:, r * (ipr // 32) : (r + 1) * (ipr // 32)].contiguous().view(torch.uint8),
                            )
                        )
                    elif kind in ("ep_w13_p", "ep_w13_s", "ep_w2_p", "ep_w2_s"):
                        out_items.append((key, spec, sl[:].contiguous().view(torch.uint8)))
            return out_items

        shard_items = sorted(tasks_by_shard.items())
        with ThreadPoolExecutor(max_workers=8) as pool:
            for b_start in range(0, len(shard_items), 8):
                for shard_out in pool.map(_load_shard_cpu, shard_items[b_start : b_start + 8]):
                    for key, spec, cpu_t in shard_out:
                        kind = spec[0]
                        if kind in ("full", "row_slice", "col_slice", "scale_row_slice", "scale_col_slice"):
                            assert cpu_t is not None
                            loaded_cpu[key] = cpu_t
                        elif kind == "exp_w13_p":
                            assert cpu_t is not None
                            _, lid, e_id, row_off = spec
                            exp_buffers[lid][0][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                        elif kind == "exp_w13_s":
                            assert cpu_t is not None
                            _, lid, e_id, row_off = spec
                            exp_buffers[lid][1][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                        elif kind == "exp_w2_p":
                            assert cpu_t is not None
                            _, lid, e_id = spec
                            exp_buffers[lid][2][e_id].copy_(cpu_t, non_blocking=True)
                        elif kind == "exp_w2_s":
                            assert cpu_t is not None
                            _, lid, e_id = spec
                            exp_buffers[lid][3][e_id].copy_(cpu_t, non_blocking=True)
                        elif kind == "ep_w13_p":
                            assert cpu_t is not None
                            _, lid, slot_id, row_off = spec
                            exp_buffers[lid][0][slot_id, row_off : row_off + moe_inter_local].copy_(
                                cpu_t, non_blocking=True
                            )
                        elif kind == "ep_w13_s":
                            assert cpu_t is not None
                            _, lid, slot_id, row_off = spec
                            exp_buffers[lid][1][slot_id, row_off : row_off + moe_inter_local].copy_(
                                cpu_t, non_blocking=True
                            )
                        elif kind == "ep_w2_p":
                            assert cpu_t is not None
                            _, lid, slot_id = spec
                            exp_buffers[lid][2][slot_id].copy_(cpu_t, non_blocking=True)
                        elif kind == "ep_w2_s":
                            assert cpu_t is not None
                            _, lid, slot_id = spec
                            exp_buffers[lid][3][slot_id].copy_(cpu_t, non_blocking=True)
                        elif kind == "mtp_w13_p":
                            assert cpu_t is not None
                            _, stg, e_id, row_off = spec
                            mtp_exp_buffers[stg][0][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                        elif kind == "mtp_w13_s":
                            assert cpu_t is not None
                            _, stg, e_id, row_off = spec
                            mtp_exp_buffers[stg][1][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                        elif kind == "mtp_w2_p":
                            assert cpu_t is not None
                            _, stg, e_id = spec
                            mtp_exp_buffers[stg][2][e_id].copy_(cpu_t, non_blocking=True)
                        elif kind == "mtp_w2_s":
                            assert cpu_t is not None
                            _, stg, e_id = spec
                            mtp_exp_buffers[stg][3][e_id].copy_(cpu_t, non_blocking=True)
                torch.cuda.synchronize(self.device)

        if self.runtime_config.dsv41_host_embedding:
            from evokernels.sm120.shm_allreduce import map_host_embedding

            with torch.cuda.device(self.device):
                self.embed_weight = map_host_embedding(loaded_cpu.pop("embed.weight"))
        else:
            self.embed_weight = loaded_cpu.pop("embed.weight").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.final_norm_weight = loaded_cpu.pop("norm.weight").to(device=self.device, dtype=torch.bfloat16).contiguous()
        self.head_weight_bf16 = loaded_cpu.pop("head.weight").to(device=self.device, dtype=torch.bfloat16).contiguous()

        layers: list[_Sm120LayerWeights] = []
        for lid in range(self.num_layers):
            prefix = f"layers.{lid}"
            cr = self.compress_ratios[lid]
            cur_kv_src = -1
            if cr > 0:
                for src_i, src_lid in enumerate(self.kv_source_layers):
                    if src_lid <= lid and self.compress_ratios[src_lid] == cr:
                        cur_kv_src = src_i

            comp_w: _Sm120CompressorWeights | None = None
            if lid in kv_src_map:
                cn = loaded_cpu.pop(f"{prefix}.attn.compressor.norm.weight").to(self.device, torch.bfloat16).contiguous()
                if cr > 1:
                    cwkv_cpu = loaded_cpu.pop(f"{prefix}.attn.compressor.wkv.weight")
                    cwgate_cpu = loaded_cpu.pop(f"{prefix}.attn.compressor.wgate.weight")
                    if cwkv_cpu.dtype != torch.bfloat16 or cwgate_cpu.dtype != torch.bfloat16:
                        raise ValueError("Expected BF16 compressor weights")
                    cwkv_gate = torch.cat([cwkv_cpu, cwgate_cpu], dim=0).to(self.device).contiguous()
                    cwkv = cwkv_gate[: self.head_dim]
                    cwgate = cwkv_gate[self.head_dim :]
                else:
                    cwkv = loaded_cpu.pop(f"{prefix}.attn.compressor.wkv.weight").to(self.device, torch.bfloat16).contiguous()
                    cwgate = None
                    cwkv_gate = None
                comp_w = _Sm120CompressorWeights(
                    compress_ratio=cr,
                    comp_idx=comp_idx_map[lid],
                    norm_weight=cn,
                    wkv_weight=cwkv,
                    wgate_weight=cwgate,
                    wkv_gate_bf16=cwkv_gate,
                )

            idx_w: _Sm120IndexerWeights | None = None
            if lid in self.index_source_layers:
                owns_k = lid in kv_src_map
                iwq = prepare_mxfp8_linear_weight(
                    loaded_cpu.pop(f"{prefix}.attn.indexer.wq_b.weight"),
                    loaded_cpu.pop(f"{prefix}.attn.indexer.wq_b.scale"),
                    device=self.device,
                )
                iwp = loaded_cpu.pop(f"{prefix}.attn.indexer.weights_proj.weight").to(self.device, torch.bfloat16).contiguous()
                iwk = (
                    loaded_cpu.pop(f"{prefix}.attn.indexer.wk.weight").to(self.device, torch.bfloat16).contiguous()
                    if owns_k
                    else None
                )
                ikn = (
                    loaded_cpu.pop(f"{prefix}.attn.indexer.k_norm.weight").to(self.device, torch.bfloat16).contiguous()
                    if owns_k
                    else None
                )
                idx_w = _Sm120IndexerWeights(
                    owns_k=owns_k,
                    kv_src_idx=cur_kv_src,
                    compress_ratio=cr,
                    is_candidate_source=(lid == self.candidate_source_layer),
                    uses_candidates=(0 <= self.candidate_source_layer < lid),
                    wq_b=iwq,
                    weights_proj_bf16=iwp,
                    wk_bf16=iwk,
                    k_norm_weight=ikn,
                )

            eng_w: _Sm120EngramWeights | None = None
            if lid in self.engram_layer_ids:
                eh_idx = self.engram_layer_ids.index(lid)
                tot_rows = self.engram_num_embeddings[eh_idx]
                part_rows = (tot_rows + self.world_size - 1) // self.world_size
                qw = loaded_cpu.pop(f"{prefix}.engram.q_weight").to(self.device, torch.float32)
                kw = loaded_cpu.pop(f"{prefix}.engram.k_weight").to(self.device, torch.float32)
                ewkv = prepare_mxfp8_linear_weight(
                    loaded_cpu.pop(f"{prefix}.engram.wkv.weight"),
                    loaded_cpu.pop(f"{prefix}.engram.wkv.scale"),
                    device=self.device,
                )
                eng_w = _Sm120EngramWeights(
                    layer_hash_idx=eh_idx,
                    vocab_start_idx=r * part_rows,
                    vocab_end_idx=min((r + 1) * part_rows, tot_rows),
                    embed_weight_u8=engram_host_bufs[lid][0],
                    embed_scale_u8=engram_host_bufs[lid][1],
                    qk_prod_f32=(qw * kw).contiguous(),
                    wkv=ewkv,
                )

            wo_a_w_cpu = loaded_cpu.pop(f"{prefix}.attn.wo_a.weight")
            wo_a_s_cpu = loaded_cpu.pop(f"{prefix}.attn.wo_a.scale")
            wo_a_groups: list[Mxfp8LinearWeight] = []
            for g in range(self.o_local_groups):
                glo = g * self.o_lora_rank
                ghi = glo + self.o_lora_rank
                wo_a_groups.append(
                    prepare_mxfp8_linear_weight(
                        wo_a_w_cpu[glo:ghi],
                        wo_a_s_cpu[glo // 32 : ghi // 32],
                        device=self.device,
                    )
                )

            w13_p, w13_s, w2_p, w2_s = exp_buffers.pop(lid)
            if lid < host_layers:
                w13_p = mapped_view(w13_p)
                w2_p = mapped_view(w2_p)
            moe_w = prepare_b12x_mxfp4_moe_weights(
                w13_p,
                w13_s,
                w2_p,
                w2_s,
                num_experts=local_num_experts,
                hidden_size=self.hidden_size,
                inter_per_rank=moe_inter_local,
                top_k=self.num_experts_per_tok,
                swiglu_limit=self.swiglu_limit,
            )
            if lid < host_layers:
                impl = moe_w.prepared_experts._impl
                if impl.w1_fp4.data_ptr() != w13_p.data_ptr() or impl.w2_fp4.data_ptr() != w2_p.data_ptr():
                    raise RuntimeError("b12x repack did not retain mapped expert storage")
                if self.runtime_config.dsv41_stage_min_rows:
                    if not self.staged_weights:
                        self.stage_pair = (
                            torch.empty_like(w13_p, device=self.device),
                            torch.empty_like(w2_p, device=self.device),
                        )
                        self.active_slots = torch.empty(local_num_experts, dtype=torch.int32, device=self.device)
                    staged = prepare_b12x_mxfp4_moe_weights(
                        self.stage_pair[0], w13_s, self.stage_pair[1], w2_s,
                        num_experts=local_num_experts,
                        hidden_size=self.hidden_size,
                        inter_per_rank=moe_inter_local,
                        top_k=self.num_experts_per_tok,
                        swiglu_limit=self.swiglu_limit,
                    )
                    packed = staged.prepared_experts._impl
                    if (packed.w1_fp4.data_ptr(), packed.w2_fp4.data_ptr()) != tuple(
                        t.data_ptr() for t in self.stage_pair
                    ):
                        raise RuntimeError("b12x repacked the shared staging buffer")
                    self.staged_weights.append(staged)
                    self.mapped_pairs.append((w13_p, w2_p))
            del w13_p, w13_s, w2_p, w2_s

            # Fuse `wq_a` (1536 x 5120) + `wkv` (512 x 5120) into one [2048, 5120] MXFP8 GEMM,
            # and fuse `shared_experts.w1` + `w3` into one [2 * ipr, 5120] MXFP8 GEMM.
            wqa_w = loaded_cpu.pop(f"{prefix}.attn.wq_a.weight")
            wqa_s = loaded_cpu.pop(f"{prefix}.attn.wq_a.scale")
            wkv_w = loaded_cpu.pop(f"{prefix}.attn.wkv.weight")
            wkv_s = loaded_cpu.pop(f"{prefix}.attn.wkv.scale")
            wqa_kv = prepare_mxfp8_linear_weight(
                torch.cat([wqa_w, wkv_w], dim=0),
                torch.cat([wqa_s, wkv_s], dim=0),
                device=self.device,
            )
            sw1_w = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w1.weight")
            sw1_s = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w1.scale")
            sw3_w = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w3.weight")
            sw3_s = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w3.scale")
            sw13 = prepare_mxfp8_linear_weight(
                torch.cat([sw1_w, sw3_w], dim=0),
                torch.cat([sw1_s, sw3_s], dim=0),
                device=self.device,
            )

            bias_vl_cpu = loaded_cpu.pop(f"{prefix}.ffn.gate.bias_vl", None)
            layers.append(
                _Sm120LayerWeights(
                    layer_idx=lid,
                    compress_ratio=cr,
                    kv_src_idx=cur_kv_src,
                    arena_swa_layer_idx=lid,
                    attn_norm_weight=loaded_cpu.pop(f"{prefix}.attn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    ffn_norm_weight=loaded_cpu.pop(f"{prefix}.ffn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    hc_attn_fn_bf16=loaded_cpu.pop(f"{prefix}.hc_attn_fn").to(self.device, torch.bfloat16).contiguous(),
                    hc_attn_base_f32=loaded_cpu.pop(f"{prefix}.hc_attn_base").to(self.device, torch.float32).contiguous(),
                    hc_attn_scale_f32=loaded_cpu.pop(f"{prefix}.hc_attn_scale").to(self.device, torch.float32).contiguous(),
                    hc_ffn_fn_bf16=loaded_cpu.pop(f"{prefix}.hc_ffn_fn").to(self.device, torch.bfloat16).contiguous(),
                    hc_ffn_base_f32=loaded_cpu.pop(f"{prefix}.hc_ffn_base").to(self.device, torch.float32).contiguous(),
                    hc_ffn_scale_f32=loaded_cpu.pop(f"{prefix}.hc_ffn_scale").to(self.device, torch.float32).contiguous(),
                    attn_sink_f32=loaded_cpu.pop(f"{prefix}.attn.attn_sink").to(self.device, torch.float32).contiguous(),
                    q_norm_weight=loaded_cpu.pop(f"{prefix}.attn.q_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    kv_norm_weight=loaded_cpu.pop(f"{prefix}.attn.kv_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    wq_a_kv=wqa_kv,
                    wq_b=prepare_mxfp8_linear_weight(
                        loaded_cpu.pop(f"{prefix}.attn.wq_b.weight"),
                        loaded_cpu.pop(f"{prefix}.attn.wq_b.scale"),
                        device=self.device,
                    ),
                    wo_a_groups=tuple(wo_a_groups),
                    wo_b=prepare_mxfp8_linear_weight(
                        loaded_cpu.pop(f"{prefix}.attn.wo_b.weight"),
                        loaded_cpu.pop(f"{prefix}.attn.wo_b.scale"),
                        device=self.device,
                    ),
                    compressor=comp_w,
                    indexer=idx_w,
                    engram=eng_w,
                    gate_weight_bf16=loaded_cpu.pop(f"{prefix}.ffn.gate.weight").to(self.device, torch.bfloat16).contiguous(),
                    gate_bias_f32=loaded_cpu.pop(f"{prefix}.ffn.gate.bias").to(self.device, torch.float32).contiguous(),
                    gate_bias_vl_f32=(
                        bias_vl_cpu.to(self.device, torch.float32).contiguous()
                        if bias_vl_cpu is not None
                        else None
                    ),
                    shared_w13=sw13,
                    shared_w2=load_shared_w2(prefix),
                    moe_weights=moe_w,
                    top_k=self.num_experts_per_tok,
                )
            )

        self.layers = layers
        self.mtp_layers = []
        if self.dspark_enabled:
            self.dspark_main_proj = prepare_mxfp8_linear_weight(
                loaded_cpu.pop("mtp.0.main_proj.weight"),
                loaded_cpu.pop("mtp.0.main_proj.scale"),
                device=self.device,
            )
            self.dspark_main_norm_weight = (
                loaded_cpu.pop("mtp.0.main_norm.weight").to(self.device, torch.bfloat16).contiguous()
            )
            last_m = f"mtp.{self.num_mtp_layers - 1}"
            self.dspark_final_norm_weight = (
                loaded_cpu.pop(f"{last_m}.norm.weight").to(self.device, torch.bfloat16).contiguous()
            )
            self.dspark_markov_embed_bf16 = (
                loaded_cpu.pop(f"{last_m}.markov_head.embed.weight")
                .to(self.device, torch.bfloat16)
                .contiguous()
            )
            self.dspark_markov_head_bf16_t = (
                loaded_cpu.pop(f"{last_m}.markov_head.head.weight")
                .to(self.device, torch.bfloat16)
                .t()
                .contiguous()
            )
            for stg in range(self.num_mtp_layers):
                mprefix = f"mtp.{stg}"
                wo_a_w_cpu = loaded_cpu.pop(f"{mprefix}.attn.wo_a.weight")
                wo_a_s_cpu = loaded_cpu.pop(f"{mprefix}.attn.wo_a.scale")
                wo_a_groups = [
                    prepare_mxfp8_linear_weight(
                        wo_a_w_cpu[g * self.o_lora_rank : (g + 1) * self.o_lora_rank],
                        wo_a_s_cpu[(g * self.o_lora_rank) // 32 : ((g + 1) * self.o_lora_rank) // 32],
                        device=self.device,
                    )
                    for g in range(self.o_local_groups)
                ]
                mw13_p, mw13_s, mw2_p, mw2_s = mtp_exp_buffers.pop(stg)
                mtp_moe_w = prepare_b12x_mxfp4_moe_weights(
                    mw13_p,
                    mw13_s,
                    mw2_p,
                    mw2_s,
                    num_experts=self.dspark_n_experts,
                    hidden_size=self.hidden_size,
                    inter_per_rank=ipr,
                    top_k=self.dspark_top_k,
                    swiglu_limit=self.swiglu_limit,
                )
                del mw13_p, mw13_s, mw2_p, mw2_s
                wqa_w = loaded_cpu.pop(f"{mprefix}.attn.wq_a.weight")
                wqa_s = loaded_cpu.pop(f"{mprefix}.attn.wq_a.scale")
                wkv_w = loaded_cpu.pop(f"{mprefix}.attn.wkv.weight")
                wkv_s = loaded_cpu.pop(f"{mprefix}.attn.wkv.scale")
                wqa_kv = prepare_mxfp8_linear_weight(
                    torch.cat([wqa_w, wkv_w], dim=0),
                    torch.cat([wqa_s, wkv_s], dim=0),
                    device=self.device,
                )
                wkv_only = prepare_mxfp8_linear_weight(wkv_w, wkv_s, device=self.device)
                sw1_w = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w1.weight")
                sw1_s = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w1.scale")
                sw3_w = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w3.weight")
                sw3_s = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w3.scale")
                sw13 = prepare_mxfp8_linear_weight(
                    torch.cat([sw1_w, sw3_w], dim=0),
                    torch.cat([sw1_s, sw3_s], dim=0),
                    device=self.device,
                )
                self.mtp_layers.append(
                    _Sm120LayerWeights(
                        layer_idx=self.num_layers + stg,
                        compress_ratio=0,
                        kv_src_idx=-1,
                        arena_swa_layer_idx=self.num_layers + stg,
                        attn_norm_weight=loaded_cpu.pop(f"{mprefix}.attn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                        ffn_norm_weight=loaded_cpu.pop(f"{mprefix}.ffn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                        hc_attn_fn_bf16=loaded_cpu.pop(f"{mprefix}.hc_attn_fn").to(self.device, torch.bfloat16).contiguous(),
                        hc_attn_base_f32=loaded_cpu.pop(f"{mprefix}.hc_attn_base").to(self.device, torch.float32).contiguous(),
                        hc_attn_scale_f32=loaded_cpu.pop(f"{mprefix}.hc_attn_scale").to(self.device, torch.float32).contiguous(),
                        hc_ffn_fn_bf16=loaded_cpu.pop(f"{mprefix}.hc_ffn_fn").to(self.device, torch.bfloat16).contiguous(),
                        hc_ffn_base_f32=loaded_cpu.pop(f"{mprefix}.hc_ffn_base").to(self.device, torch.float32).contiguous(),
                        hc_ffn_scale_f32=loaded_cpu.pop(f"{mprefix}.hc_ffn_scale").to(self.device, torch.float32).contiguous(),
                        attn_sink_f32=loaded_cpu.pop(f"{mprefix}.attn.attn_sink").to(self.device, torch.float32).contiguous(),
                        q_norm_weight=loaded_cpu.pop(f"{mprefix}.attn.q_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                        kv_norm_weight=loaded_cpu.pop(f"{mprefix}.attn.kv_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                        wq_a_kv=wqa_kv,
                        wq_b=prepare_mxfp8_linear_weight(
                            loaded_cpu.pop(f"{mprefix}.attn.wq_b.weight"),
                            loaded_cpu.pop(f"{mprefix}.attn.wq_b.scale"),
                            device=self.device,
                        ),
                        wo_a_groups=tuple(wo_a_groups),
                        wo_b=prepare_mxfp8_linear_weight(
                            loaded_cpu.pop(f"{mprefix}.attn.wo_b.weight"),
                            loaded_cpu.pop(f"{mprefix}.attn.wo_b.scale"),
                            device=self.device,
                        ),
                        compressor=None,
                        indexer=None,
                        engram=None,
                        gate_weight_bf16=loaded_cpu.pop(f"{mprefix}.ffn.gate.weight").to(self.device, torch.bfloat16).contiguous(),
                        gate_bias_f32=loaded_cpu.pop(f"{mprefix}.ffn.gate.bias").to(self.device, torch.float32).contiguous(),
                        gate_bias_vl_f32=None,
                        shared_w13=sw13,
                        shared_w2=load_shared_w2(mprefix),
                        moe_weights=mtp_moe_w,
                        top_k=self.dspark_top_k,
                        wkv_only=wkv_only,
                    )
                )
        loaded_cpu.clear()
        gc.collect()
        torch.cuda.empty_cache()
        if self.rank == 0:
            print(
                f"[DeepSeekV41Sm120StepRunner] loaded {len(self.layers)} backbone + "
                f"{len(self.mtp_layers)} DSpark MTP layers (MXFP8 + b12x MXFP4 + UVA Engram) "
                f"in {time.monotonic() - t_load:.1f}s",
                flush=True,
            )

    # -----------------------------------------------------------------------
    # KV Arena, SWA Pool, Host DRAM L2 Tier, and Static Scratch Buffers
    # -----------------------------------------------------------------------

    def _calibrate_kv(self) -> None:
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        local = available_bytes(free, total, self.runtime_config.kv_budget_fraction)
        budget = torch.tensor([local], dtype=torch.int64, device="cpu")
        dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=self.exchange_group)
        cost = ArenaCost(
            mla=sum(128 // self.compress_ratios[lid] for lid in self.kv_source_layers)
            * (self.head_dim + self.index_head_dim) * 2,
            swa=(self.num_layers + len(self.mtp_layers)) * 128 * self.head_dim * 2,
            scratch=self._dspark_scratch_stride * len(self.mtp_layers) * self.head_dim * 2,
        )
        self.num_kv_pages, swa = cost.plan(
            int(budget[0]), context=self.bt_width, ceiling=self.num_kv_pages,
            swa_cap=self.runtime_config.swa_kv_pages, auto_swa=self.runtime_config.auto_swa_pages,
            slots=self.max_seqs, step=self.max_step_tokens,
        )
        if self.rank == 0:
            print(f"DeepSeek KV budget={int(budget[0])} bytes across ranks "
                  f"arena={cost.size(self.num_kv_pages, swa)} pages={self.num_kv_pages} swa={swa}", flush=True)
        self._allocate_kv(swa)
        self.calibrated_kv_pages = self.num_kv_pages
        self.calibrated_swa_pages = swa

    def _allocate_kv(self, env_swa: int) -> None:
        mla_dummy_vb = self.num_kv_pages + 1
        total_mla_pages = self.num_kv_pages + 2

        if env_swa > 0 and env_swa < self.num_kv_pages:
            self.num_swa_pages = int(env_swa)
            self._swa_pool: _SwaPagePool | None = _SwaPagePool(self.num_swa_pages, mla_dummy_vb)
        else:
            self.num_swa_pages = self.num_kv_pages
            self._swa_pool = None
        total_swa_pages = self.num_swa_pages + 2

        # Unified BF16 `kv_arena`: `[40 backbone + 3 MTP SWA layers] + [4 MLA kv_source layers] + [DSpark draft scratch]`
        num_swa_layers = self.num_layers + len(self.mtp_layers)
        swa_slots_per_layer = total_swa_pages * 128
        self.swa_arena_base: list[int] = [lid * swa_slots_per_layer for lid in range(num_swa_layers)]
        cursor = num_swa_layers * swa_slots_per_layer

        self.mla_lat_per_page: list[int] = []
        self.mla_arena_base: list[int] = []
        mla_page_spans: list[tuple[int, int, int]] = []
        for src_lid in self.kv_source_layers:
            cr = self.compress_ratios[src_lid]
            lat_pp = 128 // cr
            self.mla_lat_per_page.append(lat_pp)
            self.mla_arena_base.append(cursor)
            mla_page_spans.append((cursor, total_mla_pages, lat_pp))
            cursor += total_mla_pages * lat_pp

        self.dspark_scratch_arena_base: list[int] = []
        if self._dspark_scratch_stride:
            for _ in range(len(self.mtp_layers)):
                self.dspark_scratch_arena_base.append(cursor)
                cursor += self._dspark_scratch_stride

        self.kv_arena = torch.zeros((cursor, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.indexer_k_cache: list[torch.Tensor] = [
            torch.zeros(
                (total_mla_pages, lat_pp, self.index_head_dim),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )
            for lat_pp in self.mla_lat_per_page
        ]
        self.indexer_k_scale: list[torch.Tensor] = [
            torch.zeros((total_mla_pages, lat_pp), dtype=torch.float32, device=self.device)
            for lat_pp in self.mla_lat_per_page
        ]

        # Wire HostDramKvTier directly over live 1..num_kv_pages MLA + Indexer slices
        # so 0-based Rust `hbm_ids` (`0..num_kv_pages-1`) map 1:1 to 1-based `active_mla_pt = pt_np + 1`.
        self.dram_kv_tier: HostDramKvTier | None = None
        self.shared_l2_client: SharedL2KvClient | None = None
        shared_l2_cfg = SharedL2Config.from_runtime_config(self.runtime_config)
        if self.runtime_config.dram_kv_blocks > 0 or shared_l2_cfg.is_enabled:
            kv_raw_bufs: list[torch.Tensor] = []
            live_pgs = self.num_kv_pages
            for base_slot, _n_pg, lat_pp in mla_page_spans:
                kv_raw_bufs.append(
                    self.kv_arena[base_slot + lat_pp : base_slot + (1 + live_pgs) * lat_pp].view(
                        live_pgs, lat_pp, self.head_dim
                    )
                )
            for kc in self.indexer_k_cache:
                kv_raw_bufs.append(kc[1 : 1 + live_pgs])
            for ks in self.indexer_k_scale:
                kv_raw_bufs.append(ks[1 : 1 + live_pgs])
            if (
                self.runtime_config.dram_kv_blocks > 0
                and not self.runtime_config.dram_skip_swa
                and self._swa_pool is None
            ):
                for lid in range(len(self.swa_arena_base)):
                    s0 = self.swa_arena_base[lid]
                    kv_raw_bufs.append(
                        self.kv_arena[s0 + 128 : s0 + (1 + live_pgs) * 128].view(
                            live_pgs, 128, self.head_dim
                        )
                    )
            if self.runtime_config.dram_kv_blocks > 0:
                self.dram_kv_tier = HostDramKvTier(
                    kv_raw_bufs,
                    total_hbm_blocks=live_pgs,
                    num_dram_blocks=self.runtime_config.dram_kv_blocks,
                    device=self.device,
                    enable_driver_batch_memcpy=self.runtime_config.enable_driver_batch_memcpy,
                    codec=self.runtime_config.kv_dram_codec,
                )
            if shared_l2_cfg.is_enabled:
                # Shared L2 always skips SWA (MLA + Indexer only, -57% bytes, 1-page SWA replay).
                l2_bufs = kv_raw_bufs[
                    : len(mla_page_spans) + len(self.indexer_k_cache) + len(self.indexer_k_scale)
                ]
                self.shared_l2_client = SharedL2KvClient(
                    l2_bufs,
                    total_hbm_blocks=live_pgs,
                    device=self.device,
                    rank=self.rank,
                    world_size=self.world_size,
                    config=shared_l2_cfg,
                    nccl_group=self.nccl_group,
                    kv_replicated_across_tp=True,
                )

    def _allocate_workspaces(self) -> None:
        # Rollback-free `cr=2` Compressor 8-slot ring buffer: `[3, max_seqs+1, 8, 2, 512]` FP32.
        # Slot `[..., 1, :]` stores log-scores and must start at `-1e30` (never `0.0`), matching
        # official `model.py:451` so unpopulated even slots never outweigh valid odd scores.
        num_cr2 = sum(1 for lid in self.kv_source_layers if self.compress_ratios[lid] == 2)
        self.comp_even_state = torch.zeros(
            (num_cr2, self.max_seqs + 1, 8, 2, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self.comp_even_state[:, :, :, 1, :].fill_(-1.0e30)

        # Explicit SM120 workspace arena (for replicated 32-head indexer score tiles — replaces vLLM WorkspaceManager)
        max_rows = self.max_step_tokens
        max_c_cap = max(2048, self.max_model_len)
        max_long_tier_elems = max(
            (max(tb) * tl for tl, tb in self.long_decode_tier_specs if tb),
            default=0,
        )
        min_graph_elems = max(
            max_long_tier_elems,
            max(self.max_graph_bucket, 48) * max(self.decode_graph_max_seq_len, 4096),
            256 * max(self.decode_graph_max_seq_len, 4096),
        )
        score_tile_elems = max(min_graph_elems, min(max_rows * max_c_cap, 32 * 1024 * 1024))
        blk_max_elems = max(
            1,
            (score_tile_elems + self.candidate_block_size - 1) // self.candidate_block_size
            + max_rows,
        )
        self.workspace_arena = Sm120WorkspaceArena(
            score_tile_elems * 4 + blk_max_elems * 4 + 4 * 1024 * 1024, self.device
        )
        self.idx_scores_buf = self.workspace_arena.view(
            (score_tile_elems,), torch.float32, offset_bytes=0
        )
        self.idx_blk_max_buf = self.workspace_arena.view(
            (blk_max_elems,), torch.float32, offset_bytes=score_tile_elems * 4
        )

        # Activation buffers (static, CUDA-Graph safe)
        self.h_stream_buf = (
            torch.empty((max_rows, 4, self.hidden_size), dtype=torch.bfloat16, device=self.device),
            torch.empty((max_rows, 4, self.hidden_size), dtype=torch.bfloat16, device=self.device),
        )
        self.pre_mix_buf = (
            torch.empty((max_rows, 4), dtype=torch.float32, device=self.device),
            torch.empty((max_rows, 4), dtype=torch.float32, device=self.device),
        )
        self.tmp_pre_buf = torch.empty((max_rows, 4), dtype=torch.float32, device=self.device)
        self.tmp_post_buf = torch.empty((max_rows, 4), dtype=torch.float32, device=self.device)
        self.tmp_comb_buf = torch.empty((max_rows, 16), dtype=torch.float32, device=self.device)
        self.mhc_proj_buf = torch.empty((max_rows, 24), dtype=torch.bfloat16, device=self.device)
        self.mhc_inv_rms_buf = torch.empty((max_rows,), dtype=torch.float32, device=self.device)
        self.mhc_mul_buf = torch.empty((32 * max_rows * 24,), dtype=torch.float32, device=self.device)
        self.mhc_sqr_buf = torch.empty((32 * max_rows,), dtype=torch.float32, device=self.device)

        self.normed_buf = torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.wq_a_kv_buf = torch.empty((max_rows, self.q_lora_rank + self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.qr_buf = torch.empty((max_rows, self.q_lora_rank), dtype=torch.bfloat16, device=self.device)
        self.kv_buf = torch.empty((max_rows, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.q_buf = torch.empty((max_rows, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.attn_out_buf = torch.empty((max_rows, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.o_lora_buf = torch.empty((max_rows, self.o_local_groups * self.o_lora_rank), dtype=torch.bfloat16, device=self.device)
        self.sub_local_buf = torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.sub_red_buf = torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.aux_stream = torch.cuda.Stream(device=self.device)
        self.shared_out_buf = torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.shared_w13_buf = torch.empty((max_rows, 2 * self.inter_per_rank), dtype=torch.bfloat16, device=self.device)
        self.shared_inter_buf = torch.empty(
            (max_rows, self.inter_per_rank + self.shared_pad_k), dtype=torch.bfloat16, device=self.device
        )
        self.router_logits_buf = torch.empty((max_rows, self.n_routed_experts), dtype=torch.bfloat16, device=self.device)
        self.moe_routed_buf = torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.topk_weights_buf = torch.empty((max_rows, self.num_experts_per_tok), dtype=torch.float32, device=self.device)
        self.topk_ids_buf = torch.empty((max_rows, self.num_experts_per_tok), dtype=torch.int32, device=self.device)
        self.ep_local_topk_ids_buf = torch.empty((max_rows, self.num_experts_per_tok), dtype=torch.int32, device=self.device)
        self.ep_local_topk_weights_buf = torch.empty((max_rows, self.num_experts_per_tok), dtype=torch.float32, device=self.device)
        self.engram_local_buf = torch.empty((max_rows, 24 * self.engram_head_dim), dtype=torch.bfloat16, device=self.device)
        self.engram_red_buf = torch.empty((max_rows, 24 * self.engram_head_dim), dtype=torch.bfloat16, device=self.device)
        self.engram_kv_buf = torch.empty((max_rows, 5 * self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.idx_q_buf = torch.empty((max_rows, self.index_n_heads, self.index_head_dim), dtype=torch.bfloat16, device=self.device)
        self.idx_q_fp8_buf = torch.empty((max_rows, self.index_n_heads, self.index_head_dim), dtype=torch.float8_e4m3fn, device=self.device)
        self.idx_weights_buf = torch.empty((max_rows, self.index_n_heads), dtype=torch.bfloat16, device=self.device)
        self.idx_w_scaled_buf = torch.empty((max_rows, self.index_n_heads), dtype=torch.float32, device=self.device)
        self.idx_cand_blks_buf = torch.empty((max_rows, self.candidate_topk_blocks), dtype=torch.int32, device=self.device)
        self.comp_kv_gate_buf = torch.empty((max_rows, 2 * self.head_dim), dtype=torch.float32, device=self.device)

        self.swa_only_topk_buf = torch.full((max_rows, 128), -1, dtype=torch.int32, device=self.device)
        self.shared_full_topk_buf = torch.full(
            (max_rows, 128 + self.index_topk), -1, dtype=torch.int32, device=self.device
        )
        self.attn_partial_acc = torch.empty((64 * 8, self.local_heads, self.head_dim), dtype=torch.float32, device=self.device)
        self.attn_partial_m = torch.empty((64 * 8, self.local_heads), dtype=torch.float32, device=self.device)
        self.attn_partial_l = torch.empty((64 * 8, self.local_heads), dtype=torch.float32, device=self.device)
        self._w_offs_128 = torch.arange(128, dtype=torch.int32, device=self.device)
        self.arange_rows_i64 = torch.arange(max_rows, dtype=torch.int64, device=self.device)

        # Logits, sampling & step-staging buffers
        self.decode_hidden_gpu = torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        self.dspark_aux_cat_buf: torch.Tensor | None = (
            torch.empty(
                (max_rows, len(self.dspark_target_layers) * self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.dspark_enabled
            else None
        )
        self.dspark_main_x_buf: torch.Tensor | None = (
            torch.empty((max_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if self.dspark_enabled
            else None
        )
        self.logits_bf16_buf = torch.empty((max_rows, self.vocab_per_rank), dtype=torch.bfloat16, device=self.device)
        self.local_top2_vals_buf = torch.empty((max_rows, 2), dtype=torch.float32, device=self.device)
        self.local_top2_ids_buf = torch.empty((max_rows, 2), dtype=torch.int32, device=self.device)
        self.out_tokens_gpu = torch.zeros((max_rows, 2), dtype=torch.int32, device=self.device)
        self.out_logprobs_gpu = torch.zeros((max_rows, 2), dtype=torch.int32, device=self.device)
        self.out_tokens_cpu = torch.zeros((2, max_rows, 2), dtype=torch.int32, pin_memory=True)
        self.out_logprobs_cpu = torch.zeros((2, max_rows, 2), dtype=torch.int32, pin_memory=True)
        self._out_tokens_np = self.out_tokens_cpu.numpy()
        self._out_logprobs_np = self.out_logprobs_cpu.numpy()

        max_samp = max(self.max_seqs, 64)
        self.full_logits_ag_buf = torch.empty((max_samp, self.vocab_size), dtype=torch.bfloat16, device=self.device)
        self._penalty_state: SlotPenaltyState | None = None
        self.samp_temps_cpu = torch.zeros((max_samp,), dtype=torch.float32, pin_memory=True)
        self.samp_top_p_cpu = torch.ones((max_samp,), dtype=torch.float32, pin_memory=True)
        self.samp_top_k_cpu = torch.zeros((max_samp,), dtype=torch.int32, pin_memory=True)
        self.samp_seeds_cpu = torch.zeros((max_samp,), dtype=torch.int64, pin_memory=True)
        self.samp_temps_gpu = torch.zeros((max_samp,), dtype=torch.float32, device=self.device)
        self.samp_top_p_gpu = torch.ones((max_samp,), dtype=torch.float32, device=self.device)
        self.samp_top_k_gpu = torch.zeros((max_samp,), dtype=torch.int32, device=self.device)
        self.samp_seeds_gpu = torch.zeros((max_samp,), dtype=torch.int64, device=self.device)
        self.samp_slots_cpu = torch.zeros((max_samp,), dtype=torch.int64, pin_memory=True)
        self.samp_pres_cpu = torch.zeros((max_samp,), dtype=torch.float32, pin_memory=True)
        self.samp_freq_cpu = torch.zeros((max_samp,), dtype=torch.float32, pin_memory=True)
        self.samp_reset_cpu = torch.zeros((max_samp,), dtype=torch.uint8, pin_memory=True)
        self.samp_slots_gpu = torch.zeros((max_samp,), dtype=torch.int64, device=self.device)
        self.samp_pres_gpu = torch.zeros((max_samp,), dtype=torch.float32, device=self.device)
        self.samp_freq_gpu = torch.zeros((max_samp,), dtype=torch.float32, device=self.device)
        self.samp_reset_gpu = torch.zeros((max_samp,), dtype=torch.uint8, device=self.device)

        # Per-step pinned CPU -> GPU metadata staging
        # Reserve slot `self._dummy_seq_id = ms` permanently zeroed / `-1` for padded prefill rows.
        ms = self.max_seqs
        self._dummy_seq_id = ms
        self.token_ids_cpu = torch.zeros((max_rows,), dtype=torch.int32, pin_memory=True)
        self.token_ids_gpu = torch.zeros((max_rows,), dtype=torch.int32, device=self.device)
        self.positions_cpu = torch.zeros((max_rows,), dtype=torch.int32, pin_memory=True)
        self.positions_gpu = torch.zeros((max_rows,), dtype=torch.int32, device=self.device)
        self.query_start_loc_cpu = torch.zeros((ms + 1,), dtype=torch.int32, pin_memory=True)
        self.query_start_loc_gpu = torch.zeros((ms + 1,), dtype=torch.int32, device=self.device)
        self.decode_qsl_gpu = torch.arange(ms + 1, dtype=torch.int32, device=self.device)
        verify_width = max(1, self.num_spec_tokens + 1)
        self.verify_qsl_gpu = torch.arange(ms + 1, dtype=torch.int32, device=self.device) * verify_width
        self._verify_real_rows_cpu = torch.zeros((max_rows,), dtype=torch.int64, pin_memory=True)
        self._verify_real_rows_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self.row_seq_ids_cpu = torch.zeros((max_rows,), dtype=torch.int32, pin_memory=True)
        self.row_seq_ids_gpu = torch.zeros((max_rows,), dtype=torch.int32, device=self.device)
        self.row_comp_slots_cpu = torch.zeros((max_rows,), dtype=torch.int64, pin_memory=True)
        self.row_comp_slots_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self.swa_write_slots_cpu = torch.zeros((max_rows,), dtype=torch.int64, pin_memory=True)
        self.swa_write_slots_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self.mla_write_pages_cpu = torch.zeros((max_rows,), dtype=torch.int64, pin_memory=True)
        self.mla_write_pages_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self.lookback_cpu = torch.full((ms + 1, 3), -1, dtype=torch.int32, pin_memory=True)
        self.lookback_gpu = torch.full((ms + 1, 3), -1, dtype=torch.int32, device=self.device)
        self.mla_bt_cpu = torch.zeros((ms + 1, self.bt_width), dtype=torch.int32, pin_memory=True)
        self.mla_bt_gpu = torch.zeros((ms + 1, self.bt_width), dtype=torch.int32, device=self.device)
        self.swa_bt_cpu = torch.zeros((ms + 1, self.bt_width), dtype=torch.int32, pin_memory=True)
        self.swa_bt_gpu = torch.zeros((ms + 1, self.bt_width), dtype=torch.int32, device=self.device)
        self.sample_rows_cpu = torch.zeros((max_rows,), dtype=torch.int64, pin_memory=True)
        self.sample_rows_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self.slots_cpu = torch.zeros((ms,), dtype=torch.int64, pin_memory=True)
        self.slots_gpu = torch.zeros((ms,), dtype=torch.int64, device=self.device)
        self.slot_last_tok_gpu = torch.zeros((ms,), dtype=torch.int32, device=self.device)
        self.slot_lb_gpu = torch.full((ms, 3), -1, dtype=torch.int32, device=self.device)

        self.start_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        self.end_events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        self._h2d_done_event = torch.cuda.Event(enable_timing=False)
        self._h2d_done_event.record()
        self._mm_start_event = torch.cuda.Event(enable_timing=True)
        self._mm_end_event = torch.cuda.Event(enable_timing=True)
        self.draft_copy_done_event = torch.cuda.Event(enable_timing=False)

    # -----------------------------------------------------------------------
    # Collectives & Forward Helpers
    # -----------------------------------------------------------------------

    def _register_static_audit_routes(self) -> None:
        self.exec_auditor.record_route(
            "mxfp8_dense_linear", "flashinfer_mm_mxfp8", "flashinfer_mm_mxfp8", phase="all"
        )
        self.exec_auditor.record_route(
            "mxfp4_routed_moe", "b12x_fused_moe_w4a8", "b12x_fused_moe_w4a8", phase="all"
        )
        self.exec_auditor.record_route(
            "sparse_mla_swa", "sm120_triton_splitk_mla", "sm120_triton_splitk_mla", phase="all"
        )
        self.exec_auditor.record_route(
            "lightning_indexer", "sm120_triton_replicated_32h", "sm120_triton_replicated_32h", phase="all"
        )

    def _reduce_pxb_prefill(self, src: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        assert self.prefill_ar is not None
        packed = torch.empty_like(src)
        reduced = torch.empty_like(src)
        self._layout_copy(src, packed, pack=True)
        self.prefill_ar.all_reduce(packed, output=reduced)
        self._layout_copy(reduced, out, pack=False)
        return out

    def _all_reduce_bf16(self, src: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        numel = int(src.numel())
        nbytes = numel * int(src.element_size())
        if numel <= self.shm_max_ar_numel and numel <= self.shm_ar.capacity_elements:
            route = pxb.select_prefill_ar_route(
                has_prefill_ar=self.prefill_ar is not None,
                owner_preserving=self.runtime_config.dsv41_pxb_prefill,
                prefill_capacity_elements=(
                    self.prefill_ar.capacity_elements if self.prefill_ar is not None else 0
                ),
                max_step_tokens=self.max_step_tokens,
                hidden_size=self.hidden_size,
                shape=tuple(src.shape),
                numel=numel,
                is_bf16_contiguous=(
                    src.dtype == out.dtype == torch.bfloat16
                    and src.shape == out.shape
                    and src.is_contiguous()
                    and out.is_contiguous()
                ),
                is_capturing=torch.cuda.is_current_stream_capturing(),
            )
            if route == "owner_prefill":
                algo = "shm_pxb_owner_prefill"
            elif route == "pipe56":
                algo = "shm_pxb_pipe56"
            else:
                algo = "shm_pxb" if self.shm_ar.pxb_enabled else "shm_v5"
            self.exec_auditor.record_collective(
                "all_reduce",
                algo_configured=algo,
                algo_executed=algo,
                payload_bytes=nbytes,
            )
            if route == "owner_prefill":
                return self._reduce_pxb_prefill(src, out)
            if route == "pipe56":
                assert self.prefill_ar is not None
                return self.prefill_ar.all_reduce(src, output=out)
            return self.shm_ar.all_reduce(src, output=out)
        self.exec_auditor.record_collective(
            "all_reduce",
            algo_configured="nccl",
            algo_executed="nccl",
            payload_bytes=nbytes,
        )
        out.copy_(src)
        dist.all_reduce(out, group=self.nccl_group)
        return out

    def _all_reduce_mhc_bf16(
        self,
        src: torch.Tensor,
        h_cur: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        *,
        out: torch.Tensor,
        wait_aux: bool = False,
        main_stream: torch.cuda.Stream | None = None,
    ) -> torch.Tensor:
        if self.ar_mhc is not None and self.ar_mhc.can_fuse(src):
            if wait_aux and main_stream is not None:
                main_stream.wait_stream(self.aux_stream)
            rows = int(src.shape[0])
            algo = self.ar_mhc.route_name(rows)
            nbytes = int(src.numel()) * int(src.element_size())
            self.exec_auditor.record_collective(
                "all_reduce",
                algo_configured=algo,
                algo_executed=algo,
                payload_bytes=nbytes,
            )
            return self.ar_mhc.all_reduce_mhc(
                src,
                h_cur,
                post_mix,
                comb_mix,
                pre_mix,
                norm_weight,
                out=out,
                norm_eps=self.norm_eps,
            )
        red = self.sub_red_buf[: int(src.shape[0])]
        self._all_reduce_bf16(src, red)
        if wait_aux and main_stream is not None:
            main_stream.wait_stream(self.aux_stream)
        mhc_post_collapse_rmsnorm_sm120(
            red,
            h_cur,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            out=out,
            norm_eps=self.norm_eps,
        )
        return out

    def _run_engram_layer(
        self,
        h_stream: torch.Tensor,
        eng: _Sm120EngramWeights,
        *,
        rows: int,
        num_seqs: int,
        qsl_gpu: torch.Tensor,
        is_image_mask: torch.Tensor | None = None,
    ) -> None:
        loc_emb = self.engram_local_buf[:rows]
        engram_lookup_dequant_sm120(
            self.token_ids_gpu[:rows],
            self.lookback_gpu,
            qsl_gpu[: num_seqs + 1],
            self.row_seq_ids_gpu[:rows],
            self.engram_token_map_gpu,
            self.engram_mult_gpu[eng.layer_hash_idx],
            self.engram_primes_gpu[eng.layer_hash_idx],
            self.engram_offsets_gpu[eng.layer_hash_idx],
            eng.embed_weight_u8,
            eng.embed_scale_u8,
            loc_emb,
            vocab_start=eng.vocab_start_idx,
            vocab_end=eng.vocab_end_idx,
            pad_comp_id=self.engram_pad_comp_id,
        )
        red_emb = self.engram_red_buf[:rows]
        self._all_reduce_bf16(loc_emb, red_emb)
        kv_proj = self.engram_kv_buf[:rows]
        mxfp8_linear(red_emb, eng.wkv, out=kv_proj)
        if is_image_mask is not None:
            kv_proj.masked_fill_(is_image_mask.unsqueeze(1), 0.0)
        engram_gated_residual_sm120(h_stream, kv_proj, eng.qk_prod_f32, norm_eps=self.norm_eps)

    def _run_compressor_and_indexer(
        self,
        lw: _Sm120LayerWeights,
        x_norm: torch.Tensor,
        qr_fp8: torch.Tensor,
        qr_sf: torch.Tensor,
        *,
        rows: int,
        num_seqs: int,
        qsl_gpu: torch.Tensor,
        max_seq_len_bound: int,
        uniform_width: int,
        qsl_np: np.ndarray | None,
        pos_np: np.ndarray | None,
        candidates_mask: torch.Tensor | None,
    ) -> torch.Tensor | None:
        cr = lw.compress_ratio
        kv_src = lw.kv_src_idx
        lat_pp = self.mla_lat_per_page[kv_src]
        pos_i32 = self.positions_gpu[:rows]
        mla_pages = self.mla_write_pages_gpu[:rows]
        valid_write = mla_pages > 0

        comp = lw.compressor
        latent: torch.Tensor | None = None
        group_pos_i32: torch.Tensor | None = None
        mla_in_page_slots: torch.Tensor | None = None

        if comp is not None:
            if cr == 1:
                lat_buf = self.kv_buf[:rows]
                stable_mm(x_norm, comp.wkv_weight, lat_buf, 8)
                rmsnorm_bf16_sm120(lat_buf, comp.norm_weight, eps=self.norm_eps, out=lat_buf)
                latent = lat_buf
                group_pos_i32 = pos_i32
                mla_in_page_slots = torch.where(
                    valid_write,
                    mla_pages * 128 + (pos_i32 % 128).to(torch.int64),
                    0,
                )
            else:
                assert comp.wkv_gate_bf16 is not None
                kv_gate = self.comp_kv_gate_buf[:rows]
                stable_mm(x_norm, comp.wkv_gate_bf16, kv_gate, 4)
                c_kv = kv_gate[:, : self.head_dim]
                c_sc = kv_gate[:, self.head_dim :]
                c_slots = self.row_comp_slots_gpu[:rows]
                ring_idx = ((pos_i32 // 2) & 7).to(torch.int64)
                is_even = ((pos_i32 & 1) == 0) & valid_write
                is_odd = ((pos_i32 & 1) == 1) & valid_write
                state = self.comp_even_state[comp.comp_idx]

                if uniform_width == 1:
                    even_cs = torch.where(is_even, c_slots, 0)
                    state[even_cs, ring_idx, 0] = c_kv
                    state[even_cs, ring_idx, 1] = c_sc
                    odd_cs = torch.where(is_odd, c_slots, 0)
                    prev_kv = state[odd_cs, ring_idx, 0]
                    prev_sc = state[odd_cs, ring_idx, 1]
                elif uniform_width > 1:
                    # Uniform verify graph (`rows = num_seqs * width`, `width <= 8` fits in 8-slot ring)
                    c_kv_3d = c_kv.view(num_seqs, uniform_width, self.head_dim)
                    c_sc_3d = c_sc.view(num_seqs, uniform_width, self.head_dim)
                    pos_2d = pos_i32.view(num_seqs, uniform_width)
                    cs_2d = c_slots.view(num_seqs, uniform_width)
                    vw_2d = valid_write.view(num_seqs, uniform_width)
                    for col in range(uniform_width):
                        p_col = pos_2d[:, col]
                        ev_col = ((p_col & 1) == 0) & vw_2d[:, col]
                        dst_cs = torch.where(ev_col, cs_2d[:, col], 0)
                        r_col = ((p_col // 2) & 7).to(torch.int64)
                        state[dst_cs, r_col, 0] = c_kv_3d[:, col]
                        state[dst_cs, r_col, 1] = c_sc_3d[:, col]
                    odd_cs = torch.where(is_odd, c_slots, 0)
                    prev_kv = state[odd_cs, ring_idx, 0]
                    prev_sc = state[odd_cs, ring_idx, 1]
                else:
                    prev_rows = (self.arange_rows_i64[:rows] - 1).clamp(min=0)
                    prev_kv = c_kv.index_select(0, prev_rows)
                    prev_sc = c_sc.index_select(0, prev_rows)
                    update_prefill_compressor_ring_gpu_sm120(
                        state,
                        kv_gate,
                        c_slots,
                        pos_i32,
                        ring_idx,
                        valid_write,
                        qsl_gpu,
                        prev_kv,
                        prev_sc,
                        num_seqs,
                    )

                m_max = torch.maximum(prev_sc, c_sc)
                e0 = torch.exp(prev_sc - m_max)
                e1 = torch.exp(c_sc - m_max)
                denom = (e0 + e1).clamp_min(1.0e-30)
                pooled = ((prev_kv * e0 + c_kv * e1) / denom).to(torch.bfloat16)
                lat_buf = self.kv_buf[:rows]
                rmsnorm_bf16_sm120(pooled, comp.norm_weight, eps=self.norm_eps, out=lat_buf)
                latent = lat_buf
                group_pos_i32 = (pos_i32 - 1).clamp(min=0)
                mla_in_page_slots = torch.where(
                    is_odd,
                    mla_pages * lat_pp + ((group_pos_i32 % 128) // 2).to(torch.int64),
                    0,
                )

        # Store indexer key BEFORE rotating `latent` for MLA
        idx = lw.indexer
        if idx is not None and idx.owns_k and latent is not None:
            assert idx.wk_bf16 is not None and idx.k_norm_weight is not None
            assert group_pos_i32 is not None and mla_in_page_slots is not None
            k_lat = torch.matmul(latent, idx.wk_bf16.t())
            fused_indexer_k_norm_rope_fp8_store_sm120(
                k_lat,
                idx.k_norm_weight,
                self.comp_cos_sin_gpu,
                group_pos_i32,
                mla_in_page_slots,
                k_cache_fp8=self.indexer_k_cache[kv_src],
                k_cache_scale=self.indexer_k_scale[kv_src],
                rope_dim=64,
                eps=self.norm_eps,
            )

        if comp is not None and latent is not None:
            assert group_pos_i32 is not None and mla_in_page_slots is not None
            apply_rope_inplace_sm120(
                latent.unsqueeze(1), self.comp_cos_sin_gpu, group_pos_i32, rope_dim=64, inverse=False
            )
            arena_mla_slots = self.mla_arena_base[kv_src] + mla_in_page_slots
            self.kv_arena.index_copy_(0, arena_mla_slots, latent)

        if idx is None:
            return candidates_mask

        max_c = max_seq_len_bound // cr
        if max_c <= 0:
            self.shared_full_topk_buf[:rows, 128:].fill_(-1)
            return None if idx.is_candidate_source else candidates_mask

        # Preserve the indexer K write above for subsequent long-context steps.
        stable_order = self.runtime_config.dsv41_stable_prefill and qsl_np is not None
        if (not self.dspark_enabled or stable_order) and max_seq_len_bound <= self.all_keys_bound and candidates_mask is None:
            all_causal_slots_sm120(
                self.mla_bt_gpu, self.row_seq_ids_gpu[:rows], pos_i32,
                self.shared_full_topk_buf[:rows], compress_ratio=cr,
                lat_pp=lat_pp, mla_arena_base=self.mla_arena_base[kv_src],
            )
            return None

        q_idx_flat = self.idx_q_buf[:rows].view(rows, -1)
        mxfp8_linear_from_quant(qr_fp8, qr_sf, idx.wq_b, out=q_idx_flat)
        q_idx = q_idx_flat.view(rows, self.index_n_heads, self.index_head_dim)
        w_idx = self.idx_weights_buf[:rows]
        torch.matmul(x_norm, idx.weights_proj_bf16.t(), out=w_idx)
        q_fp8 = self.idx_q_fp8_buf[:rows]
        w_scaled = self.idx_w_scaled_buf[:rows]
        fused_indexer_q_rope_fp8_scale_sm120(
            q_idx,
            w_idx,
            self.comp_cos_sin_gpu,
            pos_i32,
            q_fp8_out=q_fp8,
            w_scaled_out=w_scaled,
            weight_scale=self.index_weight_scale,
            rope_dim=64,
        )

        pages_needed = min(self.bt_width, (max_c + lat_pp - 1) // lat_pp)
        eff_max_c = min(max_c, pages_needed * lat_pp)
        cand_blks_all = candidates_mask if (idx.uses_candidates and candidates_mask is not None) else None
        score_cols = (
            int(cand_blks_all.shape[1]) * self.candidate_block_size
            if cand_blks_all is not None
            else eff_max_c
        )
        num_blk_cols = (score_cols + self.candidate_block_size - 1) // self.candidate_block_size
        need_blk_max = (
            (idx.is_candidate_source and num_blk_cols > self.candidate_topk_blocks)
            or (
                rows >= 64
                and score_cols >= 16384
                and score_cols % self.candidate_block_size == 0
                and num_blk_cols > self.index_topk
            )
        )

        max_elems = self.idx_scores_buf.numel()
        row_tile = min(rows, max(1, max_elems // max(1, score_cols)))
        if need_blk_max:
            bm_row_cap = max(1, self.idx_blk_max_buf.numel() // max(1, num_blk_cols))
            row_tile = min(row_tile, bm_row_cap)
        if row_tile < rows and row_tile >= 16:
            row_tile = (row_tile // 16) * 16

        if row_tile >= rows:
            sc_buf = self.idx_scores_buf[: rows * score_cols].view(rows, score_cols)
            bm_buf = (
                self.idx_blk_max_buf[: rows * num_blk_cols].view(rows, num_blk_cols)
                if need_blk_max
                else None
            )
            indexer_paged_score_fp8_sm120(
                q_fp8,
                w_scaled,
                self.indexer_k_cache[kv_src],
                self.indexer_k_scale[kv_src],
                self.mla_bt_gpu,
                self.row_seq_ids_gpu[:rows],
                pos_i32,
                scores_out=sc_buf,
                compress_ratio=cr,
                lat_pp=lat_pp,
                bt_width=self.bt_width,
                eff_max_c=eff_max_c,
                blk_max_out=bm_buf,
                cand_blk_ids=cand_blks_all,
                candidate_block_size=self.candidate_block_size,
            )
            return indexer_select_topk_and_candidates_sm120(
                sc_buf,
                self.mla_bt_gpu,
                self.row_seq_ids_gpu[:rows],
                pos_i32,
                shared_full_topk_buf=self.shared_full_topk_buf[:rows],
                compress_ratio=cr,
                lat_pp=lat_pp,
                mla_arena_base=self.mla_arena_base[kv_src],
                index_topk=self.index_topk,
                is_candidate_source=idx.is_candidate_source,
                candidates_mask=None,
                candidate_block_size=self.candidate_block_size,
                candidate_topk_blocks=self.candidate_topk_blocks,
                scores_already_masked=True,
                blk_max=bm_buf,
                cand_blk_ids=cand_blks_all,
                return_cand_blk_ids=True,
                cand_blk_ids_out=self.idx_cand_blks_buf[:rows] if idx.is_candidate_source else None,
            )

        # Row-tiled streaming for very long contexts (stays strictly inside `Sm120WorkspaceArena`!)
        has_cands = False
        for lo in range(0, rows, row_tile):
            hi = min(rows, lo + row_tile)
            t_rows = hi - lo
            sc_buf = self.idx_scores_buf[: t_rows * score_cols].view(t_rows, score_cols)
            bm_buf = (
                self.idx_blk_max_buf[: t_rows * num_blk_cols].view(t_rows, num_blk_cols)
                if need_blk_max
                else None
            )
            tile_cb = cand_blks_all[lo:hi] if cand_blks_all is not None else None
            indexer_paged_score_fp8_sm120(
                q_fp8[lo:hi],
                w_scaled[lo:hi],
                self.indexer_k_cache[kv_src],
                self.indexer_k_scale[kv_src],
                self.mla_bt_gpu,
                self.row_seq_ids_gpu[lo:hi],
                pos_i32[lo:hi],
                scores_out=sc_buf,
                compress_ratio=cr,
                lat_pp=lat_pp,
                bt_width=self.bt_width,
                eff_max_c=eff_max_c,
                blk_max_out=bm_buf,
                cand_blk_ids=tile_cb,
                candidate_block_size=self.candidate_block_size,
            )
            cm_out = indexer_select_topk_and_candidates_sm120(
                sc_buf,
                self.mla_bt_gpu,
                self.row_seq_ids_gpu[lo:hi],
                pos_i32[lo:hi],
                shared_full_topk_buf=self.shared_full_topk_buf[lo:hi],
                compress_ratio=cr,
                lat_pp=lat_pp,
                mla_arena_base=self.mla_arena_base[kv_src],
                index_topk=self.index_topk,
                is_candidate_source=idx.is_candidate_source,
                candidates_mask=None,
                candidate_block_size=self.candidate_block_size,
                candidate_topk_blocks=self.candidate_topk_blocks,
                scores_already_masked=True,
                blk_max=bm_buf,
                cand_blk_ids=tile_cb,
                return_cand_blk_ids=True,
                cand_blk_ids_out=self.idx_cand_blks_buf[lo:hi] if idx.is_candidate_source else None,
            )
            if idx.is_candidate_source and cm_out is not None:
                has_cands = True
        if idx.is_candidate_source:
            return self.idx_cand_blks_buf[:rows] if has_cands else None
        return candidates_mask

    def _forward_backbone(
        self,
        *,
        rows: int,
        num_seqs: int,
        qsl_gpu: torch.Tensor,
        max_seq_len_bound: int,
        uniform_width: int,
        qsl_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        is_multimodal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        moe_spans = ()
        if (
            self.runtime_config.dsv41_stable_prefill and self.ep_plan is not None
            and qsl_np is not None and num_seqs > 1 and uniform_width == 0
            and max_seq_len_bound <= self.all_keys_bound
        ):
            # Packed prompts can select a different b12x plan than standalone prompts.
            moe_spans = tuple(
                slice(int(qsl_np[i]), int(qsl_np[i + 1])) for i in range(num_seqs)
                if qsl_np[i + 1] > qsl_np[i]
            )
        raw_toks = self.token_ids_gpu[:rows]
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

        self.h_stream_buf[0][:rows].copy_(emb.unsqueeze(1).expand(rows, 4, self.hidden_size))
        self.pre_mix_buf[0][:rows].zero_()
        self.pre_mix_buf[0][:rows, 0] = 1.0

        pos_i32 = self.positions_gpu[:rows]
        win_p = pos_i32[:, None] - 127 + self._w_offs_128[None, :]
        valid_win = win_p >= 0
        safe_wp = win_p.clamp(min=0)
        seq_ids_2d = self.row_seq_ids_gpu[:rows].to(torch.int64)[:, None]
        phys_swa_p = self.swa_bt_gpu[seq_ids_2d, (safe_wp // 128).to(torch.int64)]
        valid_swa = valid_win & (phys_swa_p > 0)
        base_swa_win_slots = phys_swa_p * 128 + (safe_wp % 128)
        swa_write_base = self.swa_write_slots_gpu[:rows]

        candidates_mask: torch.Tensor | None = None
        dspark_slot_idx = 0
        use_aux_overlap = (
            uniform_width == 1
            and self.runtime_config.enable_sm120_mhc_overlap
            and not self.dspark_enabled
        )
        use_sparse_splitk = (
            uniform_width > 0
            and rows <= 64
            and not self.runtime_config.dsv41_stable_prefill
        )
        main_stream = torch.cuda.current_stream(self.device)
        h_cur = self.h_stream_buf[0][:rows]
        x_norm = self.normed_buf[:rows]
        final_h = self.decode_hidden_gpu[:rows]
        num_layers = len(self.layers)
        x_norm_ready = False

        for lid, lw in enumerate(self.layers):
            pm_cur = self.pre_mix_buf[lid & 1][:rows]
            pm_nxt = self.pre_mix_buf[(lid + 1) & 1][:rows]

            if lw.engram is not None:
                self._run_engram_layer(
                    h_cur,
                    lw.engram,
                    rows=rows,
                    num_seqs=num_seqs,
                    qsl_gpu=qsl_gpu,
                    is_image_mask=is_image_mask,
                )
                x_norm_ready = False

            if self.dspark_enabled and lid in self.dspark_target_layers:
                assert self.dspark_aux_cat_buf is not None
                s_lo = dspark_slot_idx * self.hidden_size
                s_hi = s_lo + self.hidden_size
                self.dspark_aux_cat_buf[:rows, s_lo:s_hi].copy_(
                    h_cur.float().mean(dim=1).to(torch.bfloat16)
                )
                dspark_slot_idx += 1

            # --- Attention Sub-Block ---
            attn_pre = self.tmp_pre_buf[:rows]
            attn_post = self.tmp_post_buf[:rows]
            attn_comb = self.tmp_comb_buf[:rows]
            if use_aux_overlap:
                self.aux_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.aux_stream if use_aux_overlap else None):
                mhc_mixes_sinkhorn_sm120(
                    h_cur,
                    lw.hc_attn_fn_bf16,
                    lw.hc_attn_scale_f32,
                    lw.hc_attn_base_f32,
                    pre_out=attn_pre,
                    post_out=attn_post,
                    comb_out=attn_comb,
                    raw_proj_buf=self.mhc_proj_buf[:rows],
                    inv_rms_buf=self.mhc_inv_rms_buf[:rows],
                    mul_buf=self.mhc_mul_buf,
                    sqr_buf=self.mhc_sqr_buf,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                )

            if not x_norm_ready:
                mhc_pre_rmsnorm_sm120(
                    h_cur,
                    pm_cur,
                    lw.attn_norm_weight,
                    out=x_norm,
                    norm_eps=self.norm_eps,
                )

            cos_sin = self.comp_cos_sin_gpu if lw.compress_ratio > 0 else self.swa_cos_sin_gpu
            layer_swa_base = self.swa_arena_base[lw.arena_swa_layer_idx]
            topk_idxs = (
                self.swa_only_topk_buf[:rows]
                if lw.compress_ratio == 0
                else self.shared_full_topk_buf[:rows]
            )

            wqa_kv_out = self.wq_a_kv_buf[:rows]
            mxfp8_linear(x_norm, lw.wq_a_kv, out=wqa_kv_out)
            qr = self.qr_buf[:rows]
            fused_qkv_norm_rope_kvstore_swa_sm120(
                wqa_kv_out,
                lw.q_norm_weight,
                lw.kv_norm_weight,
                cos_sin,
                pos_i32,
                qr_out=qr,
                kv_arena=self.kv_arena,
                swa_write_base=swa_write_base,
                layer_swa_base=layer_swa_base,
                valid_swa=valid_swa,
                base_swa_win_slots=base_swa_win_slots,
                topk_dst=topk_idxs,
                q_lora_rank=self.q_lora_rank,
                head_dim=self.head_dim,
                rope_dim=64,
                eps=self.norm_eps,
            )

            qr_fp8, qr_sf = quantize_mxfp8_activations(qr)
            q_flat = self.q_buf[:rows].view(rows, -1)
            mxfp8_linear_from_quant(qr_fp8, qr_sf, lw.wq_b, out=q_flat)
            q = q_flat.view(rows, self.local_heads, self.head_dim)
            apply_rope_inplace_sm120(q, cos_sin, pos_i32, rope_dim=64, inverse=False)

            if lw.compress_ratio > 0 and (lw.compressor is not None or lw.indexer is not None):
                candidates_mask = self._run_compressor_and_indexer(
                    lw,
                    x_norm,
                    qr_fp8,
                    qr_sf,
                    rows=rows,
                    num_seqs=num_seqs,
                    qsl_gpu=qsl_gpu,
                    max_seq_len_bound=max_seq_len_bound,
                    uniform_width=uniform_width,
                    qsl_np=qsl_np,
                    pos_np=pos_np,
                    candidates_mask=candidates_mask,
                )

            attn_o = self.attn_out_buf[:rows]
            sparse_attn_sm120_forward(
                q,
                self.kv_arena,
                lw.attn_sink_f32,
                topk_idxs,
                out=attn_o,
                partial_acc=self.attn_partial_acc,
                partial_m=self.attn_partial_m,
                partial_l=self.attn_partial_l,
                sm_scale=self.sm_scale,
                use_splitk=use_sparse_splitk,
            )

            apply_rope_inplace_sm120(attn_o, cos_sin, pos_i32, rope_dim=64, inverse=True)
            o_lora = self.o_lora_buf[:rows]
            if self.o_local_groups == 1:
                mxfp8_linear(attn_o.view(rows, 4096), lw.wo_a_groups[0], out=o_lora)
            else:
                attn_g = attn_o.view(rows, self.o_local_groups, 4096)
                for g_i, wo_a_w in enumerate(lw.wo_a_groups):
                    glo = g_i * self.o_lora_rank
                    mxfp8_linear(attn_g[:, g_i, :].contiguous(), wo_a_w, out=o_lora[:, glo : glo + self.o_lora_rank])

            attn_local = self.sub_local_buf[:rows]
            mxfp8_linear(o_lora, lw.wo_b, out=attn_local)
            self._all_reduce_mhc_bf16(
                attn_local,
                h_cur,
                attn_post,
                attn_comb,
                attn_pre,
                lw.ffn_norm_weight,
                out=x_norm,
                wait_aux=use_aux_overlap,
                main_stream=main_stream,
            )

            # --- FFN / MoE Sub-Block ---
            ffn_post = self.tmp_post_buf[:rows]
            ffn_comb = self.tmp_comb_buf[:rows]
            if use_aux_overlap:
                self.aux_stream.wait_stream(main_stream)
            with torch.cuda.stream(self.aux_stream if use_aux_overlap else None):
                mhc_mixes_sinkhorn_sm120(
                    h_cur,
                    lw.hc_ffn_fn_bf16,
                    lw.hc_ffn_scale_f32,
                    lw.hc_ffn_base_f32,
                    pre_out=pm_nxt,
                    post_out=ffn_post,
                    comb_out=ffn_comb,
                    raw_proj_buf=self.mhc_proj_buf[:rows],
                    inv_rms_buf=self.mhc_inv_rms_buf[:rows],
                    mul_buf=self.mhc_mul_buf,
                    sqr_buf=self.mhc_sqr_buf,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                )
                sh_w13 = self.shared_w13_buf[:rows]
                mxfp8_linear(x_norm, lw.shared_w13, out=sh_w13)
                sh_inter = self.shared_inter_buf[:rows]
                swiglu_limit_from_fused_w13_sm120(sh_w13, out=sh_inter, swiglu_limit=self.swiglu_limit)
                shared_out = self.shared_out_buf[:rows]
                mxfp8_linear(sh_inter, lw.shared_w2, out=shared_out)

            # Routed experts (fused Triton sqrtsoftplus router + `b12x` MXFP4)
            tw, ti = dsv41_router_topk_sm120(
                x_norm,
                lw.gate_weight_bf16,
                lw.gate_bias_f32,
                top_k=lw.top_k,
                route_scale=self.routed_scaling_factor,
                out_weights=self.topk_weights_buf[:rows],
                out_indices=self.topk_ids_buf[:rows],
                logits_buf=self.router_logits_buf,
                gate_bias_vl_f32=lw.gate_bias_vl_f32 if is_image_mask is not None else None,
                is_image_mask=is_image_mask,
            )
            routed_out = self.moe_routed_buf[:rows]
            if self.ep_plan is not None:
                assert self.ep_replica_counts_gpu is not None
                assert self.ep_owner_ranks_gpu is not None
                assert self.ep_local_slots_gpu is not None
                ep_ti, ep_tw = ep_remap_topk_sm120(
                    ti,
                    tw,
                    self.ep_replica_counts_gpu,
                    self.ep_owner_ranks_gpu,
                    self.ep_local_slots_gpu,
                    local_rank=self.rank,
                    out_ids=self.ep_local_topk_ids_buf[:rows],
                    out_weights=self.ep_local_topk_weights_buf[:rows],
                )
                weights = lw.moe_weights
                if (
                    lid < len(self.staged_weights)
                    and qsl_np is not None
                    and rows >= self.runtime_config.dsv41_stage_min_rows
                ):
                    stage_local_experts(ep_ti, self.active_slots, self.mapped_pairs[lid], self.stage_pair)
                    weights = self.staged_weights[lid]
                if moe_spans:
                    for span in moe_spans:
                        self.moe_executor.run(
                            x_norm[span], weights, ep_tw[span], ep_ti[span], routed_out[span]
                        )
                else:
                    self.moe_executor.run(x_norm, weights, ep_tw, ep_ti, routed_out)
            else:
                self.moe_executor.run(x_norm, lw.moe_weights, tw, ti, routed_out)

            moe_local = self.sub_local_buf[:rows]
            if use_aux_overlap:
                main_stream.wait_stream(self.aux_stream)
            torch.add(shared_out, routed_out, out=moe_local)
            if lid + 1 < num_layers:
                next_lw = self.layers[lid + 1]
                if next_lw.engram is None:
                    self._all_reduce_mhc_bf16(
                        moe_local,
                        h_cur,
                        ffn_post,
                        ffn_comb,
                        pm_nxt,
                        next_lw.attn_norm_weight,
                        out=x_norm,
                    )
                    x_norm_ready = True
                else:
                    moe_red = self.sub_red_buf[:rows]
                    self._all_reduce_bf16(moe_local, moe_red)
                    mhc_post_collapse_rmsnorm_sm120(
                        moe_red,
                        h_cur,
                        ffn_post,
                        ffn_comb,
                        post_only=True,
                        norm_eps=self.norm_eps,
                    )
                    x_norm_ready = False
            else:
                self._all_reduce_mhc_bf16(
                    moe_local,
                    h_cur,
                    ffn_post,
                    ffn_comb,
                    pm_nxt,
                    self.final_norm_weight,
                    out=final_h,
                )

        if num_layers == 0:
            mhc_pre_rmsnorm_sm120(
                h_cur,
                self.pre_mix_buf[0][:rows],
                self.final_norm_weight,
                out=final_h,
                norm_eps=self.norm_eps,
            )
        main_x_out: torch.Tensor | None = None
        if self.dspark_enabled:
            assert self.dspark_aux_cat_buf is not None
            assert self.dspark_main_x_buf is not None
            assert self.dspark_main_proj is not None
            assert self.dspark_main_norm_weight is not None
            mx = self.dspark_main_x_buf[:rows]
            mxfp8_linear(self.dspark_aux_cat_buf[:rows], self.dspark_main_proj, out=mx)
            rmsnorm_bf16_sm120(mx, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx)
            main_x_out = mx
        return final_h, main_x_out

    def _sample_rows_into_argmax(
        self,
        hidden: torch.Tensor,
        sample_rows: torch.Tensor | None,
        num_sample: int,
        *,
        all_ranks: bool,
        return_local_logits: bool = False,
    ) -> torch.Tensor | None:
        sel = hidden if sample_rows is None else hidden.index_select(0, sample_rows)
        logits_bf16 = self.logits_bf16_buf[:num_sample]
        torch.matmul(sel, self.head_weight_bf16.t(), out=logits_bf16)
        self.argmax_channel.gather_top2_from_logits(
            logits_bf16,
            local_top2_vals_buf=self.local_top2_vals_buf[:num_sample],
            local_top2_ids_buf=self.local_top2_ids_buf[:num_sample],
            out_tokens=self.out_tokens_gpu[:num_sample],
            out_logprob_bits=self.out_logprobs_gpu[:num_sample],
            vocab_per_rank=self.vocab_per_rank,
            all_ranks=all_ranks,
        )
        return logits_bf16 if return_local_logits else None

    def _apply_stochastic_sampling(
        self,
        plan: StepPlanView,
        local_logits: torch.Tensor,
        num_sample: int,
        *,
        use_penalty: bool,
        use_logit_mask: bool,
        sample_slots_np: np.ndarray,
    ) -> None:
        if use_penalty and self._penalty_state is None:
            self._penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)
        full_ag = self.full_logits_ag_buf[:num_sample]
        self.shm_ag.all_gather(local_logits, output=full_ag)
        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=full_ag[:, : self.vocab_size],
            count=num_sample,
            vocab_size=self.vocab_size,
            world_size=1,
            tp_group=None,
            temp_np=self.samp_temps_cpu.numpy(),
            top_p_np=self.samp_top_p_cpu.numpy(),
            top_k_np=self.samp_top_k_cpu.numpy(),
            seed_np=self.samp_seeds_cpu.numpy(),
            temp_cpu=self.samp_temps_cpu,
            top_p_cpu=self.samp_top_p_cpu,
            top_k_cpu=self.samp_top_k_cpu,
            seed_cpu=self.samp_seeds_cpu,
            temp_gpu=self.samp_temps_gpu,
            top_p_gpu=self.samp_top_p_gpu,
            top_k_gpu=self.samp_top_k_gpu,
            seed_gpu=self.samp_seeds_gpu,
            out_tokens_gpu=self.out_tokens_gpu,
            out_logprobs_gpu=self.out_logprobs_gpu,
            use_penalty=use_penalty,
            penalty_state=self._penalty_state,
            sample_slots_np=sample_slots_np,
            slots_stage_np=self.samp_slots_cpu.numpy(),
            pres_stage_np=self.samp_pres_cpu.numpy(),
            freq_stage_np=self.samp_freq_cpu.numpy(),
            reset_stage_np=self.samp_reset_cpu.numpy(),
            slots_cpu=self.samp_slots_cpu,
            pres_cpu=self.samp_pres_cpu,
            freq_cpu=self.samp_freq_cpu,
            reset_cpu=self.samp_reset_cpu,
            slots_gpu=self.samp_slots_gpu,
            pres_gpu=self.samp_pres_gpu,
            freq_gpu=self.samp_freq_gpu,
            reset_gpu=self.samp_reset_gpu,
            use_logit_mask=use_logit_mask,
        )

    def _commit_decode_slot_state(self, num_seqs: int) -> None:
        s_idx = self.slots_gpu[:num_seqs]
        new_tok = self.out_tokens_gpu[:num_seqs, 0]
        prev_lb = self.lookback_gpu[:num_seqs]
        cur_tok = self.token_ids_gpu[:num_seqs]
        next_lb = torch.stack([prev_lb[:, 1], prev_lb[:, 2], cur_tok], dim=1)
        self.slot_last_tok_gpu.index_copy_(0, s_idx, new_tok)
        self.slot_lb_gpu.index_copy_(0, s_idx, next_lb)

    # -----------------------------------------------------------------------
    # Pure `torch.cuda.CUDAGraph` Decode Bucket Capture (Zero vLLM)
    # -----------------------------------------------------------------------

    def _capture_all_graphs(self) -> None:
        if not self.decode_buckets:
            return
        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=self.device)
        if self.runtime_config.dsv41_decode_clusters:
            from flashinfer.experimental.b12x.moe.fused_moe import _impl
            from xengine_worker.dsv41_capture import decode_cluster_limit

            with decode_cluster_limit(
                _impl._MAC_CACHE,
                torch.cuda.current_device(),
                self.runtime_config.dsv41_decode_clusters,
            ):
                self._capture_decode_graphs(graph_pool=graph_pool, capture_stream=capture_stream)
        else:
            self._capture_decode_graphs(graph_pool=graph_pool, capture_stream=capture_stream)
        self._capture_prefill_graphs(graph_pool=graph_pool, capture_stream=capture_stream)
        self._clean_graph_scratch()

    def _clean_graph_scratch(self) -> None:
        torch.cuda.synchronize(self.device)
        # Clean scratch page 0 across all SWA/MLA layers, DSpark scratch, and comp_even_state
        for s0 in self.swa_arena_base:
            self.kv_arena[s0 : s0 + 128].zero_()
        for m0, lat_pp in zip(self.mla_arena_base, self.mla_lat_per_page, strict=True):
            self.kv_arena[m0 : m0 + lat_pp].zero_()
        for d0 in self.dspark_scratch_arena_base:
            self.kv_arena[d0 : d0 + self._dspark_scratch_stride].zero_()
        for kc in self.indexer_k_cache:
            kc[0].zero_()
        for ks in self.indexer_k_scale:
            ks[0].zero_()
        self.comp_even_state[:, 0].zero_()
        self.comp_even_state[:, 0, :, 1, :].fill_(-1.0e30)
        self.mla_bt_gpu[self._dummy_seq_id].zero_()
        self.swa_bt_gpu[self._dummy_seq_id].zero_()
        self.lookback_gpu[self._dummy_seq_id].fill_(-1)
        dist.barrier(group=self.exchange_group)

    def _capture_prefill_graphs(
        self,
        *,
        graph_pool: Any,
        capture_stream: torch.cuda.Stream,
    ) -> None:
        if not self.prefill_graph_tier_specs:
            return
        torch.cuda.synchronize(self.device)
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        free_t = torch.tensor([free_bytes], dtype=torch.int64, device="cpu")
        dist.all_reduce(free_t, op=dist.ReduceOp.MIN, group=self.exchange_group)
        min_free = int(free_t[0])
        if min_free < 1024 * 1024 * 1024:
            return
        max_rows_cap = self.max_step_tokens if min_free >= 3 * 1024 * 1024 * 1024 else 512
        tier_specs = plan_prefill_graph_tiers(
            max_step_tokens=self.max_step_tokens,
            all_keys_bound=self.all_keys_bound,
            decode_graph_max_seq_len=self.decode_graph_max_seq_len,
            long_decode_tiers=self.long_decode_tier_specs,
            dspark_enabled=self.dspark_enabled,
            max_prefill_rows_cap=max_rows_cap,
        )
        if not tier_specs:
            return

        def _stage_dummy_prefill(rows: int, bound: int) -> None:
            self.token_ids_gpu[:rows].fill_(1)
            self.positions_gpu[:rows].copy_(
                torch.arange(rows, dtype=torch.int32, device=self.device) % max(1, min(rows, bound))
            )
            self.row_seq_ids_gpu[:rows].zero_()
            self.row_comp_slots_gpu[:rows].zero_()
            self.swa_write_slots_gpu[:rows].zero_()
            self.mla_write_pages_gpu[:rows].zero_()
            self.query_start_loc_gpu[0].zero_()
            self.query_start_loc_gpu[1 : self.max_seqs + 1].fill_(rows)
            self.mla_bt_gpu[: self.max_seqs + 1].zero_()
            self.swa_bt_gpu[: self.max_seqs + 1].zero_()
            self.lookback_gpu[: self.max_seqs + 1].fill_(-1)

        def _run_prefill_bucket(rows: int, bound: int) -> None:
            self._forward_backbone(
                rows=rows,
                num_seqs=self.max_seqs,
                qsl_gpu=self.query_start_loc_gpu[: self.max_seqs + 1],
                max_seq_len_bound=bound,
                uniform_width=0,
            )

        with torch.cuda.stream(capture_stream):
            warmed_rows: set[int] = set()
            for tier_len, row_buckets in tier_specs:
                for rb in row_buckets:
                    if rb not in warmed_rows or rb == max(row_buckets):
                        _stage_dummy_prefill(rb, tier_len)
                        _run_prefill_bucket(rb, tier_len)
                        warmed_rows.add(rb)
        capture_stream.synchronize()
        dist.barrier(group=self.exchange_group)

        for tier_len, row_buckets in tier_specs:
            tier_graphs: dict[int, torch.cuda.CUDAGraph] = {}
            for rb in reversed(row_buckets):
                _stage_dummy_prefill(rb, tier_len)
                g_pre = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_pre, pool=graph_pool, stream=capture_stream):
                    _run_prefill_bucket(rb, tier_len)
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)
                tier_graphs[rb] = g_pre
            self.prefill_graph_tiers.append((tier_len, tier_graphs))

        # Prime the default stream's caching allocator and long-context tiled indexer
        # path so eager fallback chunks never pay a first-use latency spike during serving.
        eager_warm_rows = min(self.max_step_tokens, max_rows_cap)
        eager_warm_bound = min(self.max_model_len, 65536)
        _stage_dummy_prefill(eager_warm_rows, eager_warm_bound)
        _run_prefill_bucket(eager_warm_rows, eager_warm_bound)
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.exchange_group)

    def _capture_decode_graphs(
        self,
        *,
        graph_pool: Any | None = None,
        capture_stream: torch.cuda.Stream | None = None,
    ) -> None:
        if not self.decode_buckets:
            return
        if graph_pool is None:
            graph_pool = torch.cuda.graph_pool_handle()
        if capture_stream is None:
            capture_stream = torch.cuda.Stream(device=self.device)
        max_b = max(self.decode_buckets)
        self.token_ids_gpu[:max_b].fill_(1)
        self.positions_gpu[:max_b].fill_(1)
        self.row_seq_ids_gpu[:max_b].copy_(torch.arange(max_b, dtype=torch.int32, device=self.device))
        self.row_comp_slots_gpu[:max_b].zero_()
        self.swa_write_slots_gpu[:max_b].zero_()
        self.mla_write_pages_gpu[:max_b].zero_()
        self.lookback_gpu[:max_b].fill_(-1)
        self.mla_bt_gpu[:max_b].zero_()
        self.swa_bt_gpu[:max_b].zero_()

        # Eager warmup for decode buckets (short + long context tiers)
        def _run_bucket(b: int, max_seq_bound: int) -> None:
            hidden, mx = self._forward_backbone(
                rows=b,
                num_seqs=b,
                qsl_gpu=self.decode_qsl_gpu[: b + 1],
                max_seq_len_bound=max_seq_bound,
                uniform_width=1,
            )
            if self.dspark_drafter is not None and mx is not None:
                self.dspark_drafter.store_context_kv_graphed(
                    b, mx, ctx_slots=self.swa_write_slots_gpu[:b]
                )
            self._sample_rows_into_argmax(hidden, None, b, all_ranks=True, return_local_logits=False)

        capture_all_keys = not self.dspark_enabled and 0 < self.all_keys_bound < self.decode_graph_max_seq_len
        with torch.cuda.stream(capture_stream):
            for b in self.decode_buckets:
                if capture_all_keys:
                    _run_bucket(b, self.all_keys_bound)
                _run_bucket(b, self.decode_graph_max_seq_len)
            for tier_len, tier_buckets in self.long_decode_tier_specs:
                _run_bucket(max(tier_buckets), tier_len)
        capture_stream.synchronize()
        dist.barrier(group=self.exchange_group)

        for b in reversed(self.decode_buckets):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                _run_bucket(b, self.decode_graph_max_seq_len)
            capture_stream.synchronize()
            dist.barrier(group=self.exchange_group)
            self.decode_graphs[b] = g
            if capture_all_keys:
                all_keys = torch.cuda.CUDAGraph()
                with torch.cuda.graph(all_keys, pool=graph_pool, stream=capture_stream):
                    _run_bucket(b, self.all_keys_bound)
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)
                self.all_keys_graphs[b] = all_keys
        for tier_len, tier_buckets in self.long_decode_tier_specs:
            tier_graphs: dict[int, torch.cuda.CUDAGraph] = {}
            for b in reversed(tier_buckets):
                g_long = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_long, pool=graph_pool, stream=capture_stream):
                    _run_bucket(b, tier_len)
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)
                tier_graphs[b] = g_long
            self.long_decode_tiers.append((tier_len, tier_graphs))
        if self.long_decode_tiers:
            self.long_decode_graphs = self.long_decode_tiers[0][1]

        has_verify = (
            self.spec_method != "none"
            and self.num_spec_tokens > 0
            and not self.runtime_config.disable_verify_graphs
        )
        if has_verify:
            width = self.num_spec_tokens + 1
            max_v_rows = min(256, self.max_step_tokens)
            verify_buckets = [b for b in self.decode_buckets if b * width <= max_v_rows]
            for vb in verify_buckets:
                rows = vb * width
                self.token_ids_gpu[:rows].zero_()
                self.positions_gpu[:rows].copy_(
                    torch.arange(rows, dtype=torch.int32, device=self.device) % width
                )
                self.lookback_gpu[:vb].fill_(-1)
                self.row_seq_ids_gpu[:rows].copy_(
                    torch.arange(vb, dtype=torch.int32, device=self.device)[:, None]
                    .expand(vb, width)
                    .reshape(-1)
                )
                self.row_comp_slots_gpu[:rows].zero_()
                self.swa_write_slots_gpu[:rows].zero_()
                self.mla_write_pages_gpu[:rows].zero_()
                self.mla_bt_gpu[:vb].zero_()
                self.swa_bt_gpu[:vb].zero_()

                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        vh, _ = self._forward_backbone(
                            rows=rows,
                            num_seqs=vb,
                            qsl_gpu=self.verify_qsl_gpu[: vb + 1],
                            max_seq_len_bound=self.decode_graph_max_seq_len,
                            uniform_width=width,
                        )
                        self._sample_rows_into_argmax(vh, None, rows, all_ranks=True)
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)

                vg = torch.cuda.CUDAGraph()
                v_mx: torch.Tensor | None = None
                with torch.cuda.graph(vg, pool=graph_pool, stream=capture_stream):
                    vh, v_mx = self._forward_backbone(
                        rows=rows,
                        num_seqs=vb,
                        qsl_gpu=self.verify_qsl_gpu[: vb + 1],
                        max_seq_len_bound=self.decode_graph_max_seq_len,
                        uniform_width=width,
                    )
                    self._sample_rows_into_argmax(vh, None, rows, all_ranks=True)
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)
                self.verify_graphs[vb] = vg
                self.verify_graph_main_x[vb] = v_mx

            for tier_len, long_v_buckets in plan_long_verify_tiers(
                self.long_decode_tier_specs, verify_buckets
            ):
                tier_vgraphs: dict[int, torch.cuda.CUDAGraph] = {}
                for vb in long_v_buckets:
                    rows = vb * width
                    self.token_ids_gpu[:rows].zero_()
                    self.positions_gpu[:rows].copy_(
                        torch.arange(rows, dtype=torch.int32, device=self.device) % width
                    )
                    self.lookback_gpu[:vb].fill_(-1)
                    self.row_seq_ids_gpu[:rows].copy_(
                        torch.arange(vb, dtype=torch.int32, device=self.device)[:, None]
                        .expand(vb, width)
                        .reshape(-1)
                    )
                    self.row_comp_slots_gpu[:rows].zero_()
                    self.swa_write_slots_gpu[:rows].zero_()
                    self.mla_write_pages_gpu[:rows].zero_()
                    self.mla_bt_gpu[:vb].zero_()
                    self.swa_bt_gpu[:vb].zero_()

                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            vh, _ = self._forward_backbone(
                                rows=rows,
                                num_seqs=vb,
                                qsl_gpu=self.verify_qsl_gpu[: vb + 1],
                                max_seq_len_bound=tier_len,
                                uniform_width=width,
                            )
                            self._sample_rows_into_argmax(vh, None, rows, all_ranks=True)
                    capture_stream.synchronize()
                    dist.barrier(group=self.exchange_group)

                    vg_long = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(vg_long, pool=graph_pool, stream=capture_stream):
                        vh, _ = self._forward_backbone(
                            rows=rows,
                            num_seqs=vb,
                            qsl_gpu=self.verify_qsl_gpu[: vb + 1],
                            max_seq_len_bound=tier_len,
                            uniform_width=width,
                        )
                        self._sample_rows_into_argmax(vh, None, rows, all_ranks=True)
                    capture_stream.synchronize()
                    dist.barrier(group=self.exchange_group)
                    tier_vgraphs[vb] = vg_long
                self.long_verify_tiers.append((tier_len, tier_vgraphs))
            if self.long_verify_tiers:
                self.long_verify_graphs = self.long_verify_tiers[0][1]

        if self.dspark_drafter is not None:
            self.dspark_drafter.capture_graphs(graph_pool, capture_stream)

        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.exchange_group)

    # -----------------------------------------------------------------------
    # StepRunner Protocol (`launch`, `finish`, `execute`, `execute_kv_transfer`)
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def encode_multimodal(self, plan: StepPlanView, header: StepHeader) -> int:
        req_slot = int(header.num_seqs)
        path_len = int(header.num_encoder_tokens)
        cached_prefix = int(header.num_sample_rows)
        if path_len == 0:
            self._slot_mm_states.pop(req_slot, None)
            self._slot_mm_fresh.discard(req_slot)
            return 1
        if self.vision_tower is None:
            raise RuntimeError(
                "received StepOpcode::EncodeMultimodal on a text-only DeepSeekV41Sm120StepRunner"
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

    @torch.inference_mode()
    def execute(
        self, plan: StepPlanView, header: StepHeader
    ) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    @torch.inference_mode()
    def launch(
        self, plan: StepPlanView, header: StepHeader
    ) -> _Sm120LaunchedStep | None:
        num_seqs = int(header.num_seqs)
        total_tokens = int(header.num_encoder_tokens)
        num_sample = int(header.num_sample_rows)
        if total_tokens == 0 or num_seqs == 0:
            return None
        parity = int(header.step_id) & 1

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        seq_lens_np = plan.seq_lens(num_seqs)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        prev_win_np = plan.engram_prev_window(num_seqs)
        sample_rows_np = plan.sample_row_indices(num_sample)

        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.bt_width]

        is_spec_step = header.is_dspark_verify != 0 or (
            self.spec_method == "ngram"
            and self.num_spec_tokens > 0
            and (header.flags & STEP_FLAG_DECODE_ONLY) != 0
        )
        is_decode = (header.flags & STEP_FLAG_DECODE_ONLY) != 0 and not is_spec_step
        is_sampling = (header.flags & STEP_FLAG_SAMPLING) != 0
        is_penalty = (header.flags & STEP_FLAG_PENALTY) != 0
        is_logit_mask = (header.flags & STEP_FLAG_LOGIT_MASK) != 0
        is_multimodal = (header.flags & STEP_FLAG_MULTIMODAL) != 0
        use_dev_tok = is_decode and (header.flags & STEP_FLAG_DEVICE_TOKENS) != 0

        max_s_len = int(seq_lens_np.max())
        width = self.num_spec_tokens + 1
        q_lens = q_start_np[1:] - q_start_np[:-1]
        is_uniform_verify = bool(
            total_tokens == num_seqs * width and np.all(q_lens == width)
        )

        v_bucket = 0
        verify_graph_obj: torch.cuda.CUDAGraph | None = None
        is_ragged_verify = False
        if (
            is_spec_step
            and (self.verify_graphs or self.long_verify_tiers)
            and num_sample == total_tokens
            and not is_sampling
        ):
            for tier_len, tier_vgraphs in (
                (self.decode_graph_max_seq_len, self.verify_graphs),
                *self.long_verify_tiers,
            ):
                if not tier_vgraphs or max_s_len > tier_len:
                    continue
                cand_vb = min((b for b in tier_vgraphs if b >= num_seqs), default=0)
                if cand_vb <= 0:
                    break
                if is_uniform_verify:
                    v_bucket = cand_vb
                    verify_graph_obj = tier_vgraphs[cand_vb]
                    break
                if can_use_ragged_verify_graph(
                    q_start_np=q_start_np,
                    q_lens=q_lens,
                    pos_np=pos_np,
                    seq_lens_np=seq_lens_np,
                    sample_rows_np=sample_rows_np,
                    total_tokens=total_tokens,
                    width=width,
                    max_seq_len=tier_len,
                    bt_width=self.bt_width,
                ):
                    v_bucket = cand_vb
                    verify_graph_obj = tier_vgraphs[cand_vb]
                    is_ragged_verify = True
                    break

        decode_bucket = 0
        decode_graph_obj: torch.cuda.CUDAGraph | None = None
        if is_decode and self.decode_graphs and num_seqs <= self.max_graph_bucket:
            cand = select_decode_bucket(num_seqs, max(self.decode_graphs))
            if max_s_len <= self.all_keys_bound and cand in self.all_keys_graphs:
                decode_bucket = cand
                decode_graph_obj = self.all_keys_graphs[cand]
            elif max_s_len <= self.decode_graph_max_seq_len and cand in self.decode_graphs:
                decode_bucket = cand
                decode_graph_obj = self.decode_graphs[cand]
            elif self.long_decode_tiers:
                decode_bucket, decode_graph_obj = select_tiered_graph(
                    self.long_decode_tiers,
                    seq_len=max_s_len,
                    num_seqs=num_seqs,
                )

        self._h2d_done_event.synchronize()
        self.start_events[parity].record()

        if decode_bucket > 0:
            bucket = decode_bucket
            self.slots_cpu[:num_seqs].numpy()[:] = slot_np.astype(np.int64)
            self.slots_gpu[:num_seqs].copy_(self.slots_cpu[:num_seqs], non_blocking=True)

            pos_i64 = pos_np.astype(np.int64)
            active_mla_pt = (pt_np[slot_np, :] + 1).astype(np.int32)
            swa_pt = (
                self._swa_pool.map_active_windows(active_mla_pt, pos_i64, pos_i64)
                if self._swa_pool is not None
                else active_mla_pt
            )

            mla_bt_np = self.mla_bt_cpu[:bucket].numpy()
            mla_bt_np[:num_seqs] = active_mla_pt
            if bucket > num_seqs:
                mla_bt_np[num_seqs:bucket] = 0

            swa_bt_np = self.swa_bt_cpu[:bucket].numpy()
            swa_bt_np[:num_seqs] = swa_pt
            if bucket > num_seqs:
                swa_bt_np[num_seqs:bucket] = 0

            if not use_dev_tok:
                lb_np = self.lookback_cpu[:bucket].numpy()
                lb_np[:num_seqs] = prev_win_np
                if bucket > num_seqs:
                    lb_np[num_seqs:bucket] = -1
                tok_c = self.token_ids_cpu[:bucket].numpy()
                tok_c[:num_seqs] = tok_np
                if bucket > num_seqs:
                    tok_c[num_seqs:bucket] = 0

            pos_c = self.positions_cpu[:bucket].numpy()
            pos_c[:num_seqs] = pos_np
            if bucket > num_seqs:
                pos_c[num_seqs:bucket] = 0

            self.row_seq_ids_cpu[:bucket].numpy()[:] = np.arange(bucket, dtype=np.int32)
            cs_c = self.row_comp_slots_cpu[:bucket].numpy()
            cs_c[:num_seqs] = slot_np.astype(np.int64) + 1
            if bucket > num_seqs:
                cs_c[num_seqs:bucket] = 0

            c_hi = np.clip(pos_i64 // 128, 0, self.bt_width - 1)
            mla_vb_tok = active_mla_pt[np.arange(num_seqs), c_hi].astype(np.int64)
            swa_vb_tok = swa_pt[np.arange(num_seqs), c_hi].astype(np.int64)
            sw_c = self.swa_write_slots_cpu[:bucket].numpy()
            sw_c[:num_seqs] = np.where(swa_vb_tok > 0, swa_vb_tok * 128 + (pos_i64 % 128), 0)
            if bucket > num_seqs:
                sw_c[num_seqs:bucket] = 0

            mw_c = self.mla_write_pages_cpu[:bucket].numpy()
            mw_c[:num_seqs] = mla_vb_tok
            if bucket > num_seqs:
                mw_c[num_seqs:bucket] = 0

            self.mla_bt_gpu[:bucket].copy_(self.mla_bt_cpu[:bucket], non_blocking=True)
            self.swa_bt_gpu[:bucket].copy_(self.swa_bt_cpu[:bucket], non_blocking=True)
            if use_dev_tok:
                s_idx = self.slots_gpu[:num_seqs]
                torch.index_select(self.slot_last_tok_gpu, 0, s_idx, out=self.token_ids_gpu[:num_seqs])
                torch.index_select(self.slot_lb_gpu, 0, s_idx, out=self.lookback_gpu[:num_seqs])
                if bucket > num_seqs:
                    self.token_ids_gpu[num_seqs:bucket].zero_()
                    self.lookback_gpu[num_seqs:bucket].fill_(-1)
            else:
                self.lookback_gpu[:bucket].copy_(self.lookback_cpu[:bucket], non_blocking=True)
                self.token_ids_gpu[:bucket].copy_(self.token_ids_cpu[:bucket], non_blocking=True)
            self.positions_gpu[:bucket].copy_(self.positions_cpu[:bucket], non_blocking=True)
            self.row_seq_ids_gpu[:bucket].copy_(self.row_seq_ids_cpu[:bucket], non_blocking=True)
            self.row_comp_slots_gpu[:bucket].copy_(self.row_comp_slots_cpu[:bucket], non_blocking=True)
            self.swa_write_slots_gpu[:bucket].copy_(self.swa_write_slots_cpu[:bucket], non_blocking=True)
            self.mla_write_pages_gpu[:bucket].copy_(self.mla_write_pages_cpu[:bucket], non_blocking=True)
            self._h2d_done_event.record()

            assert decode_graph_obj is not None
            self.exec_auditor.record_graph_step(
                phase="decode",
                num_tokens=num_seqs,
                bucket=bucket,
                used_graph=True,
            )
            decode_graph_obj.replay()
            if is_sampling:
                local_bf16 = self.logits_bf16_buf[:num_seqs]
                torch.matmul(self.decode_hidden_gpu[:num_seqs], self.head_weight_bf16.t(), out=local_bf16)
                self._apply_stochastic_sampling(
                    plan,
                    local_bf16,
                    num_seqs,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=slot_np,
                )
            self._commit_decode_slot_state(num_seqs)
            if self.is_result_rank:
                self.out_tokens_cpu[parity, :num_seqs].copy_(self.out_tokens_gpu[:num_seqs], non_blocking=True)
                self.out_logprobs_cpu[parity, :num_seqs].copy_(self.out_logprobs_gpu[:num_seqs], non_blocking=True)
            self.end_events[parity].record()
            return _Sm120LaunchedStep(
                parity=parity,
                num_out=num_seqs,
                sample_slots_out=[int(slot_np[i]) for i in range(num_seqs)],
            )

        if verify_graph_obj is not None and v_bucket > 0:
            rows = v_bucket * width
            pos_i64 = pos_np.astype(np.int64)
            if is_ragged_verify:
                seq_slots_np = slot_np[q_start_np[:num_seqs]]
                p_min = pos_i64[q_start_np[:num_seqs]]
                p_max = pos_i64[q_start_np[1:] - 1]
            else:
                seq_slots_np = slot_np[0:total_tokens:width]
                p_min = pos_i64[0:total_tokens:width]
                p_max = pos_i64[width - 1 : total_tokens : width]

            active_mla_pt = (pt_np[seq_slots_np, :] + 1).astype(np.int32)
            swa_pt = (
                self._swa_pool.map_active_windows(active_mla_pt, p_min, p_max)
                if self._swa_pool is not None
                else active_mla_pt
            )

            mla_bt_np = self.mla_bt_cpu[:v_bucket].numpy()
            mla_bt_np[:num_seqs] = active_mla_pt
            if v_bucket > num_seqs:
                mla_bt_np[num_seqs:v_bucket] = 0

            swa_bt_np = self.swa_bt_cpu[:v_bucket].numpy()
            swa_bt_np[:num_seqs] = swa_pt
            if v_bucket > num_seqs:
                swa_bt_np[num_seqs:v_bucket] = 0

            lb_np = self.lookback_cpu[:v_bucket].numpy()
            lb_np[:num_seqs] = prev_win_np
            if v_bucket > num_seqs:
                lb_np[num_seqs:v_bucket] = -1

            tok_c = self.token_ids_cpu[:rows].numpy()
            pos_c = self.positions_cpu[:rows].numpy()
            rs_c = self.row_seq_ids_cpu[:rows].numpy()
            cs_c = self.row_comp_slots_cpu[:rows].numpy()
            sw_c = self.swa_write_slots_cpu[:rows].numpy()
            mw_c = self.mla_write_pages_cpu[:rows].numpy()

            tok_c[:] = 0
            pos_c[:] = 0
            rs_c[:] = np.repeat(np.arange(v_bucket, dtype=np.int32), width)
            cs_c[:] = 0
            sw_c[:] = 0
            mw_c[:] = 0

            c_cols_tok = np.clip(pos_i64 // 128, 0, self.bt_width - 1)
            mla_vb_all = (pt_np[slot_np, c_cols_tok] + 1).astype(np.int64)
            swa_vb_all = (
                self._swa_pool.lookup(mla_vb_all.astype(np.int32)).astype(np.int64)
                if self._swa_pool is not None
                else mla_vb_all
            )
            sw_all = np.where(swa_vb_all > 0, swa_vb_all * 128 + (pos_i64 % 128), 0)

            if is_ragged_verify:
                real_rows_np = self._verify_real_rows_cpu[:total_tokens].numpy()
                w_cur = 0
                for s_i in range(num_seqs):
                    src_s = int(q_start_np[s_i])
                    src_e = int(q_start_np[s_i + 1])
                    ql = src_e - src_s
                    dst_s = s_i * width
                    tok_c[dst_s : dst_s + ql] = tok_np[src_s:src_e]
                    pos_c[dst_s : dst_s + ql] = pos_np[src_s:src_e]
                    cs_c[dst_s : dst_s + ql] = int(seq_slots_np[s_i]) + 1
                    sw_c[dst_s : dst_s + ql] = sw_all[src_s:src_e]
                    mw_c[dst_s : dst_s + ql] = mla_vb_all[src_s:src_e]
                    if ql < width:
                        last_p = int(pos_np[src_e - 1])
                        for p_off in range(1, width - ql + 1):
                            pos_c[dst_s + ql + p_off - 1] = last_p + p_off
                    for j in range(ql):
                        real_rows_np[w_cur + j] = dst_s + j
                    w_cur += ql
                self._verify_real_rows_gpu[:total_tokens].copy_(
                    self._verify_real_rows_cpu[:total_tokens], non_blocking=True
                )
            else:
                tok_c[:total_tokens] = tok_np
                pos_c[:total_tokens] = pos_np
                cs_c[:total_tokens] = slot_np.astype(np.int64) + 1
                sw_c[:total_tokens] = sw_all
                mw_c[:total_tokens] = mla_vb_all

            use_fused_spec = (
                self.dspark_drafter is not None
                and self.runtime_config.enable_fused_spec_graph
                and self.dspark_drafter.has_fused_post_verify_graph(v_bucket)
            )
            max_ctx_v = min(self.max_model_len, pt_np.shape[1] * 128)
            if use_fused_spec:
                assert self.dspark_drafter is not None
                meta_np = self.dspark_drafter.spec_seq_meta_cpu[:v_bucket].numpy()
                meta_np[:num_seqs, 0] = q_lens.astype(np.int64)
                meta_np[:num_seqs, 1] = max_ctx_v
                if v_bucket > num_seqs:
                    meta_np[num_seqs:v_bucket, :] = 0
                self.dspark_drafter.spec_seq_meta_gpu[:v_bucket].copy_(
                    self.dspark_drafter.spec_seq_meta_cpu[:v_bucket], non_blocking=True
                )

            self.mla_bt_gpu[:v_bucket].copy_(self.mla_bt_cpu[:v_bucket], non_blocking=True)
            self.swa_bt_gpu[:v_bucket].copy_(self.swa_bt_cpu[:v_bucket], non_blocking=True)
            self.lookback_gpu[:v_bucket].copy_(self.lookback_cpu[:v_bucket], non_blocking=True)
            self.token_ids_gpu[:rows].copy_(self.token_ids_cpu[:rows], non_blocking=True)
            self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
            self.row_seq_ids_gpu[:rows].copy_(self.row_seq_ids_cpu[:rows], non_blocking=True)
            self.row_comp_slots_gpu[:rows].copy_(self.row_comp_slots_cpu[:rows], non_blocking=True)
            self.swa_write_slots_gpu[:rows].copy_(self.swa_write_slots_cpu[:rows], non_blocking=True)
            self.mla_write_pages_gpu[:rows].copy_(self.mla_write_pages_cpu[:rows], non_blocking=True)
            self._h2d_done_event.record()

            self.exec_auditor.record_graph_step(
                phase="verify",
                num_tokens=total_tokens,
                bucket=v_bucket,
                used_graph=True,
            )
            verify_graph_obj.replay()
            if use_fused_spec:
                assert self.dspark_drafter is not None
                self.dspark_drafter.post_verify_draft_graphs[v_bucket].replay()
                if self.is_result_rank:
                    v_copy_rows = num_seqs * width
                    self.out_tokens_cpu[parity, :v_copy_rows].copy_(
                        self.out_tokens_gpu[:v_copy_rows], non_blocking=True
                    )
                    self.out_logprobs_cpu[parity, :v_copy_rows].copy_(
                        self.out_logprobs_gpu[:v_copy_rows], non_blocking=True
                    )
                    self.dspark_drafter.spec_acc_lens_cpu[parity, :num_seqs].copy_(
                        self.dspark_drafter.spec_acc_lens_gpu[:num_seqs], non_blocking=True
                    )
                    self.dspark_drafter.draft_out_tokens_pinned[parity, :, :num_seqs].copy_(
                        self.dspark_drafter.draft_out_tokens_gpu[:, :num_seqs, 0],
                        non_blocking=True,
                    )
                self.end_events[parity].record()
                return _Sm120LaunchedStep(
                    parity=parity,
                    num_out=num_sample,
                    sample_slots_out=[],
                    is_spec_step=True,
                    fused_spec_ctx=_Sm120FusedSpecRoundContext(
                        num_seqs=num_seqs,
                        width=width,
                        max_ctx=max_ctx_v,
                        seq_slots_np=seq_slots_np.copy(),
                        pos_starts_np=p_min.copy(),
                    ),
                )

            raw_mx = self.verify_graph_main_x.get(v_bucket)
            if is_ragged_verify:
                real_r = self._verify_real_rows_gpu[:total_tokens]
                main_x_out = raw_mx.index_select(0, real_r) if raw_mx is not None else None
                self.out_tokens_cpu[parity, :num_sample].copy_(
                    self.out_tokens_gpu.index_select(0, real_r), non_blocking=True
                )
                self.out_logprobs_cpu[parity, :num_sample].copy_(
                    self.out_logprobs_gpu.index_select(0, real_r), non_blocking=True
                )
            else:
                main_x_out = raw_mx[:total_tokens] if raw_mx is not None else None
                self.out_tokens_cpu[parity, :num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self.out_logprobs_cpu[parity, :num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )
            self.end_events[parity].record()
            return _Sm120LaunchedStep(
                parity=parity,
                num_out=num_sample,
                sample_slots_out=[],
                is_spec_step=True,
                num_sample=num_sample,
                sample_rows_np=sample_rows_np.copy(),
                slot_np=slot_np.copy(),
                tok_np=tok_np.copy(),
                pos_np=pos_np.copy(),
                q_start_np=q_start_np.copy(),
                pt_np=pt_np.copy(),
                main_x_out=main_x_out,
            )

        # General varlen prefill / chunked prefill / APC / mixed / long-context decode step
        seq_slots_np = slot_np[q_start_np[:num_seqs]]
        pos_i64 = pos_np.astype(np.int64)
        p_min = pos_i64[q_start_np[:num_seqs]]
        p_max = pos_i64[q_start_np[1 : num_seqs + 1] - 1]
        active_mla_pt = (pt_np[seq_slots_np, :] + 1).astype(np.int32)
        swa_pt = (
            self._swa_pool.map_active_windows(active_mla_pt, p_min, p_max)
            if self._swa_pool is not None
            else active_mla_pt
        )

        prefill_bucket = 0
        prefill_graph_obj: torch.cuda.CUDAGraph | None = None
        if (
            not is_decode
            and not is_multimodal
            and self.prefill_graph_tiers
            and not self.runtime_config.dsv41_stable_prefill
            and not self.runtime_config.dsv41_pxb_prefill
        ):
            prefill_bucket, prefill_graph_obj = select_prefill_graph(
                self.prefill_graph_tiers,
                seq_len=max_s_len,
                num_tokens=total_tokens,
            )

        self.mla_bt_cpu[:num_seqs].numpy()[:] = active_mla_pt
        self.swa_bt_cpu[:num_seqs].numpy()[:] = swa_pt
        if not use_dev_tok:
            self.lookback_cpu[:num_seqs].numpy()[:] = prev_win_np
            np.copyto(self.token_ids_cpu[:total_tokens].numpy(), tok_np)
        np.copyto(self.positions_cpu[:total_tokens].numpy(), pos_np)
        np.copyto(self.query_start_loc_cpu[: num_seqs + 1].numpy(), q_start_np)

        rs_np = self.row_seq_ids_cpu[:total_tokens].numpy()
        for s_i in range(num_seqs):
            rs_np[int(q_start_np[s_i]) : int(q_start_np[s_i + 1])] = s_i
        self.row_comp_slots_cpu[:total_tokens].numpy()[:] = slot_np.astype(np.int64) + 1

        c_cols_tok = np.clip(pos_i64 // 128, 0, self.bt_width - 1)
        mla_vb_tok = (pt_np[slot_np, c_cols_tok] + 1).astype(np.int64)
        swa_vb_tok = (
            self._swa_pool.lookup(mla_vb_tok.astype(np.int32)).astype(np.int64)
            if self._swa_pool is not None
            else mla_vb_tok
        )
        self.swa_write_slots_cpu[:total_tokens].numpy()[:] = np.where(
            swa_vb_tok > 0, swa_vb_tok * 128 + (pos_i64 % 128), 0
        )
        self.mla_write_pages_cpu[:total_tokens].numpy()[:] = mla_vb_tok

        stage_rows = prefill_bucket if prefill_graph_obj is not None else total_tokens
        if prefill_graph_obj is not None:
            if num_seqs < self.max_seqs:
                self.query_start_loc_cpu[num_seqs + 1 : self.max_seqs + 1].fill_(total_tokens)
            if stage_rows > total_tokens:
                self.token_ids_cpu[total_tokens:stage_rows].zero_()
                self.positions_cpu[total_tokens:stage_rows].zero_()
                self.row_seq_ids_cpu[total_tokens:stage_rows].fill_(self._dummy_seq_id)
                self.row_comp_slots_cpu[total_tokens:stage_rows].zero_()
                self.swa_write_slots_cpu[total_tokens:stage_rows].zero_()
                self.mla_write_pages_cpu[total_tokens:stage_rows].zero_()

        if num_sample > 0 and not is_decode:
            self.sample_rows_cpu[:num_sample].numpy()[:] = sample_rows_np.astype(np.int64)
            self.sample_rows_gpu[:num_sample].copy_(self.sample_rows_cpu[:num_sample], non_blocking=True)

        self.mla_bt_gpu[:num_seqs].copy_(self.mla_bt_cpu[:num_seqs], non_blocking=True)
        self.swa_bt_gpu[:num_seqs].copy_(self.swa_bt_cpu[:num_seqs], non_blocking=True)
        if is_decode:
            self.slots_cpu[:num_seqs].numpy()[:] = seq_slots_np.astype(np.int64)
            self.slots_gpu[:num_seqs].copy_(self.slots_cpu[:num_seqs], non_blocking=True)
        if use_dev_tok:
            s_idx = self.slots_gpu[:num_seqs]
            torch.index_select(self.slot_last_tok_gpu, 0, s_idx, out=self.token_ids_gpu[:num_seqs])
            torch.index_select(self.slot_lb_gpu, 0, s_idx, out=self.lookback_gpu[:num_seqs])
        else:
            self.lookback_gpu[:num_seqs].copy_(self.lookback_cpu[:num_seqs], non_blocking=True)
            self.token_ids_gpu[:stage_rows].copy_(self.token_ids_cpu[:stage_rows], non_blocking=True)
        self.positions_gpu[:stage_rows].copy_(self.positions_cpu[:stage_rows], non_blocking=True)
        qsl_copy_len = self.max_seqs + 1 if prefill_graph_obj is not None else num_seqs + 1
        self.query_start_loc_gpu[:qsl_copy_len].copy_(
            self.query_start_loc_cpu[:qsl_copy_len], non_blocking=True
        )
        self.row_seq_ids_gpu[:stage_rows].copy_(self.row_seq_ids_cpu[:stage_rows], non_blocking=True)
        self.row_comp_slots_gpu[:stage_rows].copy_(self.row_comp_slots_cpu[:stage_rows], non_blocking=True)
        self.swa_write_slots_gpu[:stage_rows].copy_(self.swa_write_slots_cpu[:stage_rows], non_blocking=True)
        self.mla_write_pages_gpu[:stage_rows].copy_(self.mla_write_pages_cpu[:stage_rows], non_blocking=True)
        self._h2d_done_event.record()

        if not is_decode:
            for s_i in range(num_seqs):
                beg = int(q_start_np[s_i])
                if int(pos_np[beg]) == 0:
                    s_slot = int(slot_np[beg])
                    if s_slot in self._slot_mm_fresh:
                        self._slot_mm_fresh.discard(s_slot)
                    elif not is_multimodal:
                        self._slot_mm_states.pop(s_slot, None)

        def run_backbone(bound: int) -> tuple[torch.Tensor, torch.Tensor | None]:
            return self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                qsl_gpu=self.query_start_loc_gpu[: num_seqs + 1],
                max_seq_len_bound=bound,
                uniform_width=1 if (total_tokens == num_seqs) else 0,
                qsl_np=q_start_np,
                slot_np=slot_np,
                pos_np=pos_np,
                is_multimodal=is_multimodal,
            )

        graph = prefill_graph_obj
        graph_bucket = prefill_bucket if prefill_graph_obj is not None else 0
        if graph is None and self.tail_budget:
            key = prefill_tail_key(
                rows=total_tokens, sequences=num_seqs, sample_rows=num_sample,
                start=int(pos_np[0]), length=max_s_len, limit=self.long_decode_graph_max_seq_len,
                decode=is_decode, multimodal=is_multimodal,
            )
            if key is not None:
                graph = self.tail_graphs.get(key)
                if reserve_tail(self.tail_graphs, self.tail_seen, self.tail_recent, key, self.tail_budget):
                    # Only the backbone is captured. Inputs are refreshed above;
                    # both outputs are runner-owned views outside the shared pool.
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self.tail_stream, pool=self.tail_pool):
                        run_backbone(key[1])
                    self.tail_graphs[key] = graph
                    if self.rank == 0:
                        print(f"DSpark prefill graph captured: rows={key[0]} bound={key[1]} offset={key[2]}", flush=True)
                if graph is not None:
                    graph_bucket = total_tokens
        self.exec_auditor.record_graph_step(
            phase="decode" if is_decode else "prefill",
            num_tokens=total_tokens,
            bucket=graph_bucket,
            used_graph=graph is not None,
        )
        if graph is None:
            hidden, main_x_out = run_backbone(max_s_len)
        else:
            graph.replay()
            hidden = self.decode_hidden_gpu[:total_tokens]
            main_x_out = (
                self.dspark_main_x_buf[:total_tokens]
                if self.dspark_main_x_buf is not None
                else None
            )

        # Seed DSpark context KV on non-speculative prefill/mixed/eager-decode steps
        if (
            self.dspark_drafter is not None
            and main_x_out is not None
            and not is_spec_step
        ):
            self.dspark_drafter.store_context_kv(
                main_x_out,
                ctx_rows_np=np.arange(total_tokens, dtype=np.intp),
                ctx_slots_np=slot_np.astype(np.intp),
                positions_np=pos_np,
                page_table_np=pt_np,
            )

        if num_sample > 0:
            local_bf16 = self._sample_rows_into_argmax(
                hidden,
                None if is_decode else self.sample_rows_gpu[:num_sample],
                num_sample,
                all_ranks=(is_spec_step or is_decode),
                return_local_logits=is_sampling,
            )
            if is_sampling and local_bf16 is not None:
                self._apply_stochastic_sampling(
                    plan,
                    local_bf16,
                    num_sample,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=seq_slots_np if is_decode else slot_np[sample_rows_np],
                )
        if is_decode:
            self._commit_decode_slot_state(num_seqs)

        if (self.is_result_rank or is_spec_step) and num_sample > 0:
            self.out_tokens_cpu[parity, :num_sample].copy_(self.out_tokens_gpu[:num_sample], non_blocking=True)
            self.out_logprobs_cpu[parity, :num_sample].copy_(self.out_logprobs_gpu[:num_sample], non_blocking=True)
        self.end_events[parity].record()
        sample_slots_out = (
            [int(seq_slots_np[i]) for i in range(num_seqs)]
            if is_decode
            else [int(slot_np[int(sample_rows_np[i])]) for i in range(num_sample)]
        )
        return _Sm120LaunchedStep(
            parity=parity,
            num_out=num_sample,
            sample_slots_out=sample_slots_out,
            is_spec_step=is_spec_step,
            num_sample=num_sample,
            sample_rows_np=sample_rows_np.copy() if is_spec_step else None,
            slot_np=slot_np.copy() if is_spec_step else None,
            tok_np=tok_np.copy() if is_spec_step else None,
            pos_np=pos_np.copy() if is_spec_step else None,
            q_start_np=q_start_np.copy() if is_spec_step else None,
            pt_np=pt_np.copy() if is_spec_step else None,
            main_x_out=main_x_out if is_spec_step else None,
        )

    @torch.inference_mode()
    def finish(
        self, step: _Sm120LaunchedStep | None
    ) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        outputs: list[SeqResult] = []
        if step.fused_spec_ctx is not None:
            if self.is_result_rank and self.dspark_drafter is not None:
                fctx = step.fused_spec_ctx
                outputs = self.dspark_drafter.build_fused_seq_results(
                    parity=p,
                    num_seqs=fctx.num_seqs,
                    width=fctx.width,
                    seq_slots_np=fctx.seq_slots_np,
                    pos_starts_np=fctx.pos_starts_np,
                    max_ctx=fctx.max_ctx,
                )
        elif step.is_spec_step:
            assert step.tok_np is not None and step.sample_rows_np is not None
            assert step.q_start_np is not None and step.slot_np is not None
            verified = verify_batch(
                predictions=self._out_tokens_np[p][: step.num_sample, 0],
                logprob_bits=self._out_logprobs_np[p][: step.num_sample, 0],
                token_ids=step.tok_np,
                sample_rows=step.sample_rows_np,
                query_start_loc=step.q_start_np,
                req_slot_ids=step.slot_np,
            )
            drafts: dict[int, list[int]] = {}
            if self.dspark_drafter is not None:
                assert step.pos_np is not None and step.pt_np is not None
                drafts = self.dspark_drafter.draft(
                    verified,
                    main_x_out=step.main_x_out,
                    positions_np=step.pos_np,
                    req_slot_ids_np=step.slot_np,
                    query_start_loc_np=step.q_start_np,
                    page_table_np=step.pt_np,
                )
            outputs = seq_results(verified, drafts) if self.is_result_rank else []
            self.end_events[p].record()
            self.end_events[p].synchronize()
        elif self.is_result_rank and step.num_out > 0:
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
        gpu_exec_us = max(1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
        return outputs, gpu_exec_us

    @torch.inference_mode()
    def execute_kv_transfer(
        self, plan: StepPlanView, header: StepHeader
    ) -> int | tuple[int, list[SeqResult]]:
        count = int(header.num_seqs)
        if count <= 0:
            return 1
        hbm_ids = plan.token_ids(count)
        dram_ids = plan.positions(count)
        directions = plan.req_slot_ids(count)
        first_dir = int(directions[0])
        if first_dir in (KV_TRANSFER_DIR_L2_PUT, KV_TRANSFER_DIR_L2_PULL):
            if self.shared_l2_client is None:
                raise RuntimeError(
                    "Received Shared L2 KvTransfer but SharedL2KvClient is disabled "
                    "(set --shared-l2-backend)"
                )
            manifest_path = plan.mm_manifest_path(int(header.encoder_graph_bucket))
            self.start_events[0].record()
            done_blocks = self.shared_l2_client.execute_manifest_op(
                hbm_ids, first_dir, count, manifest_path
            )
            if first_dir == KV_TRANSFER_DIR_L2_PULL and done_blocks > 0:
                pulled_pages = [int(hbm_ids[i]) + 1 for i in range(done_blocks) if int(hbm_ids[i]) >= 0]
                if pulled_pages:
                    if self._swa_pool is not None:
                        self._swa_pool.invalidate_mla_pages(pulled_pages)
                    else:
                        tail_pg = pulled_pages[-1]
                        if 0 < tail_pg <= self.num_swa_pages:
                            for lid in range(len(self.swa_arena_base)):
                                s0 = self.swa_arena_base[lid] + tail_pg * 128
                                self.kv_arena[s0 : s0 + 128].zero_()
            self.end_events[0].record()
            self.end_events[0].synchronize()
            exec_us = max(1, int(self.start_events[0].elapsed_time(self.end_events[0]) * 1000.0))
            if first_dir == KV_TRANSFER_DIR_L2_PULL:
                out = (
                    [SeqResult(req_slot=0, accepted_token=int(done_blocks), accepted_logprob_bits=0)]
                    if self.is_result_rank
                    else []
                )
                return exec_us, out
            return exec_us

        if self.dram_kv_tier is None:
            raise RuntimeError(
                "Received StepOpcode::KvTransfer but HostDramKvTier is disabled "
                "(set --dram-kv-blocks > 0)"
            )
        self.start_events[0].record()
        self.dram_kv_tier.execute_transfers(hbm_ids, dram_ids, directions, count)
        if self.runtime_config.dram_skip_swa:
            h2d_pages = [
                int(hbm_ids[i]) + 1
                for i in range(count)
                if int(directions[i]) == 1 and int(hbm_ids[i]) >= 0
            ]
            if h2d_pages:
                if self._swa_pool is not None:
                    self._swa_pool.invalidate_mla_pages(h2d_pages)
                else:
                    tail_pg = h2d_pages[-1]
                    if 0 < tail_pg <= self.num_swa_pages:
                        for lid in range(len(self.swa_arena_base)):
                            s0 = self.swa_arena_base[lid] + tail_pg * 128
                            self.kv_arena[s0 : s0 + 128].zero_()
        self.end_events[0].record()
        self.end_events[0].synchronize()
        return max(1, int(self.start_events[0].elapsed_time(self.end_events[0]) * 1000.0))

    def signal_abort(self) -> None:
        self.argmax_channel.signal_abort()
        self.shm_ag.signal_abort()
        if self.ar_mhc is not None:
            self.ar_mhc.signal_abort()
        if self.prefill_ar is not None:
            self.prefill_ar.signal_abort()
        self.shm_ar.signal_abort()

    @torch.inference_mode()
    def recapture_graphs(self) -> list[str]:
        """Drop and recapture SM120 CUDA Graphs in place without reloading model weights."""
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.exchange_group)
        self.tail_seen.clear()
        self.tail_recent.clear()
        self.tail_graphs.clear()
        self.prefill_graph_tiers.clear()
        self.all_keys_graphs.clear()
        self.decode_graphs.clear()
        self.long_decode_tiers.clear()
        self.long_decode_graphs.clear()
        self.verify_graphs.clear()
        self.long_verify_tiers.clear()
        self.long_verify_graphs.clear()
        self.verify_graph_main_x.clear()
        if self.dspark_drafter is not None:
            self.dspark_drafter.close()
        gc.collect()
        torch.cuda.empty_cache()
        self._capture_all_graphs()
        stages: list[str] = []
        if self.decode_graphs:
            stages.append("decode")
        if self.long_decode_tiers:
            stages.append("long_decode")
        if self.prefill_graph_tiers:
            stages.append("prefill")
        if self.verify_graphs:
            stages.append("verify")
        if self.long_verify_tiers:
            stages.append("long_verify")
        if self.dspark_drafter is not None and (
            self.dspark_drafter.draft_graphs or self.dspark_drafter.post_verify_draft_graphs
        ):
            stages.append("dspark_draft")
        return stages

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self.exec_auditor.flush_json()
        if abort:
            self.signal_abort()
        self.tail_seen.clear()
        self.tail_recent.clear()
        self.tail_graphs.clear()
        self.prefill_graph_tiers.clear()
        self.all_keys_graphs.clear()
        self.decode_graphs.clear()
        self.long_decode_tiers.clear()
        self.long_decode_graphs.clear()
        self.verify_graphs.clear()
        self.long_verify_tiers.clear()
        self.long_verify_graphs.clear()
        self.verify_graph_main_x.clear()
        if self.dspark_drafter is not None:
            self.dspark_drafter.close()
        if self.shared_l2_client is not None:
            self.shared_l2_client.close()
        if self.dram_kv_tier is not None:
            self.dram_kv_tier.close()
        self.argmax_channel.close(abort=abort)
        self.shm_ag.close(abort=abort)
        if self.ar_mhc is not None:
            self.ar_mhc.close(abort=abort)
        if self.prefill_ar is not None:
            self.prefill_ar.close(abort=abort)
        self.shm_ar.close(abort=abort)
        if not abort and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                logging.getLogger(__name__).debug(
                    "dist.destroy_process_group() failed during close()", exc_info=True
                )
