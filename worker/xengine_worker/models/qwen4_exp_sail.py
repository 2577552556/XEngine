# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=8 BF16 SAIL runner for Qwen3.8-Flash-Next (`qwen4_exp`) on 8x PPU-ZW810E.

Architecture (`Qwen4ExpForConditionalGeneration`, text backbone):
- 48 layers: 12 x (3 x GatedDeltaNet + 1 x Qwen Sparse Attention), each with 512-expert
  Top-10 BF16 MoE + sigmoid-gated shared expert
- Gated Residual (Hyper-Connections): `hc_count=4`, `hc_lowrank=320`, `hidden_size=2560`
- Per-Layer Embedding (PLE) at 1-indexed layer 2 (`layer_idx=1`): 16 n-gram heads (bigrams +
  trigrams), 128 pre-sharded embedding tables sharded TP=8 across 8 PPUs (`~12.8 GiB/PPU`),
  dilated depthwise conv1d (`k=4, dilation=3, state_len=9`)
- CUDA-Graph-safe `PpuIcnCollectives` (`ICNLink` P2P IPC + `PCCL` hybrid)
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from xengine_worker.env_config import WorkerRuntimeConfig, resolve_sail_allreduce_grid
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.kernels_sail.ppu_collectives import (
    PpuIcnCollectives,
    get_sail_ops_extension,
)
from xengine_worker.kernels_sail.qwen4_exp_ops import (
    Qwen4MixedSplit,
    gated_residual_down_act,
    gated_residual_inject,
    gated_residual_inject_and_rmsnorm,
    gated_residual_mix_mean,
    group_zero_centered_rmsnorm,
    max_qwen4_moe_tiles,
    qwen4_attn_prologue,
    qwen4_attn_prologue_with_idx_decode,
    qwen4_batch_rollback_states,
    qwen4_bf16_moe_ep8_forward,
    qwen4_linear_attn_decode,
    qwen4_linear_attn_prefill_varlen,
    qwen4_local_gumbel_top2,
    qwen4_paged_gqa_decode_gated,
    qwen4_paged_gqa_decode_sparse_gated,
    qwen4_paged_gqa_prefill_sparse_varlen_gated,
    qwen4_paged_gqa_prefill_varlen_gated,
    qwen4_ple_dilated_conv,
    qwen4_ple_masked_embed,
    qwen4_ple_ngram_varlen,
    qwen4_qsa_idx_compress_prefill,
)
from xengine_worker.models._deepseek_v41_common import stage_and_sample_stochastic_logits
from xengine_worker.models._qwen4_sail_mtp_policy import (
    QWEN4_VERIFY_GRAPH_BUCKETS,
    are_qwen4_save_slots_chunk_aligned,
    compute_qwen4_active_pages,
    compute_qwen4_sample_capacity,
    estimate_qwen4_sail_kv_bytes_per_page,
    find_qwen4_mixed_short_prefix_split,
    find_qwen4_spec_verify_seq_indices,
    is_qwen4_verify_graph_eligible,
    qwen4_longctx_tier_max_batch,
    resolve_qwen4_longctx_seq_tiers,
    resolve_qwen4_mtp_max_batch_size,
    resolve_qwen4_verify_scratch_stride,
    resolve_sail_gdn_state_dtype_name,
    resolve_sail_ple_offload,
    resolve_sail_sp_hc_min_rows,
    select_qwen4_longctx_graph,
    select_qwen4_verify_bucket,
)
from xengine_worker.multimodal import (
    Qwen4VisionConfig,
    Qwen4VisionTower,
    SlotMultimodalState,
    load_staged_manifest,
    merge_qwen4_multimodal_prefill,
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
from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch


class _PackedH2DSlab:
    """Packs multiple small metadata tensors into one contiguous pinned-CPU + GPU byte slab.

    Collapses per-tensor H2D `.copy_()` launch overhead (~45 us/call on SAIL HGGC) into one
    DMA transfer while preserving aligned contiguous GPU views for CUDA Graph capture/replay.
    """

    def __init__(
        self,
        specs: list[tuple[str, tuple[int, ...], torch.dtype]],
        device: torch.device,
        align: int = 64,
    ) -> None:
        offsets: list[tuple[str, int, int, tuple[int, ...], torch.dtype]] = []
        cursor = 0
        for name, shape, dtype in specs:
            nbytes = int(math.prod(shape)) * torch.empty((), dtype=dtype).element_size()
            cursor = (cursor + align - 1) & ~(align - 1)
            offsets.append((name, cursor, nbytes, shape, dtype))
            cursor += nbytes
        total = max(align, (cursor + align - 1) & ~(align - 1))
        self.cpu_buf = torch.zeros(total, dtype=torch.uint8, pin_memory=True)
        self.gpu_buf = torch.zeros(total, dtype=torch.uint8, device=device)
        self.cpu: dict[str, torch.Tensor] = {}
        self.gpu: dict[str, torch.Tensor] = {}
        self.np: dict[str, np.ndarray] = {}
        for name, off, nbytes, shape, dtype in offsets:
            c_view = self.cpu_buf[off : off + nbytes].view(dtype).view(shape)
            g_view = self.gpu_buf[off : off + nbytes].view(dtype).view(shape)
            self.cpu[name] = c_view
            self.gpu[name] = g_view
            self.np[name] = c_view.numpy()

    def copy_to_device(self) -> None:
        self.gpu_buf.copy_(self.cpu_buf, non_blocking=True)

QWEN4_DECODE_GRAPH_BUCKETS: tuple[int, ...] = (*DECODE_GRAPH_BUCKETS, 160, 192, 256)


def _select_qwen4_decode_bucket(num_seqs: int, max_seqs: int) -> int:
    if num_seqs <= 128:
        return select_decode_bucket(num_seqs, min(max_seqs, 128))
    for b in QWEN4_DECODE_GRAPH_BUCKETS:
        if b >= num_seqs and b <= max_seqs:
            return b
    return 0


@dataclass(frozen=True)
class Qwen4ExpTextConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
    hc_count: int
    hc_lowrank: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    split_ngram_parts: int
    eos_token_id: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    max_position_embeddings: int

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen4ExpTextConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc: dict[str, Any] = raw.get("text_config", raw)
        rope = tc.get("rope_parameters", {})
        eos_raw = tc.get("eos_token_id", 248044)
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        cfg = cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            layer_types=tuple(tc["layer_types"]),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 320)),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
            num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
            ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", [])),
            ple_embed_dim=int(tc.get("ple_embed_dim", tc["hidden_size"])),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            ngram_size=int(tc.get("ngram_size", 3)),
            heads_per_ngram=int(tc.get("heads_per_ngram", 8)),
            split_ngram_parts=int(tc.get("split_ngram_parts", 128)),
            eos_token_id=eos_id,
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )
        if (
            cfg.hidden_size % 256 != 0
            or cfg.hc_count != 4
            or cfg.head_dim != 256
            or cfg.num_key_value_heads < 1
            or cfg.linear_key_head_dim != 128
            or cfg.linear_value_head_dim != 128
            or cfg.linear_num_value_heads % cfg.linear_num_key_heads != 0
        ):
            raise ValueError(f"Unsupported Qwen4Exp/Qwen4MoE SAIL shape profile: {cfg}")
        return cfg


@dataclass
class _GatedResidualWeights:
    hc_norm_w: torch.Tensor
    w_down_inj: torch.Tensor  # [hc_lowrank + hc_count, hc_hidden] or [hc_lowrank, hc_hidden]
    w_up: torch.Tensor
    has_inject: bool


@dataclass
class _PleWeights:
    layer_idx: int
    ngram_shard: torch.Tensor  # [local_rows, 160] bf16
    row_start: int
    row_end: int
    layer_multipliers: torch.Tensor  # [3] int64
    head_vocab_sizes: torch.Tensor  # [16] int64
    head_offsets: torch.Tensor  # [16] int64
    w_key: torch.Tensor  # [10240, 2560]
    w_value: torch.Tensor  # [2560, 2560]
    norm_key_w: torch.Tensor  # [10240]
    norm_query_w: torch.Tensor  # [10240]
    norm_conv_w: torch.Tensor  # [10240]
    conv_w: torch.Tensor  # [10240, 4]


@dataclass
class _MoeWeights:
    w_router_shared_gu: torch.Tensor  # [512 + 1 + 160 = 673, 2560]
    w_shared_down: torch.Tensor  # [2560, 80]
    w_experts_gu: torch.Tensor  # [64, 1280, 2560] (EP=8)
    w_experts_down: torch.Tensor  # [64, 2560, 640] (EP=8)
    expert_to_local: torch.Tensor  # [512] int32 (-1 if remote, 0..63 if local)


@dataclass
class _LinearLayerWeights:
    layer_idx: int
    state_idx: int
    attn_hc: _GatedResidualWeights
    mlp_hc: _GatedResidualWeights
    w_qkvzba: torch.Tensor  # [2060, 2560]
    conv_w: torch.Tensor  # [1280, 4]
    a_log: torch.Tensor  # [6]
    dt_bias: torch.Tensor  # [6]
    gated_norm_w: torch.Tensor  # [128]
    w_out_proj: torch.Tensor  # [2560, 768]
    moe: _MoeWeights


@dataclass
class _FullLayerWeights:
    layer_idx: int
    kv_idx: int
    attn_hc: _GatedResidualWeights
    mlp_hc: _GatedResidualWeights
    w_qkv_idx: torch.Tensor  # [2688, 2560]: Q+gate(1536), K(256), V(256), q_idx(512), k_idx(128)
    q_norm_w: torch.Tensor  # [256]
    k_norm_w: torch.Tensor  # [256]
    w_o_proj: torch.Tensor  # [2560, 768]
    idx_q_norm_w: torch.Tensor  # [128]
    idx_k_norm_w: torch.Tensor  # [128]
    moe: _MoeWeights


@dataclass
class _Qwen4LaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_speculative: bool = False
    sample_rows_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    tok_np: np.ndarray | None = None
    pos_np: np.ndarray | None = None
    q_start_np: np.ndarray | None = None
    pt_np: np.ndarray | None = None
    restored_seq_indices: frozenset[int] = frozenset()


def _build_rope_cos_sin(
    rotary_dim: int, max_pos: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim))
    )
    t = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)  # [max_pos, rotary_dim]
    return emb.cos().to(device=device, dtype=torch.float32).contiguous(), emb.sin().to(
        device=device, dtype=torch.float32
    ).contiguous()


class Qwen4ExpSailStepRunner:
    """Explicit TP=8 BF16 runner for Qwen3.8-Flash-Next on 8x T-Head PPU-ZW810E."""

    backend_name: str = "sail"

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
        if self.world_size not in (2, 4, 8):
            raise ValueError(
                f"Qwen4ExpSailStepRunner requires world_size in (2, 4, 8), got {self.world_size}"
            )
        self.is_result_rank: bool = self.rank == 0
        self._closed: bool = False
        self.runtime_config = (
            WorkerRuntimeConfig.from_env() if runtime_config is None else runtime_config
        )
        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)

        # Warm up SAIL context, pinned DMA engine, and acBLAS before H2D uploads
        self._init_stage_u8 = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
        _warm_gpu = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8, device=self.device)
        _warm_gpu.copy_(self._init_stage_u8[: 4 * 1024 * 1024], non_blocking=False)
        _warm_mm = torch.ones((16, 16), dtype=torch.bfloat16, device=self.device)
        _ = _warm_mm @ _warm_mm
        torch.cuda.synchronize(self.device)
        del _warm_gpu, _warm_mm

        if self.rank == 0:
            get_sail_ops_extension()

        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        os.environ.setdefault("PCCL_SOCKET_IFNAME", "lo")

        if not dist.is_initialized():
            dist.init_process_group(
                backend="gloo",
                init_method=f"file://{dist_init_file}",
                rank=self.rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=600),
            )
        self.exchange_group = dist.group.WORLD
        dist.barrier(group=self.exchange_group)
        if self.rank != 0:
            get_sail_ops_extension()

        # Load config & geometry
        self.cfg = Qwen4ExpTextConfig.from_model_dir(self.model_dir)
        if (
            self.cfg.num_attention_heads % self.world_size != 0
            or self.cfg.linear_num_key_heads % self.world_size != 0
            or self.cfg.linear_num_value_heads % self.world_size != 0
            or self.cfg.num_experts % self.world_size != 0
            or self.cfg.shared_expert_intermediate_size % self.world_size != 0
            or self.cfg.vocab_size % self.world_size != 0
            or (
                self.cfg.ple_layer_ids
                and self.cfg.split_ngram_parts % self.world_size != 0
            )
        ):
            raise ValueError(
                f"Model dims not divisible by world_size={self.world_size}: {self.cfg}"
            )
        self.n_q_heads_local = self.cfg.num_attention_heads // self.world_size
        self.q_proj_local_dim = self.n_q_heads_local * self.cfg.head_dim * 2
        self.q_out_local_dim = self.n_q_heads_local * self.cfg.head_dim
        self.n_k_heads_local = self.cfg.linear_num_key_heads // self.world_size
        self.n_v_heads_local = self.cfg.linear_num_value_heads // self.world_size
        self.gdn_q_dim_global = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        self.gdn_q_dim_local = self.n_k_heads_local * self.cfg.linear_key_head_dim
        self.gdn_v_dim_local = self.n_v_heads_local * self.cfg.linear_value_head_dim
        self.gdn_conv_dim_local = self.gdn_q_dim_local * 2 + self.gdn_v_dim_local
        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        self.max_pages_per_seq = int(self.geometry.max_pages_per_seq)
        self.page_block_tokens = int(self.geometry.page_block_tokens)
        self.num_kv_pages = int(num_kv_pages)
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            self.cfg.max_position_embeddings,
            self.max_pages_per_seq * self.page_block_tokens,
        )
        self.vocab_per_rank = self.cfg.vocab_size // self.world_size
        self.vocab_start = self.rank * self.vocab_per_rank
        self.rotary_dim = int(round(self.cfg.head_dim * self.cfg.partial_rotary_factor))
        self._disable_sparse_indexer = bool(self.runtime_config.qwen4_disable_sparse_indexer)
        self.spec_method: str = self.runtime_config.spec_method
        self.num_spec_tokens: int = int(self.runtime_config.num_spec_tokens)
        self.max_sample_rows: int = compute_qwen4_sample_capacity(
            max_seqs=self.max_seqs,
            max_step_tokens=self.max_step_tokens,
            spec_method=self.spec_method,
            num_spec_tokens=self.num_spec_tokens,
        )
        self.mtp_max_batch_size: int = (
            resolve_qwen4_mtp_max_batch_size(
                max_seqs=self.max_seqs,
                max_step_tokens=self.max_step_tokens,
                num_spec_tokens=self.num_spec_tokens,
                configured_max_batch=int(self.runtime_config.qwen4_mtp_max_batch_size),
            )
            if (self.spec_method == "mtp" and self.num_spec_tokens > 0)
            else 0
        )

        # Initialize SAIL PPU ICN Collectives (ICNLink IPC + PCCL hybrid)
        self.pccl_group = None
        pccl_min_b = int(self.runtime_config.sail_ar_pccl_min_bytes)
        if pccl_min_b < (1 << 30):
            try:
                self.pccl_group = dist.new_group(backend="nccl", timeout=timedelta(seconds=600))
            except Exception:
                self.pccl_group = None

        ar_algo = self.runtime_config.sail_ar_algo
        ar_blocks, ar_threads = resolve_sail_allreduce_grid(
            self.runtime_config,
            allreduce_blocks=allreduce_blocks,
            allreduce_threads=allreduce_threads,
        )
        self.icn_comm = PpuIcnCollectives(
            name=allreduce_name,
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            exchange_group=self.exchange_group,
            pccl_group=self.pccl_group,
            blocks=ar_blocks,
            threads=ar_threads,
            oneshot_max_bytes=int(self.runtime_config.sail_ar_oneshot_max_bytes),
            pccl_min_bytes=pccl_min_b,
            ar_algo=ar_algo,
            max_bf16_ar_elements=max(self.max_step_tokens, 2048) * self.cfg.hidden_size,
            max_f32_ar_elements=max(self.max_step_tokens, 2048) * 16,
            max_bf16_ag_input_elements=self.max_sample_rows * self.vocab_per_rank,
            max_top2_rows=max(self.max_step_tokens, 512),
        )

        # RoPE cos/sin table
        self.cos_gpu, self.sin_gpu = _build_rope_cos_sin(
            self.rotary_dim, self.max_model_len + 64, self.cfg.rope_theta, self.device
        )

        # Initialize APC recurrent checkpoint & speculative state holders before allocation
        self.ssm_state_dtype_name: str = resolve_sail_gdn_state_dtype_name(
            self.runtime_config.sail_gdn_state_dtype,
            world_size=self.world_size,
        )
        self.ssm_state_dtype: torch.dtype = (
            torch.bfloat16 if self.ssm_state_dtype_name == "bf16" else torch.float32
        )
        self._verify_scratch_stride: int = resolve_qwen4_verify_scratch_stride(
            self.num_spec_tokens
        )
        self.num_recurrent_checkpoints: int = int(self.runtime_config.num_recurrent_checkpoints)
        self._apc_conv_states: torch.Tensor | None = None
        self._apc_ssm_states: torch.Tensor | None = None
        self._apc_ple_conv_state: torch.Tensor | None = None
        self._apc_ple_tok_hist: torch.Tensor | None = None
        self._apc_save_slot_ids_cpu: torch.Tensor | None = None
        self._apc_save_slot_ids_gpu: torch.Tensor | None = None
        self._apc_restore_src_cpu: torch.Tensor | None = None
        self._apc_restore_src_gpu: torch.Tensor | None = None
        self._apc_restore_dst_cpu: torch.Tensor | None = None
        self._apc_restore_dst_gpu: torch.Tensor | None = None

        self.mtp_drafter: Any = None
        self._verify_conv_scratch: torch.Tensor | None = None
        self._verify_ssm_scratch: torch.Tensor | None = None
        self._verify_ple_conv_scratch: torch.Tensor | None = None
        self._verify_ple_hist_snap: torch.Tensor | None = None
        self._verify_save_slot_ids_cpu: torch.Tensor | None = None
        self._verify_save_slot_ids_gpu: torch.Tensor | None = None
        self._rb_dst_slots_cpu: torch.Tensor | None = None
        self._rb_dst_slots_gpu: torch.Tensor | None = None
        self._rb_src_slots_cpu: torch.Tensor | None = None
        self._rb_src_slots_gpu: torch.Tensor | None = None
        self._rb_hist_t0_cpu: torch.Tensor | None = None
        self._rb_hist_t0_gpu: torch.Tensor | None = None
        self._rb_hist_t1_cpu: torch.Tensor | None = None
        self._rb_hist_t1_gpu: torch.Tensor | None = None
        self._rb_hist_snap_flag_cpu: torch.Tensor | None = None
        self._rb_hist_snap_flag_gpu: torch.Tensor | None = None
        self._rb_slab: _PackedH2DSlab | None = None
        self._vg_slab: _PackedH2DSlab | None = None
        self.target_multi_hidden_buf: torch.Tensor | None = None
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.longctx_verify_graphs: dict[int, dict[int, torch.cuda.CUDAGraph]] = {}
        self._mtp_verify_steps: int = 0
        self._mtp_verify_seq_steps: int = 0
        self._mtp_accepted_tokens: int = 0
        self._mtp_total_us: int = 0

        # Load weights & allocate KV / GDN / PLE caches
        self._load_all_weights()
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
        self._slot_mrope_deltas_np = np.zeros(self.max_seqs + 1, dtype=np.int32)
        self._allocate_caches_and_workspaces()

        # Double-buffered events & host staging
        self.start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self._mm_start_event = torch.cuda.Event(enable_timing=True)
        self._mm_end_event = torch.cuda.Event(enable_timing=True)
        self._step_parity = 0
        self.penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)

        # Pre-compile prefill Triton & DeepGEMM kernels before ready (rank 0 populates cache first)
        if self.rank == 0:
            self._warmup_prefill_kernels()
        dist.barrier(group=self.exchange_group)
        if self.rank != 0:
            self._warmup_prefill_kernels()
        self._calibrate_eplb()

        # Capture decode CUDA Graphs across power-of-two buckets (short-ctx dense + long-ctx QSA sparse)
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.longctx_decode_graphs: dict[int, dict[int, torch.cuda.CUDAGraph]] = {}
        self.decode_graph_enabled = True
        if self.decode_graph_enabled:
            self._capture_decode_graphs()

        # Optional MTP-K speculative drafter + recurrent state rollback scratch buffers
        if self.spec_method == "mtp" and self.num_spec_tokens > 0:
            from xengine_worker.models.qwen4_mtp_sail import Qwen4MtpSailDrafter

            max_scratch = self.max_seqs * self._verify_scratch_stride
            self._verify_conv_scratch = torch.empty(
                (
                    self.num_linear_layers,
                    max_scratch,
                    self.gdn_conv_dim_local,
                    self.cfg.linear_conv_kernel_dim - 1,
                ),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._verify_ssm_scratch = torch.empty(
                (
                    self.num_linear_layers,
                    max_scratch,
                    self.n_v_heads_local,
                    128,
                    128,
                ),
                dtype=self.ssm_state_dtype,
                device=self.device,
            )
            if self.ple is not None:
                self._verify_ple_conv_scratch = torch.empty(
                    (max_scratch, self.cfg.hc_count * self.cfg.hidden_size, 9),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self._verify_ple_hist_snap = torch.empty(
                    (self.max_seqs, 2), dtype=torch.int64, device=self.device
                )
            verify_save_cap = max(
                self.max_step_tokens, self.max_seqs * (self.num_spec_tokens + 1)
            )
            self._verify_save_slot_ids_cpu = torch.full(
                (verify_save_cap,), -1, dtype=torch.int32, pin_memory=True
            )
            self._verify_save_slot_ids_gpu = torch.full(
                (verify_save_cap,), -1, dtype=torch.int32, device=self.device
            )
            max_vg_rows = self.max_seqs * (self.num_spec_tokens + 1)
            self._vg_slab = _PackedH2DSlab(
                [
                    ("token_ids", (max_vg_rows,), torch.int64),
                    ("positions", (max_vg_rows,), torch.int32),
                    ("rope_positions", (max_vg_rows,), torch.int32),
                    ("req_slots", (max_vg_rows,), torch.int32),
                    ("row_seq_ids", (max_vg_rows,), torch.int32),
                    ("slot_mapping", (max_vg_rows,), torch.int64),
                    ("save_slot_ids", (max_vg_rows,), torch.int32),
                    ("query_start_loc", (self.max_seqs + 1,), torch.int32),
                    ("seq_lens", (self.max_seqs,), torch.int32),
                ],
                device=self.device,
            )
            self._vg_slab.cpu["save_slot_ids"].fill_(-1)
            self._vg_slab.gpu["save_slot_ids"].fill_(-1)
            self._rb_slab = _PackedH2DSlab(
                [
                    ("dst_slots", (self.max_seqs,), torch.int32),
                    ("src_slots", (self.max_seqs,), torch.int32),
                    ("hist_t0", (self.max_seqs,), torch.int64),
                    ("hist_t1", (self.max_seqs,), torch.int64),
                    ("hist_snap_flag", (self.max_seqs,), torch.int32),
                ],
                device=self.device,
            )
            self._rb_dst_slots_cpu = self._rb_slab.cpu["dst_slots"]
            self._rb_dst_slots_gpu = self._rb_slab.gpu["dst_slots"]
            self._rb_src_slots_cpu = self._rb_slab.cpu["src_slots"]
            self._rb_src_slots_gpu = self._rb_slab.gpu["src_slots"]
            self._rb_hist_t0_cpu = self._rb_slab.cpu["hist_t0"]
            self._rb_hist_t0_gpu = self._rb_slab.gpu["hist_t0"]
            self._rb_hist_t1_cpu = self._rb_slab.cpu["hist_t1"]
            self._rb_hist_t1_gpu = self._rb_slab.gpu["hist_t1"]
            self._rb_hist_snap_flag_cpu = self._rb_slab.cpu["hist_snap_flag"]
            self._rb_hist_snap_flag_gpu = self._rb_slab.gpu["hist_snap_flag"]
            self.mtp_drafter = Qwen4MtpSailDrafter(self)
            if self.decode_graph_enabled:
                self._capture_verify_and_mtp_graphs()

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.sail_policy_load_result,
        )
        if self.exec_auditor.enabled:
            self.exec_auditor.set_captured_buckets(sorted(self.decode_graphs.keys()))
            self.exec_auditor.record_route(
                "qwen4_gdn_decode",
                "triton_fused_gdn",
                "triton_fused_gdn",
                phase="decode",
                is_fallback=False,
            )
            self.exec_auditor.record_route(
                "qwen4_full_attn_paged",
                "triton_paged_gqa_gated",
                "triton_paged_gqa_gated",
                phase="decode",
                is_fallback=False,
            )
            self.exec_auditor.record_route(
                "qwen4_bf16_moe",
                "triton_bf16_grouped_moe",
                "triton_bf16_grouped_moe",
                phase="decode",
                is_fallback=False,
            )

        dist.barrier(group=self.exchange_group)
        if self.rank == 0:
            free_b, tot_b = torch.cuda.mem_get_info(self.device)
            kv_bpp = estimate_qwen4_sail_kv_bytes_per_page(
                num_full_layers=self.num_full_layers,
                has_mtp=self.mtp_drafter is not None,
                page_block_tokens=self.page_block_tokens,
                head_dim=self.cfg.head_dim,
                indexer_head_dim=self.cfg.indexer_head_dim,
                indexer_compress_ratio=self.cfg.indexer_compress_ratio,
            )
            headroom_pages = int(max(0, free_b - 2 * (1024**3)) // max(1, kv_bpp))
            print(
                f"Qwen4ExpSailStepRunner ready in {time.monotonic() - t0:.2f}s "
                f"(tp={self.world_size}, free_hbm={free_b / (1024**3):.2f}/{tot_b / (1024**3):.2f} GiB, "
                f"kv_pages={self.num_kv_pages}, est_max_kv_pages~{self.num_kv_pages + headroom_pages}, "
                f"ssm_dtype={self.ssm_state_dtype_name}, ple_offload={int(self._ple_offload)}, "
                f"vision={int(self.vision_tower is not None)}, "
                f"ar={self.icn_comm.blocks}x{self.icn_comm.threads}, "
                f"decode_graphs={sorted(self.decode_graphs.keys())})",
                flush=True,
            )

    def _pinned_to_gpu(self, tensor_cpu: torch.Tensor) -> torch.Tensor:
        t = tensor_cpu.contiguous()
        dst = torch.empty(t.shape, dtype=t.dtype, device=self.device)
        nbytes = t.numel() * t.element_size()
        if nbytes == 0:
            return dst
        stage_cap = self._init_stage_u8.numel()
        src_u8 = t.view(torch.uint8).reshape(-1)
        dst_u8 = dst.view(torch.uint8).reshape(-1)
        for off in range(0, nbytes, stage_cap):
            end = min(off + stage_cap, nbytes)
            chunk = end - off
            self._init_stage_u8[:chunk].copy_(src_u8[off:end])
            dst_u8[off:end].copy_(self._init_stage_u8[:chunk], non_blocking=False)
        return dst

    def _load_all_weights(self) -> None:
        idx_path = self.model_dir / "model.safetensors.index.json"
        wm: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        handles: dict[str, Any] = {}

        def get_slice(name: str):
            fn = wm[name]
            h = handles.get(fn)
            if h is None:
                h = safe_open(str(self.model_dir / fn), framework="pt", device="cpu")
                handles[fn] = h
            return h.get_slice(name)

        def load_full(name: str, dtype: torch.dtype | None = torch.bfloat16) -> torch.Tensor:
            t = get_slice(name)[:]
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            return self._pinned_to_gpu(t)

        r = self.rank
        kv_group = max(1, self.world_size // self.cfg.num_key_value_heads)
        kv_head_idx = (r // kv_group) % self.cfg.num_key_value_heads
        self.experts_per_rank = self.cfg.num_experts // self.world_size
        self.expert_start = r * self.experts_per_rank
        shared_local = self.cfg.shared_expert_intermediate_size // self.world_size

        self.embed_tokens_w = load_full("model.language_model.embed_tokens.weight")
        self.lm_head_w = self._pinned_to_gpu(
            get_slice("lm_head.weight")[self.vocab_start : self.vocab_start + self.vocab_per_rank]
            .to(torch.bfloat16)
        )

        def load_hc(prefix: str, use_combine: bool) -> _GatedResidualWeights:
            w_down_cpu = get_slice(f"{prefix}.input_mix_weight_down.weight")[:].to(torch.bfloat16)
            if use_combine:
                w_inj_cpu = get_slice(f"{prefix}.block_inject_weight.weight")[:].to(torch.bfloat16)
                w_down_inj = self._pinned_to_gpu(torch.cat([w_down_cpu, w_inj_cpu], dim=0))
            else:
                w_down_inj = self._pinned_to_gpu(w_down_cpu)
            return _GatedResidualWeights(
                hc_norm_w=load_full(f"{prefix}.hc_norm.weight"),
                w_down_inj=w_down_inj,
                w_up=load_full(f"{prefix}.input_mix_weight_up.weight"),
                has_inject=use_combine,
            )

        self.final_hc = load_hc("model.language_model.hyper_connection_mixer", use_combine=False)

        # Load PLE layer (1-indexed `ple_layer_ids`, e.g. [2] -> layer_idx=1)
        self._ple_offload: bool = False
        self.ple: _PleWeights | None = None
        if self.cfg.ple_layer_ids:
            ple_lidx = self.cfg.ple_layer_ids[0] - 1
            pfx = f"model.language_model.layers.{ple_lidx}.ple"
            shards_per_rank = self.cfg.split_ngram_parts // self.world_size
            shard_beg = r * shards_per_rank
            shard_end = shard_beg + shards_per_rank
            shard_shapes = [
                get_slice(f"{pfx}.ple_embedding.ngram_embedding.shard_{s}.weight").get_shape()
                for s in range(self.cfg.split_ngram_parts)
            ]
            row_start = sum(shard_shapes[s][0] for s in range(shard_beg))
            local_rows = sum(shard_shapes[s][0] for s in range(shard_beg, shard_end))
            head_dim = shard_shapes[0][1]
            local_ple_bytes = local_rows * head_dim * 2
            self._ple_offload = resolve_sail_ple_offload(
                self.runtime_config.qwen4_ple_offload,
                world_size=self.world_size,
                local_ple_bytes=local_ple_bytes,
            )
            if self._ple_offload:
                ngram_shard = torch.empty(
                    (local_rows, head_dim), dtype=torch.bfloat16, pin_memory=True
                )
            else:
                ngram_shard = torch.empty(
                    (local_rows, head_dim), dtype=torch.bfloat16, device=self.device
                )
            cur = 0
            for s in range(shard_beg, shard_end):
                t_cpu = get_slice(f"{pfx}.ple_embedding.ngram_embedding.shard_{s}.weight")[:].to(
                    torch.bfloat16
                )
                n_r = t_cpu.shape[0]
                if self._ple_offload:
                    ngram_shard[cur : cur + n_r].copy_(t_cpu)
                else:
                    ngram_shard[cur : cur + n_r].copy_(self._pinned_to_gpu(t_cpu))
                cur += n_r
            if self._ple_offload and self.rank == 0:
                gib = (local_rows * head_dim * 2) / (1024**3)
                print(
                    f"[PLE] offloaded ngram_shard to pinned host RAM "
                    f"({gib:.2f} GiB/rank, UVA zero-copy)",
                    flush=True,
                )
            conv_raw = get_slice(f"{pfx}.conv1d.weight")[:].to(torch.bfloat16).squeeze(1)
            self.ple = _PleWeights(
                layer_idx=ple_lidx,
                ngram_shard=ngram_shard,
                row_start=row_start,
                row_end=row_start + local_rows,
                layer_multipliers=load_full(f"{pfx}.ple_embedding.layer_multipliers", dtype=torch.int64),
                head_vocab_sizes=load_full(
                    f"{pfx}.ple_embedding.ngram_heads_vocab_sizes", dtype=torch.int64
                ),
                head_offsets=load_full(f"{pfx}.ple_embedding.ngram_heads_offsets", dtype=torch.int64),
                w_key=load_full(f"{pfx}.key_proj.weight"),
                w_value=load_full(f"{pfx}.value_proj.weight"),
                norm_key_w=load_full(f"{pfx}.norm_key.weight"),
                norm_query_w=load_full(f"{pfx}.norm_query.weight"),
                norm_conv_w=load_full(f"{pfx}.norm_conv.weight"),
                conv_w=self._pinned_to_gpu(conv_raw),
            )

        self.layers: list[_LinearLayerWeights | _FullLayerWeights] = []
        lin_idx = 0
        kv_idx = 0
        for lidx in range(self.cfg.num_hidden_layers):
            lpfx = f"model.language_model.layers.{lidx}"
            attn_hc = load_hc(f"{lpfx}.attn_hyper_connection", use_combine=True)
            mlp_hc = load_hc(f"{lpfx}.mlp_hyper_connection", use_combine=True)

            # MoE weights (TP=8 sliced, fused router + shared_gate + shared_gu GEMM)
            mpfx = f"{lpfx}.mlp"
            w_gate_cpu = get_slice(f"{mpfx}.gate.weight")[:].to(torch.bfloat16)
            w_sgate_cpu = get_slice(f"{mpfx}.shared_expert_gate.weight")[:].to(torch.bfloat16)
            s_g = get_slice(f"{mpfx}.shared_expert.gate_proj.weight")[
                r * shared_local : (r + 1) * shared_local
            ].to(torch.bfloat16)
            s_u = get_slice(f"{mpfx}.shared_expert.up_proj.weight")[
                r * shared_local : (r + 1) * shared_local
            ].to(torch.bfloat16)
            w_router_shared_gu = self._pinned_to_gpu(
                torch.cat([w_gate_cpu, w_sgate_cpu, s_g, s_u], dim=0)
            )
            w_shared_down = self._pinned_to_gpu(
                get_slice(f"{mpfx}.shared_expert.down_proj.weight")[
                    :, r * shared_local : (r + 1) * shared_local
                ].to(torch.bfloat16)
            )
            e_start = self.expert_start
            e_end = e_start + self.experts_per_rank
            w_experts_gu = self._pinned_to_gpu(
                get_slice(f"{mpfx}.experts.gate_up_proj")[e_start:e_end].to(torch.bfloat16)
            )
            w_experts_down = self._pinned_to_gpu(
                get_slice(f"{mpfx}.experts.down_proj")[e_start:e_end].to(torch.bfloat16)
            )
            e2l = torch.full(
                (self.cfg.num_experts,), -1, dtype=torch.int32, device=self.device
            )
            e2l[e_start:e_end] = torch.arange(
                self.experts_per_rank, dtype=torch.int32, device=self.device
            )
            moe = _MoeWeights(
                w_router_shared_gu=w_router_shared_gu,
                w_shared_down=w_shared_down,
                w_experts_gu=w_experts_gu,
                w_experts_down=w_experts_down,
                expert_to_local=e2l,
            )

            if self.cfg.layer_types[lidx] == "linear_attention":
                apfx = f"{lpfx}.linear_attn"
                qd_g = self.gdn_q_dim_global
                qd_l = self.gdn_q_dim_local
                vd_l = self.gdn_v_dim_local
                vh_l = self.n_v_heads_local
                qkv_s = get_slice(f"{apfx}.in_proj_qkv.weight")
                wq = qkv_s[r * qd_l : (r + 1) * qd_l]
                wk = qkv_s[qd_g + r * qd_l : qd_g + (r + 1) * qd_l]
                wv = qkv_s[2 * qd_g + r * vd_l : 2 * qd_g + (r + 1) * vd_l]
                wz = get_slice(f"{apfx}.in_proj_z.weight")[r * vd_l : (r + 1) * vd_l]
                wb = get_slice(f"{apfx}.in_proj_b.weight")[r * vh_l : (r + 1) * vh_l]
                wa = get_slice(f"{apfx}.in_proj_a.weight")[r * vh_l : (r + 1) * vh_l]
                w_qkvzba = self._pinned_to_gpu(
                    torch.cat([wq, wk, wv, wz, wb, wa], dim=0).to(torch.bfloat16)
                )
                cw_s = get_slice(f"{apfx}.conv1d.weight")
                cw_q = cw_s[r * qd_l : (r + 1) * qd_l]
                cw_k = cw_s[qd_g + r * qd_l : qd_g + (r + 1) * qd_l]
                cw_v = cw_s[2 * qd_g + r * vd_l : 2 * qd_g + (r + 1) * vd_l]
                conv_w = self._pinned_to_gpu(
                    torch.cat([cw_q, cw_k, cw_v], dim=0).squeeze(1).to(torch.bfloat16)
                )
                self.layers.append(
                    _LinearLayerWeights(
                        layer_idx=lidx,
                        state_idx=lin_idx,
                        attn_hc=attn_hc,
                        mlp_hc=mlp_hc,
                        w_qkvzba=w_qkvzba,
                        conv_w=conv_w,
                        a_log=self._pinned_to_gpu(
                            get_slice(f"{apfx}.A_log")[r * vh_l : (r + 1) * vh_l].to(torch.float32)
                        ),
                        dt_bias=self._pinned_to_gpu(
                            get_slice(f"{apfx}.dt_bias")[r * vh_l : (r + 1) * vh_l].to(
                                torch.float32
                            )
                        ),
                        gated_norm_w=load_full(f"{apfx}.norm.weight"),
                        w_out_proj=self._pinned_to_gpu(
                            get_slice(f"{apfx}.out_proj.weight")[:, r * vd_l : (r + 1) * vd_l].to(
                                torch.bfloat16
                            )
                        ),
                        moe=moe,
                    )
                )
                lin_idx += 1
            else:
                apfx = f"{lpfx}.self_attn"
                qp_l = self.q_proj_local_dim
                qo_l = self.q_out_local_dim
                hd = self.cfg.head_dim
                wq = get_slice(f"{apfx}.q_proj.weight")[r * qp_l : (r + 1) * qp_l]
                wk = get_slice(f"{apfx}.k_proj.weight")[kv_head_idx * hd : (kv_head_idx + 1) * hd]
                wv = get_slice(f"{apfx}.v_proj.weight")[kv_head_idx * hd : (kv_head_idx + 1) * hd]
                w_idx_qk = get_slice(f"{apfx}.indexer.index_qk_proj.weight")[:]
                w_qkv_idx = self._pinned_to_gpu(
                    torch.cat([wq, wk, wv, w_idx_qk], dim=0).to(torch.bfloat16)
                )
                self.layers.append(
                    _FullLayerWeights(
                        layer_idx=lidx,
                        kv_idx=kv_idx,
                        attn_hc=attn_hc,
                        mlp_hc=mlp_hc,
                        w_qkv_idx=w_qkv_idx,
                        q_norm_w=load_full(f"{apfx}.q_norm.weight"),
                        k_norm_w=load_full(f"{apfx}.k_norm.weight"),
                        w_o_proj=self._pinned_to_gpu(
                            get_slice(f"{apfx}.o_proj.weight")[:, r * qo_l : (r + 1) * qo_l].to(
                                torch.bfloat16
                            )
                        ),
                        idx_q_norm_w=load_full(f"{apfx}.indexer.q_layernorm.weight"),
                        idx_k_norm_w=load_full(f"{apfx}.indexer.k_layernorm.weight"),
                        moe=moe,
                    )
                )
                kv_idx += 1

        self.num_linear_layers = lin_idx
        self.num_full_layers = kv_idx
        handles.clear()

    def _allocate_caches_and_workspaces(self) -> None:
        dev = self.device
        max_b = self.max_seqs
        self.dummy_slot = max_b
        state_slots = max_b + 1
        max_t = self.max_step_tokens
        h = self.cfg.hidden_size
        hc_h = self.cfg.hc_count * h

        # GDN recurrent + conv states; slot `dummy_slot` absorbs graph padding rows
        self.conv_states = torch.zeros(
            (self.num_linear_layers, state_slots, self.gdn_conv_dim_local, 3),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.ssm_states = torch.zeros(
            (self.num_linear_layers, state_slots, self.n_v_heads_local, 128, 128),
            dtype=self.ssm_state_dtype,
            device=dev,
        )

        # QSA paged KV caches (+1 dummy page absorbs graph padding writes cleanly)
        self.dummy_kv_page = self.num_kv_pages
        kv_alloc_pages = self.num_kv_pages + 1
        self.k_cache = torch.zeros(
            (self.num_full_layers, kv_alloc_pages, self.page_block_tokens, 256),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.v_cache = torch.zeros(
            (self.num_full_layers, kv_alloc_pages, self.page_block_tokens, 256),
            dtype=torch.bfloat16,
            device=dev,
        )
        # QSA Block-4 Sparse Indexer caches (4 compressed blocks per 16-tok page)
        self.idx_k_comp_cache = torch.zeros(
            (
                self.num_full_layers,
                kv_alloc_pages,
                self.page_block_tokens // self.cfg.indexer_compress_ratio,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.idx_k_raw_tail = torch.zeros(
            (
                self.num_full_layers,
                state_slots,
                self.cfg.indexer_compress_ratio - 1,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.idx_q_buf = torch.empty(
            (max_t, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        max_comp_blocks = max(
            self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
            ((self.max_model_len // self.cfg.indexer_compress_ratio + 63) // 64) * 64,
        )
        self.idx_scores_buf = torch.empty((max_b, max_comp_blocks), dtype=torch.float32, device=dev)
        self.idx_hist_buf = torch.zeros((max_b, 4096), dtype=torch.int32, device=dev)
        self.idx_meta_buf = torch.zeros((max_b, 4), dtype=torch.int32, device=dev)
        self.idx_topk_buf = torch.empty(
            (max_b, self.cfg.indexer_budget // self.cfg.indexer_compress_ratio),
            dtype=torch.int32,
            device=dev,
        )

        # PLE state buffers (context_len=2 token history + dilated conv state_len=9)
        self.ple_tok_hist = torch.full(
            (state_slots, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )
        self.ple_conv_state = torch.zeros(
            (state_slots, hc_h, 9), dtype=torch.bfloat16, device=dev
        )

        # APC recurrent checkpoint pools (GDN conv/SSM + PLE conv/token history)
        if self.num_recurrent_checkpoints > 0:
            n_apc = self.num_recurrent_checkpoints
            self._apc_conv_states = torch.zeros(
                (
                    self.num_linear_layers,
                    n_apc,
                    self.gdn_conv_dim_local,
                    self.cfg.linear_conv_kernel_dim - 1,
                ),
                dtype=torch.bfloat16,
                device=dev,
            )
            self._apc_ssm_states = torch.zeros(
                (self.num_linear_layers, n_apc, self.n_v_heads_local, 128, 128),
                dtype=self.ssm_state_dtype,
                device=dev,
            )
            if self.ple is not None:
                self._apc_ple_conv_state = torch.zeros(
                    (n_apc, hc_h, 9), dtype=torch.bfloat16, device=dev
                )
                self._apc_ple_tok_hist = torch.full(
                    (n_apc, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
                )
            self._apc_save_slot_ids_cpu = torch.full(
                (max_t,), -1, dtype=torch.int32, pin_memory=True
            )
            self._apc_save_slot_ids_gpu = torch.full((max_t,), -1, dtype=torch.int32, device=dev)
            self._apc_restore_src_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
            self._apc_restore_src_gpu = torch.zeros(max_b, dtype=torch.int32, device=dev)
            self._apc_restore_dst_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
            self._apc_restore_dst_gpu = torch.zeros(max_b, dtype=torch.int32, device=dev)

        # Reusable activation workspaces
        self.hyper_buf = torch.empty((max_t, hc_h), dtype=torch.bfloat16, device=dev)
        self.hc_norm_buf = torch.empty((max_t, hc_h), dtype=torch.bfloat16, device=dev)
        self.hc_mix_low_buf = torch.empty(
            (max_t, self.cfg.hc_lowrank), dtype=torch.bfloat16, device=dev
        )
        self.hc_inj_buf = torch.empty(
            (max_t, self.cfg.hc_count), dtype=torch.bfloat16, device=dev
        )
        self.hc_mixed_buf = torch.zeros((max_t + 1, h), dtype=torch.bfloat16, device=dev)
        self.ar_out_buf = torch.zeros((max_t + 1, h), dtype=torch.bfloat16, device=dev)
        # Sequence-parallel Hyper-Connection staging buffers (prefill SP=world_size)
        max_t_pad = ((max_t + self.world_size - 1) // self.world_size) * self.world_size
        max_sp_rows = max(1, max_t_pad // self.world_size)
        self.hyper_sp_buf = torch.empty((max_sp_rows, hc_h), dtype=torch.bfloat16, device=dev)
        self.sp_partial_buf = torch.zeros((max_t_pad, h), dtype=torch.bfloat16, device=dev)
        self.sp_gathered_buf = torch.zeros((max_t_pad + 1, h), dtype=torch.bfloat16, device=dev)
        self._hc_mixed_zero_row = max_t
        self._ar_out_zero_row = max_t
        self._sp_gathered_zero_row = max_t_pad
        self.sp_local_out_buf = torch.empty((max_sp_rows, h), dtype=torch.bfloat16, device=dev)
        self.qkv_conv_buf = torch.empty(
            (max_t, self.gdn_conv_dim_local), dtype=torch.bfloat16, device=dev
        )
        self.lin_raw_buf = torch.empty(
            (max_t, self.gdn_v_dim_local), dtype=torch.bfloat16, device=dev
        )
        self.lin_normed_buf = torch.empty(
            (max_t, self.gdn_v_dim_local), dtype=torch.bfloat16, device=dev
        )
        max_gdn_chunk_slots = (max_t + 63) // 64 + max_b + 1
        n_vh = self.n_v_heads_local
        self.gdn_wy_ws: dict[str, torch.Tensor] = {
            "q_norm": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "k_norm": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "g_cum": torch.empty((max_t, n_vh), dtype=torch.float32, device=dev),
            "w": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "u": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "h_chunks": torch.empty(
                (max_gdn_chunk_slots * n_vh, 128, 128), dtype=torch.bfloat16, device=dev
            ),
        }
        n_qh = self.n_q_heads_local
        self.q_buf = torch.empty((max_t, n_qh, 256), dtype=torch.bfloat16, device=dev)
        self.gate_buf = torch.empty((max_t, n_qh, 256), dtype=torch.bfloat16, device=dev)
        self.attn_out_buf = torch.empty((max_t, n_qh, 256), dtype=torch.bfloat16, device=dev)
        self.gqa_partial_out = torch.empty((max_b, n_qh, 8, 256), dtype=torch.float32, device=dev)
        self.gqa_partial_lse = torch.empty((max_b, n_qh, 8), dtype=torch.float32, device=dev)
        self.moe_mid_buf = torch.empty(
            (max_b * self.cfg.num_experts_per_tok, self.cfg.moe_intermediate_size),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.moe_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        experts_per_rank = self.cfg.num_experts // self.world_size
        max_tiles_cap = max_qwen4_moe_tiles(
            max_t, top_k=self.cfg.num_experts_per_tok, num_experts=experts_per_rank, block_m=16
        )
        max_bmm_slots = max(
            max_qwen4_moe_tiles(
                max_t,
                top_k=self.cfg.num_experts_per_tok,
                num_experts=experts_per_rank,
                block_m=32,
            )
            * 32,
            max_qwen4_moe_tiles(
                max_t,
                top_k=self.cfg.num_experts_per_tok,
                num_experts=experts_per_rank,
                block_m=64,
            )
            * 64,
            max_qwen4_moe_tiles(
                max_t,
                top_k=self.cfg.num_experts_per_tok,
                num_experts=experts_per_rank,
                block_m=128,
            )
            * 128,
        )
        max_sorted_slots = max(max_tiles_cap * 16, max_bmm_slots)
        max_pairs_cap = max_t * self.cfg.num_experts_per_tok
        shared_inter_local = self.cfg.shared_expert_intermediate_size // self.world_size
        self.moe_ws: dict[str, torch.Tensor] = {
            "counts": torch.zeros(experts_per_rank, dtype=torch.int32, device=dev),
            "tile_beg": torch.zeros(experts_per_rank, dtype=torch.int32, device=dev),
            "tile_cnt": torch.zeros(experts_per_rank, dtype=torch.int32, device=dev),
            "cursor": torch.zeros(experts_per_rank, dtype=torch.int32, device=dev),
            "num_valid_tiles": torch.zeros(1, dtype=torch.int32, device=dev),
            "sorted_pair_ids": torch.empty(max_sorted_slots, dtype=torch.int32, device=dev),
            "expert_ids_per_tile": torch.empty(max_tiles_cap, dtype=torch.int32, device=dev),
            "pair_to_slot": torch.empty(max_pairs_cap, dtype=torch.int32, device=dev),
            "moe_inter": torch.empty(
                (max_sorted_slots, self.cfg.moe_intermediate_size),
                dtype=torch.bfloat16,
                device=dev,
            ),
            "pair_out": torch.empty((max_sorted_slots, h), dtype=torch.bfloat16, device=dev),
            "topk_w_f32": torch.empty(
                (max_t, self.cfg.num_experts_per_tok), dtype=torch.float32, device=dev
            ),
            "topk_ids_i32": torch.empty(
                (max_t, self.cfg.num_experts_per_tok), dtype=torch.int32, device=dev
            ),
            "shared_mid": torch.empty((max_t, shared_inter_local), dtype=torch.bfloat16, device=dev),
            "shared_gate": torch.empty((max_t,), dtype=torch.float32, device=dev),
        }
        self.ple_local_emb_buf = torch.empty(
            (max_t, self.cfg.ple_embed_dim), dtype=torch.bfloat16, device=dev
        )
        self.ple_emb_buf = torch.empty((max_t, self.cfg.ple_embed_dim), dtype=torch.bfloat16, device=dev)
        self.ple_t1_buf = torch.full(
            (max_t,), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )
        self.ple_t2_buf = torch.full(
            (max_t,), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )

        # Host-pinned & GPU step metadata buffers
        self.token_ids_cpu = torch.zeros(max_t, dtype=torch.int64, pin_memory=True)
        self.token_ids_gpu = torch.zeros(max_t, dtype=torch.int64, device=dev)
        self.positions_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.positions_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.rope_positions_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.rope_positions_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self._row_idx_i32_gpu = torch.arange(max_t, dtype=torch.int32, device=dev)
        self.req_slots_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.req_slots_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.slot_mapping_cpu = torch.zeros(max_t, dtype=torch.int64, pin_memory=True)
        self.slot_mapping_gpu = torch.zeros(max_t, dtype=torch.int64, device=dev)
        self.seq_lens_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
        self.seq_lens_gpu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.query_start_loc_cpu = torch.zeros(max_b + 1, dtype=torch.int32, pin_memory=True)
        self.query_start_loc_gpu = torch.zeros(max_b + 1, dtype=torch.int32, device=dev)
        self.long_query_start_loc_gpu = torch.empty_like(self.query_start_loc_gpu)
        self.row_seq_ids_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.row_seq_ids_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.block_table_cpu = torch.full(
            (max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=torch.int32, pin_memory=True
        )
        self._block_table_np = self.block_table_cpu.numpy()
        self.block_table_gpu = torch.full(
            (max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=torch.int32, device=dev
        )
        self._mtp_pt_buf = np.full(
            (2, max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=np.int32
        )
        self.sample_rows_cpu = torch.zeros(max_t, dtype=torch.int64, pin_memory=True)
        self.sample_rows_gpu = torch.zeros(max_t, dtype=torch.int64, device=dev)
        self.slots_cpu = torch.zeros(max_t, dtype=torch.int64, pin_memory=True)
        self.slots_gpu = torch.zeros(max_t, dtype=torch.int64, device=dev)
        self.slot_last_tok_gpu = torch.zeros(max_b, dtype=torch.int64, device=dev)
        if self.spec_method == "mtp" and self.num_spec_tokens > 0:
            self.target_multi_hidden_buf = torch.empty(
                (max_t_pad, hc_h), dtype=torch.bfloat16, device=dev
            )

        # Output Top-2 staging
        self.local_top2_vals_buf = torch.zeros((max_t, 2), dtype=torch.float32, device=dev)
        self.local_top2_ids_buf = torch.zeros((max_t, 2), dtype=torch.int32, device=dev)
        self.out_tokens_gpu = torch.zeros((max_t, 2), dtype=torch.int32, device=dev)
        self.out_logprobs_gpu = torch.zeros((max_t, 2), dtype=torch.int32, device=dev)
        self.out_tokens_cpu = torch.zeros((2, max_t, 2), dtype=torch.int32, pin_memory=True)
        self.out_logprobs_cpu = torch.zeros((2, max_t, 2), dtype=torch.int32, pin_memory=True)
        self._out_tokens_np = [self.out_tokens_cpu[0].numpy(), self.out_tokens_cpu[1].numpy()]
        self._out_logprobs_np = [
            self.out_logprobs_cpu[0].numpy(),
            self.out_logprobs_cpu[1].numpy(),
        ]
        # Zero-sync stochastic sampling / penalty / logit-mask staging buffers
        max_samp = self.max_sample_rows
        self.samp_temps_cpu = torch.zeros(max_samp, dtype=torch.float32, pin_memory=True)
        self.samp_temps_gpu = torch.zeros(max_samp, dtype=torch.float32, device=dev)
        self.samp_top_p_cpu = torch.ones(max_samp, dtype=torch.float32, pin_memory=True)
        self.samp_top_p_gpu = torch.ones(max_samp, dtype=torch.float32, device=dev)
        self.samp_top_k_cpu = torch.full((max_samp,), -1, dtype=torch.int32, pin_memory=True)
        self.samp_top_k_gpu = torch.full((max_samp,), -1, dtype=torch.int32, device=dev)
        self.samp_seeds_cpu = torch.zeros(max_samp, dtype=torch.int64, pin_memory=True)
        self.samp_seeds_gpu = torch.zeros(max_samp, dtype=torch.int64, device=dev)
        self.samp_pres_cpu = torch.zeros(max_samp, dtype=torch.float32, pin_memory=True)
        self.samp_pres_gpu = torch.zeros(max_samp, dtype=torch.float32, device=dev)
        self.samp_freq_cpu = torch.zeros(max_samp, dtype=torch.float32, pin_memory=True)
        self.samp_freq_gpu = torch.zeros(max_samp, dtype=torch.float32, device=dev)
        self.samp_reset_cpu = torch.zeros(max_samp, dtype=torch.uint8, pin_memory=True)
        self.samp_reset_gpu = torch.zeros(max_samp, dtype=torch.uint8, device=dev)
        self.samp_slots_cpu = torch.zeros(max_samp, dtype=torch.int64, pin_memory=True)
        self.samp_slots_gpu = torch.zeros(max_samp, dtype=torch.int64, device=dev)
        self.local_logits_buf = torch.zeros(
            (max_samp, self.vocab_per_rank),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.full_logits_ag_buf = torch.zeros(
            (max_samp, self.world_size * self.vocab_per_rank),
            dtype=torch.bfloat16,
            device=dev,
        )
        self._num_active_rows_decode = 0

    def _run_gated_residual_pre(
        self,
        hyper: torch.Tensor,
        hc: _GatedResidualWeights,
        *,
        pre_normed: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rows = hyper.shape[0]
        normed = (
            group_zero_centered_rmsnorm(
                hyper,
                hc.hc_norm_w,
                group_size=self.cfg.hidden_size,
                eps=self.cfg.rms_norm_eps,
                out=self.hc_norm_buf[:rows],
            )
            if pre_normed is None
            else pre_normed
        )
        down_inj = F.linear(normed, hc.w_down_inj)
        mix_low, inj = gated_residual_down_act(
            down_inj,
            hc_lowrank=self.cfg.hc_lowrank,
            hc_count=self.cfg.hc_count,
            has_inject=hc.has_inject,
            mix_low_out=self.hc_mix_low_buf,
            inj_out=self.hc_inj_buf,
        )
        mix_raw = F.linear(mix_low, hc.w_up)
        mixed = gated_residual_mix_mean(
            mix_raw,
            normed,
            hc_count=self.cfg.hc_count,
            hidden=self.cfg.hidden_size,
            out=self.hc_mixed_buf[:rows],
        )
        return mixed, inj

    def _run_ple_decode(
        self,
        hyper: torch.Tensor,
        tok_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        num_active_rows: int,
    ) -> torch.Tensor:
        ple = self.ple
        assert ple is not None
        rows = tok_ids.shape[0]
        eos_id = self.cfg.eos_token_id
        slots_i64 = req_slots.to(torch.int64)
        is_pos0 = positions == 0

        # Retrieve previous 2 tokens (reset to eos_id on pos==0)
        hist = self.ple_tok_hist.index_select(0, slots_i64)  # [rows, 2]
        prev2 = torch.where(is_pos0, eos_id, hist[:, 0])
        prev1 = torch.where(is_pos0, eos_id, hist[:, 1])

        # Ignore tokens before EOS boundary (matching `_shift_right_ignore_eos`)
        t0 = tok_ids
        t1 = torch.where(t0 == eos_id, eos_id, prev1)
        t2 = torch.where((t0 == eos_id) | (prev1 == eos_id), eos_id, prev2)

        # Update token history for active slots
        active_mask = torch.arange(rows, device=self.device) < num_active_rows
        new_hist = torch.stack([prev1, t0], dim=-1)
        updated_hist = torch.where(active_mask.unsqueeze(-1), new_hist, hist)
        self.ple_tok_hist.index_copy_(0, slots_i64, updated_hist)

        # Compute 16 n-gram indices (8 bigram + 8 trigram)
        m = ple.layer_multipliers
        mix2 = (t0 * m[0]) ^ (t1 * m[1])
        mix3 = mix2 ^ (t2 * m[2])
        ids2 = torch.remainder(mix2.unsqueeze(-1), ple.head_vocab_sizes[:8]) + ple.head_offsets[:8]
        ids3 = torch.remainder(mix3.unsqueeze(-1), ple.head_vocab_sizes[8:]) + ple.head_offsets[8:]
        ngram_ids = torch.cat([ids2, ids3], dim=-1)  # [rows, 16]

        # TP masked shard lookup + AllReduce (supports HBM or UVA pinned-host offload)
        if self._ple_offload:
            local_emb = qwen4_ple_masked_embed(
                ple.ngram_shard,
                ngram_ids,
                out=self.ple_local_emb_buf[:rows],
                row_start=ple.row_start,
                row_end=ple.row_end,
            )
        else:
            in_range = (ngram_ids >= ple.row_start) & (ngram_ids < ple.row_end)
            local_ids = torch.where(in_range, ngram_ids - ple.row_start, 0)
            local_emb = (
                F.embedding(local_ids, ple.ngram_shard) * in_range.unsqueeze(-1)
            ).reshape(rows, self.cfg.ple_embed_dim)
        emb = self.icn_comm.all_reduce_bf16(local_emb, output=self.ple_emb_buf[:rows])

        key = group_zero_centered_rmsnorm(
            F.linear(emb, ple.w_key),
            ple.norm_key_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        val = F.linear(emb, ple.w_value)
        qry = group_zero_centered_rmsnorm(
            hyper,
            ple.norm_query_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        gate = (key * qry).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(self.cfg.hidden_size))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * val.unsqueeze(1)).reshape(rows, -1)
        gated_norm = group_zero_centered_rmsnorm(
            gated_val,
            ple.norm_conv_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        )
        ple_out = qwen4_ple_dilated_conv(
            gated_norm,
            gated_val,
            self.ple_conv_state,
            ple.conv_w,
            positions,
            req_slots,
            is_decode=True,
            num_active_rows=num_active_rows,
        )
        return hyper + ple_out

    def _run_ple_prefill(
        self,
        hyper: torch.Tensor,
        tok_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        q_start_np: np.ndarray,
        slot_np: np.ndarray,
        pos_np: np.ndarray,
        tok_np: np.ndarray,
        *,
        save_slot_ids_gpu: torch.Tensor | None = None,
        save_slot_ids_np: np.ndarray | None = None,
        save_ple_conv_state: torch.Tensor | None = None,
        save_ple_tok_hist: torch.Tensor | None = None,
        save_ple_tok_hist_slot_ids_gpu: torch.Tensor | None = None,
        aux_save_slot_ids_gpu: torch.Tensor | None = None,
        aux_save_ple_conv_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ple = self.ple
        assert ple is not None
        rows = tok_ids.shape[0]
        eos_id = self.cfg.eos_token_id
        num_seqs = len(q_start_np) - 1
        _ = (slot_np, pos_np, tok_np, save_slot_ids_np)

        t0 = tok_ids
        eff_hist_save_slots = (
            save_ple_tok_hist_slot_ids_gpu
            if save_ple_tok_hist_slot_ids_gpu is not None
            else save_slot_ids_gpu
        )
        t1, t2 = qwen4_ple_ngram_varlen(
            tok_ids,
            positions,
            req_slots,
            self.query_start_loc_gpu,
            self.ple_tok_hist,
            num_seqs=num_seqs,
            eos_id=eos_id,
            t1_out=self.ple_t1_buf,
            t2_out=self.ple_t2_buf,
            save_slot_ids=eff_hist_save_slots if save_ple_tok_hist is not None else None,
            save_ple_tok_hist=save_ple_tok_hist,
        )

        m = ple.layer_multipliers
        mix2 = (t0 * m[0]) ^ (t1 * m[1])
        mix3 = mix2 ^ (t2 * m[2])
        ids2 = torch.remainder(mix2.unsqueeze(-1), ple.head_vocab_sizes[:8]) + ple.head_offsets[:8]
        ids3 = torch.remainder(mix3.unsqueeze(-1), ple.head_vocab_sizes[8:]) + ple.head_offsets[8:]
        ngram_ids = torch.cat([ids2, ids3], dim=-1)

        if self._ple_offload:
            local_emb = qwen4_ple_masked_embed(
                ple.ngram_shard,
                ngram_ids,
                out=self.ple_local_emb_buf[:rows],
                row_start=ple.row_start,
                row_end=ple.row_end,
            )
        else:
            in_range = (ngram_ids >= ple.row_start) & (ngram_ids < ple.row_end)
            local_ids = torch.where(in_range, ngram_ids - ple.row_start, 0)
            local_emb = (
                F.embedding(local_ids, ple.ngram_shard) * in_range.unsqueeze(-1)
            ).reshape(rows, self.cfg.ple_embed_dim)
        emb = self.icn_comm.all_reduce_bf16(local_emb, output=self.ple_emb_buf[:rows])

        key = group_zero_centered_rmsnorm(
            F.linear(emb, ple.w_key),
            ple.norm_key_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        val = F.linear(emb, ple.w_value)
        qry = group_zero_centered_rmsnorm(
            hyper,
            ple.norm_query_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        gate = (key * qry).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(self.cfg.hidden_size))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * val.unsqueeze(1)).reshape(rows, -1)
        gated_norm = group_zero_centered_rmsnorm(
            gated_val,
            ple.norm_conv_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        )
        ple_out = qwen4_ple_dilated_conv(
            gated_norm,
            gated_val,
            self.ple_conv_state,
            ple.conv_w,
            positions,
            req_slots,
            is_decode=False,
            num_active_rows=rows,
            query_start_loc=self.query_start_loc_gpu,
            num_seqs=num_seqs,
            save_conv_state=(
                save_ple_conv_state
                if save_ple_conv_state is not None
                else self._verify_ple_conv_scratch
            ),
            save_slot_ids=save_slot_ids_gpu,
            aux_save_conv_state=aux_save_ple_conv_state,
            aux_save_slot_ids=aux_save_slot_ids_gpu,
        )
        return hyper + ple_out

    def _run_ple_verify_graph(
        self,
        hyper: torch.Tensor,
        tok_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        *,
        num_seqs: int,
        width: int,
        save_slot_ids_gpu: torch.Tensor | None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe varlen PLE prefill supporting uniform & ragged verify batches."""
        ple = self.ple
        assert ple is not None
        rows = tok_ids.shape[0]
        _ = width
        eos_id = self.cfg.eos_token_id
        t0 = tok_ids
        t1, t2 = qwen4_ple_ngram_varlen(
            tok_ids,
            positions,
            req_slots,
            self.query_start_loc_gpu,
            self.ple_tok_hist,
            num_seqs=num_seqs,
            eos_id=eos_id,
            t1_out=self.ple_t1_buf,
            t2_out=self.ple_t2_buf,
        )

        m = ple.layer_multipliers
        mix2 = (t0 * m[0]) ^ (t1 * m[1])
        mix3 = mix2 ^ (t2 * m[2])
        ids2 = torch.remainder(mix2.unsqueeze(-1), ple.head_vocab_sizes[:8]) + ple.head_offsets[:8]
        ids3 = torch.remainder(mix3.unsqueeze(-1), ple.head_vocab_sizes[8:]) + ple.head_offsets[8:]
        ngram_ids = torch.cat([ids2, ids3], dim=-1)

        if self._ple_offload:
            local_emb = qwen4_ple_masked_embed(
                ple.ngram_shard,
                ngram_ids,
                out=self.ple_local_emb_buf[:rows],
                row_start=ple.row_start,
                row_end=ple.row_end,
            )
        else:
            in_range = (ngram_ids >= ple.row_start) & (ngram_ids < ple.row_end)
            local_ids = torch.where(in_range, ngram_ids - ple.row_start, 0)
            local_emb = (
                F.embedding(local_ids, ple.ngram_shard) * in_range.unsqueeze(-1)
            ).reshape(rows, self.cfg.ple_embed_dim)
        emb = self.icn_comm.all_reduce_bf16(local_emb, output=self.ple_emb_buf[:rows])

        key = group_zero_centered_rmsnorm(
            F.linear(emb, ple.w_key),
            ple.norm_key_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        val = F.linear(emb, ple.w_value)
        qry = group_zero_centered_rmsnorm(
            hyper,
            ple.norm_query_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        gate = (key * qry).sum(dim=-1, keepdim=True) * (1.0 / math.sqrt(self.cfg.hidden_size))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_val = (torch.sigmoid(gate) * val.unsqueeze(1)).reshape(rows, -1)
        gated_norm = group_zero_centered_rmsnorm(
            gated_val,
            ple.norm_conv_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
        )
        ple_out = qwen4_ple_dilated_conv(
            gated_norm,
            gated_val,
            self.ple_conv_state,
            ple.conv_w,
            positions,
            req_slots,
            is_decode=False,
            num_active_rows=rows,
            query_start_loc=self.query_start_loc_gpu,
            num_seqs=num_seqs,
            save_conv_state=self._verify_ple_conv_scratch,
            save_slot_ids=save_slot_ids_gpu,
        )
        return hyper + ple_out

    def _forward_backbone(
        self,
        *,
        rows: int,
        num_active_rows: int,
        is_decode: bool,
        num_seqs: int,
        is_longctx: bool = False,
        max_decode_seq_len: int = 0,
        q_start_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        tok_np: np.ndarray | None = None,
        eplb_counts: list[torch.Tensor] | None = None,
        save_slot_ids_gpu: torch.Tensor | None = None,
        save_slot_ids_np: np.ndarray | None = None,
        save_conv_states: torch.Tensor | None = None,
        save_ssm_states: torch.Tensor | None = None,
        save_ple_conv_state: torch.Tensor | None = None,
        save_ple_tok_hist: torch.Tensor | None = None,
        save_ple_tok_hist_slot_ids_gpu: torch.Tensor | None = None,
        save_chunk_aligned: bool = False,
        aux_save_slot_ids_gpu: torch.Tensor | None = None,
        aux_save_conv_states: torch.Tensor | None = None,
        aux_save_ssm_states: torch.Tensor | None = None,
        aux_save_ple_conv_state: torch.Tensor | None = None,
        aux_save_chunk_aligned: bool = False,
        save_short_only: bool = False,
        capture_multi_hidden: bool = False,
        verify_width: int = 0,
        is_multimodal: bool = False,
    ) -> torch.Tensor:
        tok_ids = self.token_ids_gpu[:rows]
        positions = self.positions_gpu[:rows]
        rope_positions = self.rope_positions_gpu[:rows]
        req_slots = self.req_slots_gpu[:rows]
        slot_mapping = self.slot_mapping_gpu[:rows]

        # Embed & repeat across hc_count=4 streams -> [rows, 10240]
        emb = F.embedding(tok_ids, self.embed_tokens_w)
        mm_cos_row: torch.Tensor | None = None
        mm_sin_row: torch.Tensor | None = None
        deepstack_buf: torch.Tensor | None = None
        if (
            is_multimodal
            and not is_decode
            and verify_width == 0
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
                positions_gpu=positions,
                cos_table=self.cos_gpu,
                sin_table=self.sin_gpu,
                mrope_section=self.vision_cfg.mrope_section,
                mrope_interleaved=self.vision_cfg.mrope_interleaved,
            )
        hyper = self.hyper_buf[:rows]
        hyper.copy_(emb.repeat(1, self.cfg.hc_count))

        max_seq_len = (
            verify_width
            if verify_width > 0
            else (
                int(np.diff(q_start_np).max())
                if (not is_decode and q_start_np is not None and len(q_start_np) > 1)
                else rows
            )
        )
        max_kv_pos = (
            (
                (max_decode_seq_len - 1 if max_decode_seq_len > 0 else self.max_model_len - 1)
                if is_longctx
                else 0
            )
            if verify_width > 0
            else (
                int(pos_np.max())
                if (not is_decode and pos_np is not None and len(pos_np) > 0)
                else max_seq_len - 1
            )
        )
        mixed_split: Qwen4MixedSplit | None = None
        max_kv_pos_short = 0
        max_kv_pos_long = max_kv_pos
        if (
            not is_decode
            and verify_width == 0
            and q_start_np is not None
            and pos_np is not None
            and len(q_start_np) > 2
        ):
            split_info = find_qwen4_mixed_short_prefix_split(np.diff(q_start_np))
            if split_info is not None:
                n_short_s, short_max_q, long_max_q = split_info
                split_row_s = int(q_start_np[n_short_s])
                if 0 < split_row_s < rows:
                    # Slicing int32 offsets at a nonmultiple of four changes Triton pointer
                    # specialization. Keep absolute row offsets in one aligned buffer per step.
                    long_starts = self.long_query_start_loc_gpu[: num_seqs + 1 - n_short_s]
                    long_starts.copy_(self.query_start_loc_gpu[n_short_s : num_seqs + 1])
                    mixed_split = Qwen4MixedSplit(
                        n_short_s, split_row_s, short_max_q, long_max_q, long_starts
                    )
                    max_kv_pos_short = int(pos_np[:split_row_s].max())
                    max_kv_pos_long = int(pos_np[split_row_s:].max())
        ple_layer_idx = self.ple.layer_idx if self.ple is not None else -1
        num_layers = len(self.layers)
        enable_sp_hc = (
            (not is_decode)
            and (verify_width == 0)
            and (deepstack_buf is None)
            and self.world_size > 1
            and rows >= resolve_sail_sp_hc_min_rows(self.world_size)
            and (self.pccl_group is not None)
        )
        rows_pad = ((rows + self.world_size - 1) // self.world_size) * self.world_size
        local_rows = rows_pad // self.world_size
        sp_active = False
        pre_normed: torch.Tensor | None = None

        def _enter_sp_hc(h_full: torch.Tensor) -> torch.Tensor:
            r_start = self.rank * local_rows
            r_end = min(r_start + local_rows, rows)
            h_sp = self.hyper_sp_buf[:local_rows]
            valid_n = max(0, r_end - r_start)
            if valid_n > 0:
                h_sp[:valid_n].copy_(h_full[r_start:r_end])
            if valid_n < local_rows:
                h_sp[valid_n:].zero_()
            return h_sp

        if enable_sp_hc and self.ple is None:
            hyper = _enter_sp_hc(hyper)
            sp_active = True

        for idx, layer in enumerate(self.layers):
            if self.ple is not None and layer.layer_idx == ple_layer_idx:
                if is_decode:
                    hyper = self._run_ple_decode(
                        hyper, tok_ids, positions, req_slots, num_active_rows
                    )
                elif verify_width > 0:
                    hyper = self._run_ple_verify_graph(
                        hyper,
                        tok_ids,
                        positions,
                        req_slots,
                        num_seqs=num_seqs,
                        width=verify_width,
                        save_slot_ids_gpu=save_slot_ids_gpu,
                    )
                else:
                    assert (
                        q_start_np is not None
                        and slot_np is not None
                        and pos_np is not None
                        and tok_np is not None
                    )
                    hyper = self._run_ple_prefill(
                        hyper,
                        tok_ids,
                        positions,
                        req_slots,
                        q_start_np,
                        slot_np,
                        pos_np,
                        tok_np,
                        save_slot_ids_gpu=save_slot_ids_gpu,
                        save_slot_ids_np=save_slot_ids_np,
                        save_ple_conv_state=save_ple_conv_state,
                        save_ple_tok_hist=save_ple_tok_hist,
                        save_ple_tok_hist_slot_ids_gpu=save_ple_tok_hist_slot_ids_gpu,
                        aux_save_slot_ids_gpu=aux_save_slot_ids_gpu,
                        aux_save_ple_conv_state=aux_save_ple_conv_state,
                    )
                    if enable_sp_hc:
                        hyper = _enter_sp_hc(hyper)
                        sp_active = True
                pre_normed = None

            hc_rows = local_rows if sp_active else rows

            # 1. Attention GatedResidual pre-mix (sequence-parallel when sp_active)
            x_hc, attn_inj = self._run_gated_residual_pre(
                hyper, layer.attn_hc, pre_normed=pre_normed
            )
            assert attn_inj is not None
            x = (
                self.icn_comm.all_gather_bf16(
                    x_hc, dim=0, output=self.sp_gathered_buf[:rows_pad]
                )[:rows]
                if sp_active
                else x_hc
            )

            if isinstance(layer, _LinearLayerWeights):
                qkvzba = F.linear(x, layer.w_qkvzba)
                if is_decode:
                    attn_normed = qwen4_linear_attn_decode(
                        qkvzba,
                        self.conv_states[layer.state_idx],
                        layer.conv_w,
                        layer.a_log,
                        layer.dt_bias,
                        self.ssm_states[layer.state_idx],
                        layer.gated_norm_w,
                        positions,
                        req_slots,
                        num_active_rows=num_active_rows,
                        qkv_conv_buf=self.qkv_conv_buf,
                        attn_raw_buf=self.lin_raw_buf,
                        attn_normed_buf=self.lin_normed_buf,
                        eps=self.cfg.rms_norm_eps,
                        n_k_heads=self.n_k_heads_local,
                        n_v_heads=self.n_v_heads_local,
                    )
                else:
                    eff_save_conv = (
                        save_conv_states
                        if save_conv_states is not None
                        else self._verify_conv_scratch
                    )
                    eff_save_ssm = (
                        save_ssm_states
                        if save_ssm_states is not None
                        else self._verify_ssm_scratch
                    )
                    attn_normed = qwen4_linear_attn_prefill_varlen(
                        qkvzba,
                        self.conv_states[layer.state_idx],
                        layer.conv_w,
                        layer.a_log,
                        layer.dt_bias,
                        self.ssm_states[layer.state_idx],
                        layer.gated_norm_w,
                        self.query_start_loc_gpu,
                        positions,
                        req_slots,
                        num_seqs=num_seqs,
                        qkv_conv_buf=self.qkv_conv_buf,
                        attn_raw_buf=self.lin_raw_buf,
                        attn_normed_buf=self.lin_normed_buf,
                        eps=self.cfg.rms_norm_eps,
                        max_seq_len=max_seq_len,
                        gdn_wy_ws=self.gdn_wy_ws,
                        n_k_heads=self.n_k_heads_local,
                        n_v_heads=self.n_v_heads_local,
                        save_conv_state=(
                            eff_save_conv[layer.state_idx]
                            if (save_slot_ids_gpu is not None and eff_save_conv is not None)
                            else None
                        ),
                        save_ssm_state=(
                            eff_save_ssm[layer.state_idx]
                            if (save_slot_ids_gpu is not None and eff_save_ssm is not None)
                            else None
                        ),
                        save_slot_ids=save_slot_ids_gpu,
                        save_chunk_aligned=save_chunk_aligned,
                        aux_save_conv_state=(
                            aux_save_conv_states[layer.state_idx]
                            if (aux_save_slot_ids_gpu is not None and aux_save_conv_states is not None)
                            else None
                        ),
                        aux_save_ssm_state=(
                            aux_save_ssm_states[layer.state_idx]
                            if (aux_save_slot_ids_gpu is not None and aux_save_ssm_states is not None)
                            else None
                        ),
                        aux_save_slot_ids=aux_save_slot_ids_gpu,
                        aux_save_chunk_aligned=aux_save_chunk_aligned,
                        mixed_split=mixed_split,
                        save_short_only=save_short_only,
                    )
                if sp_active:
                    sub_partial = torch.mm(
                        attn_normed, layer.w_out_proj.T, out=self.sp_partial_buf[:rows]
                    )
                else:
                    sub_partial = F.linear(attn_normed, layer.w_out_proj)
            else:
                qkv_idx = F.linear(x, layer.w_qkv_idx)
                if is_decode:
                    q, gate, idx_q = qwen4_attn_prologue_with_idx_decode(
                        qkv_idx,
                        layer.q_norm_w,
                        layer.k_norm_w,
                        layer.idx_q_norm_w,
                        layer.idx_k_norm_w,
                        self.cos_gpu,
                        self.sin_gpu,
                        positions,
                        req_slots,
                        slot_mapping,
                        self.k_cache[layer.kv_idx],
                        self.v_cache[layer.kv_idx],
                        self.idx_k_comp_cache[layer.kv_idx],
                        self.idx_k_raw_tail[layer.kv_idx],
                        num_active_rows=num_active_rows,
                        q_out=self.q_buf,
                        gate_out=self.gate_buf,
                        idx_q_out=self.idx_q_buf,
                        write_idx_q=is_longctx,
                        page_size=self.page_block_tokens,
                        eps=self.cfg.rms_norm_eps,
                        n_q_heads=self.n_q_heads_local,
                        rope_positions=rope_positions,
                    )
                    if is_longctx:
                        attn_out = qwen4_paged_gqa_decode_sparse_gated(
                            q,
                            gate,
                            idx_q,
                            self.k_cache[layer.kv_idx],
                            self.v_cache[layer.kv_idx],
                            self.idx_k_comp_cache[layer.kv_idx],
                            self.block_table_gpu[:rows],
                            self.seq_lens_gpu[:rows],
                            num_active_rows=num_active_rows,
                            max_seq_len=max_decode_seq_len,
                            scores_buf=self.idx_scores_buf,
                            partial_out_buf=self.gqa_partial_out,
                            partial_lse_buf=self.gqa_partial_lse,
                            out_buf=self.attn_out_buf,
                            hist_buf=self.idx_hist_buf,
                            meta_buf=self.idx_meta_buf,
                            topk_buf=self.idx_topk_buf,
                            topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                            budget=self.cfg.indexer_budget,
                            page_size=self.page_block_tokens,
                            n_q_heads=self.n_q_heads_local,
                        )
                    else:
                        attn_out = qwen4_paged_gqa_decode_gated(
                            q,
                            gate,
                            self.k_cache[layer.kv_idx],
                            self.v_cache[layer.kv_idx],
                            self.block_table_gpu[:rows],
                            self.seq_lens_gpu[:rows],
                            num_active_rows=num_active_rows,
                            partial_out_buf=self.gqa_partial_out,
                            partial_lse_buf=self.gqa_partial_lse,
                            out_buf=self.attn_out_buf,
                            page_size=self.page_block_tokens,
                            n_q_heads=self.n_q_heads_local,
                        )
                else:
                    use_row_cs = mm_cos_row is not None and mm_sin_row is not None
                    eff_cos = mm_cos_row if use_row_cs else self.cos_gpu
                    eff_sin = mm_sin_row if use_row_cs else self.sin_gpu
                    assert eff_cos is not None and eff_sin is not None
                    prologue_pos = (
                        self._row_idx_i32_gpu[:rows] if use_row_cs else rope_positions
                    )
                    q, gate = qwen4_attn_prologue(
                        qkv_idx,
                        layer.q_norm_w,
                        layer.k_norm_w,
                        eff_cos,
                        eff_sin,
                        prologue_pos,
                        slot_mapping,
                        self.k_cache[layer.kv_idx],
                        self.v_cache[layer.kv_idx],
                        num_active_rows=num_active_rows,
                        q_out=self.q_buf,
                        gate_out=self.gate_buf,
                        page_size=self.page_block_tokens,
                        eps=self.cfg.rms_norm_eps,
                        n_q_heads=self.n_q_heads_local,
                    )
                    if mixed_split is not None:
                        n_short_s, split_row_s, short_max_q, long_max_q, qsl_long = mixed_split
                        n_long_s = num_seqs - n_short_s
                        qsl_short = self.query_start_loc_gpu[: n_short_s + 1]
                        bt_short = self.block_table_gpu[:n_short_s]
                        bt_long = self.block_table_gpu[n_short_s:num_seqs]
                        qwen4_qsa_idx_compress_prefill(
                            qkv_idx,
                            layer.idx_k_norm_w,
                            eff_cos,
                            eff_sin,
                            qsl_short,
                            positions,
                            req_slots,
                            bt_short,
                            self.idx_k_comp_cache[layer.kv_idx],
                            self.idx_k_raw_tail[layer.kv_idx],
                            num_seqs=n_short_s,
                            max_seq_len=short_max_q,
                            eps=self.cfg.rms_norm_eps,
                            n_q_heads=self.n_q_heads_local,
                            use_row_cos_sin=use_row_cs,
                            rope_positions=rope_positions,
                        )
                        qwen4_qsa_idx_compress_prefill(
                            qkv_idx,
                            layer.idx_k_norm_w,
                            eff_cos,
                            eff_sin,
                            qsl_long,
                            positions,
                            req_slots,
                            bt_long,
                            self.idx_k_comp_cache[layer.kv_idx],
                            self.idx_k_raw_tail[layer.kv_idx],
                            num_seqs=n_long_s,
                            max_seq_len=long_max_q,
                            eps=self.cfg.rms_norm_eps,
                            n_q_heads=self.n_q_heads_local,
                            use_row_cos_sin=use_row_cs,
                            rope_positions=rope_positions,
                        )
                        if (
                            not self._disable_sparse_indexer
                            and max_kv_pos_short >= self.cfg.indexer_budget
                        ):
                            qwen4_paged_gqa_prefill_sparse_varlen_gated(
                                q[:split_row_s],
                                gate[:split_row_s],
                                qkv_idx[:split_row_s],
                                layer.idx_q_norm_w,
                                eff_cos,
                                eff_sin,
                                self.k_cache[layer.kv_idx],
                                self.v_cache[layer.kv_idx],
                                self.idx_k_comp_cache[layer.kv_idx],
                                bt_short,
                                qsl_short,
                                positions[:split_row_s],
                                num_seqs=n_short_s,
                                max_seq_len=short_max_q,
                                max_kv_pos=max_kv_pos_short,
                                tile_q_buf=self.idx_q_buf,
                                out_buf=self.attn_out_buf[:split_row_s],
                                scores_buf=self.idx_scores_buf,
                                hist_buf=self.idx_hist_buf,
                                meta_buf=self.idx_meta_buf,
                                topk_buf=self.idx_topk_buf,
                                partial_out_buf=self.gqa_partial_out,
                                partial_lse_buf=self.gqa_partial_lse,
                                topk_blocks=self.cfg.indexer_budget
                                // self.cfg.indexer_compress_ratio,
                                budget=self.cfg.indexer_budget,
                                page_size=self.page_block_tokens,
                                n_q_heads=self.n_q_heads_local,
                                use_row_cos_sin=use_row_cs,
                                rope_positions=rope_positions[:split_row_s],
                            )
                        else:
                            qwen4_paged_gqa_prefill_varlen_gated(
                                q[:split_row_s],
                                gate[:split_row_s],
                                self.k_cache[layer.kv_idx],
                                self.v_cache[layer.kv_idx],
                                bt_short,
                                self.row_seq_ids_gpu[:split_row_s],
                                positions[:split_row_s],
                                out_buf=self.attn_out_buf[:split_row_s],
                                partial_out_buf=self.gqa_partial_out,
                                partial_lse_buf=self.gqa_partial_lse,
                                page_size=self.page_block_tokens,
                                query_start_loc=qsl_short,
                                num_seqs=n_short_s,
                                max_seq_len=short_max_q,
                                n_q_heads=self.n_q_heads_local,
                            )
                        if (
                            not self._disable_sparse_indexer
                            and max_kv_pos_long >= self.cfg.indexer_budget
                        ):
                            attn_out = qwen4_paged_gqa_prefill_sparse_varlen_gated(
                                q,
                                gate,
                                qkv_idx,
                                layer.idx_q_norm_w,
                                eff_cos,
                                eff_sin,
                                self.k_cache[layer.kv_idx],
                                self.v_cache[layer.kv_idx],
                                self.idx_k_comp_cache[layer.kv_idx],
                                bt_long,
                                qsl_long,
                                positions,
                                num_seqs=n_long_s,
                                max_seq_len=long_max_q,
                                max_kv_pos=max_kv_pos_long,
                                tile_q_buf=self.idx_q_buf,
                                out_buf=self.attn_out_buf,
                                scores_buf=self.idx_scores_buf,
                                hist_buf=self.idx_hist_buf,
                                meta_buf=self.idx_meta_buf,
                                topk_buf=self.idx_topk_buf,
                                partial_out_buf=self.gqa_partial_out,
                                partial_lse_buf=self.gqa_partial_lse,
                                topk_blocks=self.cfg.indexer_budget
                                // self.cfg.indexer_compress_ratio,
                                budget=self.cfg.indexer_budget,
                                page_size=self.page_block_tokens,
                                n_q_heads=self.n_q_heads_local,
                                use_row_cos_sin=use_row_cs,
                                rope_positions=rope_positions,
                            )
                        else:
                            attn_out = qwen4_paged_gqa_prefill_varlen_gated(
                                q,
                                gate,
                                self.k_cache[layer.kv_idx],
                                self.v_cache[layer.kv_idx],
                                bt_long,
                                self.row_seq_ids_gpu[:rows],
                                positions,
                                out_buf=self.attn_out_buf,
                                partial_out_buf=self.gqa_partial_out,
                                partial_lse_buf=self.gqa_partial_lse,
                                page_size=self.page_block_tokens,
                                query_start_loc=qsl_long,
                                num_seqs=n_long_s,
                                max_seq_len=long_max_q,
                                n_q_heads=self.n_q_heads_local,
                            )
                    else:
                        qwen4_qsa_idx_compress_prefill(
                            qkv_idx,
                            layer.idx_k_norm_w,
                            eff_cos,
                            eff_sin,
                            self.query_start_loc_gpu,
                            positions,
                            req_slots,
                            self.block_table_gpu[:num_seqs],
                            self.idx_k_comp_cache[layer.kv_idx],
                            self.idx_k_raw_tail[layer.kv_idx],
                            num_seqs=num_seqs,
                            max_seq_len=max_seq_len,
                            eps=self.cfg.rms_norm_eps,
                            n_q_heads=self.n_q_heads_local,
                            use_row_cos_sin=use_row_cs,
                            rope_positions=rope_positions,
                        )
                        if not self._disable_sparse_indexer and max_kv_pos >= self.cfg.indexer_budget:
                            attn_out = qwen4_paged_gqa_prefill_sparse_varlen_gated(
                                q,
                                gate,
                                qkv_idx,
                                layer.idx_q_norm_w,
                                eff_cos,
                                eff_sin,
                                self.k_cache[layer.kv_idx],
                                self.v_cache[layer.kv_idx],
                                self.idx_k_comp_cache[layer.kv_idx],
                                self.block_table_gpu[:num_seqs],
                                self.query_start_loc_gpu,
                                positions,
                                num_seqs=num_seqs,
                                max_seq_len=max_seq_len,
                                max_kv_pos=max_kv_pos,
                                tile_q_buf=self.idx_q_buf,
                                out_buf=self.attn_out_buf,
                                scores_buf=self.idx_scores_buf,
                                hist_buf=self.idx_hist_buf,
                                meta_buf=self.idx_meta_buf,
                                topk_buf=self.idx_topk_buf,
                                partial_out_buf=self.gqa_partial_out,
                                partial_lse_buf=self.gqa_partial_lse,
                                topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                                budget=self.cfg.indexer_budget,
                                page_size=self.page_block_tokens,
                                n_q_heads=self.n_q_heads_local,
                                use_row_cos_sin=use_row_cs,
                                rope_positions=rope_positions,
                            )
                        else:
                            attn_out = qwen4_paged_gqa_prefill_varlen_gated(
                                q,
                                gate,
                                self.k_cache[layer.kv_idx],
                                self.v_cache[layer.kv_idx],
                                self.block_table_gpu[:num_seqs],
                                self.row_seq_ids_gpu[:rows],
                                positions,
                                out_buf=self.attn_out_buf,
                                partial_out_buf=self.gqa_partial_out,
                                partial_lse_buf=self.gqa_partial_lse,
                                page_size=self.page_block_tokens,
                                query_start_loc=self.query_start_loc_gpu,
                                num_seqs=num_seqs,
                                max_seq_len=max_seq_len,
                                n_q_heads=self.n_q_heads_local,
                            )
                if sp_active:
                    sub_partial = torch.mm(
                        attn_out.reshape(rows, self.q_out_local_dim),
                        layer.w_o_proj.T,
                        out=self.sp_partial_buf[:rows],
                    )
                else:
                    sub_partial = F.linear(
                        attn_out.reshape(rows, self.q_out_local_dim), layer.w_o_proj
                    )

            if sp_active:
                if rows_pad > rows:
                    self.sp_partial_buf[rows:rows_pad].zero_()
                sub_out = self.icn_comm.reduce_scatter_bf16(
                    self.sp_partial_buf[:rows_pad],
                    output=self.sp_local_out_buf[:local_rows],
                )
            else:
                sub_out = self.icn_comm.all_reduce_bf16(sub_partial, output=self.ar_out_buf[:rows])
            hyper, mlp_normed = gated_residual_inject_and_rmsnorm(
                hyper,
                sub_out,
                attn_inj,
                layer.mlp_hc.hc_norm_w,
                eps=self.cfg.rms_norm_eps,
                normed_out=self.hc_norm_buf[:hc_rows],
            )

            # 2. MLP GatedResidual pre-mix + BF16 512-expert MoE
            mx_hc, mlp_inj = self._run_gated_residual_pre(
                hyper, layer.mlp_hc, pre_normed=mlp_normed
            )
            assert mlp_inj is not None
            mx = (
                self.icn_comm.all_gather_bf16(
                    mx_hc, dim=0, output=self.sp_gathered_buf[:rows_pad]
                )[:rows]
                if sp_active
                else mx_hc
            )
            moe_partial = qwen4_bf16_moe_ep8_forward(
                mx,
                layer.moe.w_router_shared_gu,
                layer.moe.w_shared_down,
                layer.moe.w_experts_gu,
                layer.moe.w_experts_down,
                expert_to_local=layer.moe.expert_to_local,
                num_global_experts=self.cfg.num_experts,
                top_k=self.cfg.num_experts_per_tok,
                mid_buf=self.moe_mid_buf,
                out_buf=self.sp_partial_buf if sp_active else self.moe_out_buf,
                moe_ws=self.moe_ws,
                x_zero_row_idx=(
                    self._sp_gathered_zero_row if sp_active else self._hc_mixed_zero_row
                ),
            )
            if eplb_counts is not None:
                eplb_counts.append(
                    torch.bincount(
                        self.moe_ws["topk_ids_i32"][:rows].reshape(-1).to(torch.int64),
                        minlength=self.cfg.num_experts,
                    )
                )
            if sp_active:
                if rows_pad > rows:
                    self.sp_partial_buf[rows:rows_pad].zero_()
                moe_out = self.icn_comm.reduce_scatter_bf16(
                    self.sp_partial_buf[:rows_pad],
                    output=self.sp_local_out_buf[:local_rows],
                )
            else:
                moe_out = self.icn_comm.all_reduce_bf16(moe_partial, output=self.ar_out_buf[:rows])
            next_layer = self.layers[idx + 1] if (idx + 1) < num_layers else None
            has_deepstack_add = deepstack_buf is not None and idx < deepstack_buf.shape[0]
            if has_deepstack_add or (next_layer is not None and next_layer.layer_idx == ple_layer_idx):
                hyper = gated_residual_inject(hyper, moe_out, mlp_inj, out=hyper)
                if has_deepstack_add and deepstack_buf is not None:
                    hyper.add_(deepstack_buf[idx].repeat(1, self.cfg.hc_count))
                pre_normed = None
            else:
                next_norm_w = (
                    next_layer.attn_hc.hc_norm_w
                    if next_layer is not None
                    else self.final_hc.hc_norm_w
                )
                hyper, pre_normed = gated_residual_inject_and_rmsnorm(
                    hyper,
                    moe_out,
                    mlp_inj,
                    next_norm_w,
                    eps=self.cfg.rms_norm_eps,
                    normed_out=self.hc_norm_buf[:hc_rows],
                )

        # Capture pre-final-mixer multi-stream hidden states for MTP drafter
        if capture_multi_hidden and self.target_multi_hidden_buf is not None:
            if sp_active:
                self.icn_comm.all_gather_bf16(
                    hyper,
                    dim=0,
                    output=self.target_multi_hidden_buf[:rows_pad],
                )
            else:
                self.target_multi_hidden_buf[:rows].copy_(hyper)

        # Final hyper_connection_mixer (use_combine=False) -> [rows, hidden_size]
        final_hidden_hc, _ = self._run_gated_residual_pre(
            hyper, self.final_hc, pre_normed=pre_normed
        )
        final_hidden = (
            self.icn_comm.all_gather_bf16(
                final_hidden_hc, dim=0, output=self.sp_gathered_buf[:rows_pad]
            )[:rows]
            if sp_active
            else final_hidden_hc
        )
        return final_hidden

    def _sample_rows_into_argmax(
        self,
        hidden: torch.Tensor,
        sample_rows: torch.Tensor | None,
        num_sample: int,
        *,
        all_ranks: bool = False,
        return_local_logits: bool = False,
        skip_argmax: bool = False,
    ) -> torch.Tensor | None:
        _ = all_ranks
        h_sel = hidden[:num_sample] if sample_rows is None else hidden.index_select(0, sample_rows)
        if num_sample <= self.local_logits_buf.shape[0]:
            local_logits = torch.mm(h_sel, self.lm_head_w.T, out=self.local_logits_buf[:num_sample])
        else:
            local_logits = F.linear(h_sel, self.lm_head_w).contiguous()
        if not skip_argmax:
            self.icn_comm.gather_top2_from_logits(
                local_logits,
                local_top2_vals_buf=self.local_top2_vals_buf[:num_sample],
                local_top2_ids_buf=self.local_top2_ids_buf[:num_sample],
                out_tokens=self.out_tokens_gpu[:num_sample],
                out_logprob_bits=self.out_logprobs_gpu[:num_sample],
                vocab_per_rank=self.vocab_per_rank,
            )
        return local_logits if return_local_logits else None

    def _warmup_prefill_kernels(self) -> None:
        """Pre-compile Chunked WY GDN, acBLAS, and DeepGEMM BF16 MoE prefill kernels before live steps."""
        warmup_sizes = tuple(
            dict.fromkeys(
                s
                for s in (
                    256,
                    512,
                    1024,
                    1536,
                    2048,
                    4096,
                    8192,
                    min(16384, self.max_step_tokens),
                )
                if 128 < s <= self.max_step_tokens
            )
        )
        if not warmup_sizes:
            n_rows = min(256, self.max_step_tokens)
            if n_rows <= 128:
                return
            warmup_sizes = (n_rows,)
        lin_layer = next(
            (ly for ly in self.layers if isinstance(ly, _LinearLayerWeights)), None
        )
        full_layer = next(
            (ly for ly in self.layers if isinstance(ly, _FullLayerWeights)), None
        )
        with torch.inference_mode():
            for n_rows in warmup_sizes:
                self.positions_gpu[:n_rows].copy_(
                    torch.arange(n_rows, dtype=torch.int32, device=self.device)
                )
                self.req_slots_gpu[:n_rows].zero_()
                self.query_start_loc_gpu[0] = 0
                self.query_start_loc_gpu[1] = n_rows
                # Deterministic non-zero input so router distributes across experts
                x_dummy = self.ar_out_buf[:n_rows]
                x_dummy.copy_(
                    torch.randn(
                        (n_rows, self.cfg.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.05
                )
                if lin_layer is not None:
                    self._run_gated_residual_pre(self.hyper_buf[:n_rows].zero_(), lin_layer.attn_hc)
                    qkvzba = F.linear(x_dummy, lin_layer.w_qkvzba)
                    # APC suffixes can use the scalar recurrence (<64) or single-kernel
                    # WY prep (<4 chunks), even when every original prompt is long.
                    lengths = (32, 128, n_rows) if n_rows == warmup_sizes[0] else (n_rows,)
                    for warm_rows in lengths:
                        self.query_start_loc_gpu[1] = warm_rows
                        attn_n = qwen4_linear_attn_prefill_varlen(
                            qkvzba[:warm_rows],
                            self.conv_states[lin_layer.state_idx],
                            lin_layer.conv_w,
                            lin_layer.a_log,
                            lin_layer.dt_bias,
                            self.ssm_states[lin_layer.state_idx],
                            lin_layer.gated_norm_w,
                            self.query_start_loc_gpu,
                            self.positions_gpu[:warm_rows],
                            self.req_slots_gpu[:warm_rows],
                            num_seqs=1,
                            qkv_conv_buf=self.qkv_conv_buf,
                            attn_raw_buf=self.lin_raw_buf,
                            attn_normed_buf=self.lin_normed_buf,
                            eps=self.cfg.rms_norm_eps,
                            max_seq_len=warm_rows,
                            gdn_wy_ws=self.gdn_wy_ws,
                            n_k_heads=self.n_k_heads_local,
                            n_v_heads=self.n_v_heads_local,
                        )
                    if n_rows == 512:
                        # Pre-compile dynamic GDN Stage-1 BLOCK_V variants (32/64) for TP=4/8 multi-seq
                        if self.n_v_heads_local <= 8 and self.max_seqs >= 3:
                            for w_nseq in (2, 3):
                                if w_nseq * 128 <= n_rows:
                                    step = n_rows // w_nseq
                                    for si in range(w_nseq):
                                        self.query_start_loc_gpu[si] = si * step
                                    self.query_start_loc_gpu[w_nseq] = n_rows
                                    qwen4_linear_attn_prefill_varlen(
                                        qkvzba,
                                        self.conv_states[lin_layer.state_idx],
                                        lin_layer.conv_w,
                                        lin_layer.a_log,
                                        lin_layer.dt_bias,
                                        self.ssm_states[lin_layer.state_idx],
                                        lin_layer.gated_norm_w,
                                        self.query_start_loc_gpu,
                                        self.positions_gpu[:n_rows],
                                        self.req_slots_gpu[:n_rows],
                                        num_seqs=w_nseq,
                                        qkv_conv_buf=self.qkv_conv_buf,
                                        attn_raw_buf=self.lin_raw_buf,
                                        attn_normed_buf=self.lin_normed_buf,
                                        eps=self.cfg.rms_norm_eps,
                                        max_seq_len=n_rows - (w_nseq - 1) * step,
                                        gdn_wy_ws=self.gdn_wy_ws,
                                        n_k_heads=self.n_k_heads_local,
                                        n_v_heads=self.n_v_heads_local,
                                    )
                            self.query_start_loc_gpu[0] = 0
                            self.query_start_loc_gpu[1] = n_rows
                    if (
                        n_rows == warmup_sizes[0]
                        and self._apc_conv_states is not None
                        and self._apc_ssm_states is not None
                        and self._apc_save_slot_ids_gpu is not None
                    ):
                        self._apc_save_slot_ids_gpu[:n_rows].fill_(-1)
                        for aligned_flag in (True, False):
                            qwen4_linear_attn_prefill_varlen(
                                qkvzba,
                                self.conv_states[lin_layer.state_idx],
                                lin_layer.conv_w,
                                lin_layer.a_log,
                                lin_layer.dt_bias,
                                self.ssm_states[lin_layer.state_idx],
                                lin_layer.gated_norm_w,
                                self.query_start_loc_gpu,
                                self.positions_gpu[:n_rows],
                                self.req_slots_gpu[:n_rows],
                                num_seqs=1,
                                qkv_conv_buf=self.qkv_conv_buf,
                                attn_raw_buf=self.lin_raw_buf,
                                attn_normed_buf=self.lin_normed_buf,
                                eps=self.cfg.rms_norm_eps,
                                max_seq_len=n_rows,
                                gdn_wy_ws=self.gdn_wy_ws,
                                n_k_heads=self.n_k_heads_local,
                                n_v_heads=self.n_v_heads_local,
                                save_conv_state=self._apc_conv_states[lin_layer.state_idx],
                                save_ssm_state=self._apc_ssm_states[lin_layer.state_idx],
                                save_slot_ids=self._apc_save_slot_ids_gpu[:n_rows],
                                save_chunk_aligned=aligned_flag,
                            )
                    _ = F.linear(attn_n, lin_layer.w_out_proj)
                    qwen4_bf16_moe_ep8_forward(
                        x_dummy,
                        lin_layer.moe.w_router_shared_gu,
                        lin_layer.moe.w_shared_down,
                        lin_layer.moe.w_experts_gu,
                        lin_layer.moe.w_experts_down,
                        expert_to_local=lin_layer.moe.expert_to_local,
                        num_global_experts=self.cfg.num_experts,
                        top_k=self.cfg.num_experts_per_tok,
                        mid_buf=self.moe_mid_buf,
                        out_buf=self.moe_out_buf,
                        moe_ws=self.moe_ws,
                        x_zero_row_idx=self._ar_out_zero_row,
                    )
                if full_layer is not None:
                    qkv_idx_w = F.linear(x_dummy, full_layer.w_qkv_idx)
                    if n_rows == warmup_sizes[0]:
                        self.block_table_gpu[0].zero_()
                        self.row_seq_ids_gpu[:n_rows].zero_()
                        qwen4_qsa_idx_compress_prefill(
                            qkv_idx_w,
                            full_layer.idx_k_norm_w,
                            self.cos_gpu,
                            self.sin_gpu,
                            self.query_start_loc_gpu,
                            self.positions_gpu[:n_rows],
                            self.req_slots_gpu[:n_rows],
                            self.block_table_gpu[:1],
                            self.idx_k_comp_cache[full_layer.kv_idx],
                            self.idx_k_raw_tail[full_layer.kv_idx],
                            num_seqs=1,
                            max_seq_len=n_rows,
                            eps=self.cfg.rms_norm_eps,
                            n_q_heads=self.n_q_heads_local,
                        )
                        qwen4_paged_gqa_prefill_varlen_gated(
                            self.q_buf[:n_rows].zero_(),
                            self.gate_buf[:n_rows].zero_(),
                            self.k_cache[full_layer.kv_idx],
                            self.v_cache[full_layer.kv_idx],
                            self.block_table_gpu[:1],
                            self.row_seq_ids_gpu[:n_rows],
                            self.positions_gpu[:n_rows],
                            out_buf=self.attn_out_buf,
                            page_size=self.page_block_tokens,
                            query_start_loc=self.query_start_loc_gpu,
                            num_seqs=1,
                            max_seq_len=n_rows,
                            n_q_heads=self.n_q_heads_local,
                        )
                        # Pre-compile long-context QSA sparse prefill kernels
                        if (
                            not self._disable_sparse_indexer
                            and self.max_model_len > self.cfg.indexer_budget
                        ):
                            pos_sp = torch.arange(
                                self.cfg.indexer_budget,
                                self.cfg.indexer_budget + n_rows,
                                dtype=torch.int32,
                                device=self.device,
                            )
                            for use_radix_ws in (True, False):
                                qwen4_paged_gqa_prefill_sparse_varlen_gated(
                                    self.q_buf[:n_rows].zero_(),
                                    self.gate_buf[:n_rows].zero_(),
                                    qkv_idx_w,
                                    full_layer.idx_q_norm_w,
                                    self.cos_gpu,
                                    self.sin_gpu,
                                    self.k_cache[full_layer.kv_idx],
                                    self.v_cache[full_layer.kv_idx],
                                    self.idx_k_comp_cache[full_layer.kv_idx],
                                    self.block_table_gpu[:1],
                                    self.query_start_loc_gpu,
                                    pos_sp,
                                    num_seqs=1,
                                    max_seq_len=n_rows,
                                    max_kv_pos=self.cfg.indexer_budget + n_rows - 1,
                                    tile_q_buf=self.idx_q_buf,
                                    out_buf=self.attn_out_buf,
                                    scores_buf=self.idx_scores_buf if use_radix_ws else None,
                                    hist_buf=self.idx_hist_buf if use_radix_ws else None,
                                    meta_buf=self.idx_meta_buf if use_radix_ws else None,
                                    topk_buf=self.idx_topk_buf if use_radix_ws else None,
                                    partial_out_buf=self.gqa_partial_out,
                                    partial_lse_buf=self.gqa_partial_lse,
                                    topk_blocks=self.cfg.indexer_budget
                                    // self.cfg.indexer_compress_ratio,
                                    budget=self.cfg.indexer_budget,
                                    page_size=self.page_block_tokens,
                                    n_q_heads=self.n_q_heads_local,
                                )
                        # Also pre-compile long-context QSA sparse decode kernels
                        self.seq_lens_gpu[0] = self.cfg.indexer_budget + 8
                        self.slot_mapping_gpu[0] = 0
                        qwen4_attn_prologue_with_idx_decode(
                            qkv_idx_w[:1],
                            full_layer.q_norm_w,
                            full_layer.k_norm_w,
                            full_layer.idx_q_norm_w,
                            full_layer.idx_k_norm_w,
                            self.cos_gpu,
                            self.sin_gpu,
                            self.positions_gpu[:1],
                            self.req_slots_gpu[:1],
                            self.slot_mapping_gpu[:1],
                            self.k_cache[full_layer.kv_idx],
                            self.v_cache[full_layer.kv_idx],
                            self.idx_k_comp_cache[full_layer.kv_idx],
                            self.idx_k_raw_tail[full_layer.kv_idx],
                            num_active_rows=1,
                            q_out=self.q_buf,
                            gate_out=self.gate_buf,
                            idx_q_out=self.idx_q_buf,
                            write_idx_q=True,
                            page_size=self.page_block_tokens,
                            eps=self.cfg.rms_norm_eps,
                            n_q_heads=self.n_q_heads_local,
                        )
                        qwen4_paged_gqa_decode_sparse_gated(
                            self.q_buf[:1],
                            self.gate_buf[:1],
                            self.idx_q_buf[:1],
                            self.k_cache[full_layer.kv_idx],
                            self.v_cache[full_layer.kv_idx],
                            self.idx_k_comp_cache[full_layer.kv_idx],
                            self.block_table_gpu[:1],
                            self.seq_lens_gpu[:1],
                            num_active_rows=1,
                            max_seq_len=self.cfg.indexer_budget + 8,
                            scores_buf=self.idx_scores_buf,
                            partial_out_buf=self.gqa_partial_out,
                            partial_lse_buf=self.gqa_partial_lse,
                            out_buf=self.attn_out_buf,
                            hist_buf=self.idx_hist_buf,
                            meta_buf=self.idx_meta_buf,
                            topk_buf=self.idx_topk_buf,
                            topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                            budget=self.cfg.indexer_budget,
                            page_size=self.page_block_tokens,
                            n_q_heads=self.n_q_heads_local,
                        )
                    elif n_rows == 4096 and self.n_q_heads_local % 8 == 0:
                        self.block_table_gpu[0].zero_()
                        self.row_seq_ids_gpu[:n_rows].zero_()
                        qwen4_paged_gqa_prefill_varlen_gated(
                            self.q_buf[:n_rows].zero_(),
                            self.gate_buf[:n_rows].zero_(),
                            self.k_cache[full_layer.kv_idx],
                            self.v_cache[full_layer.kv_idx],
                            self.block_table_gpu[:1],
                            self.row_seq_ids_gpu[:n_rows],
                            self.positions_gpu[:n_rows],
                            out_buf=self.attn_out_buf,
                            page_size=self.page_block_tokens,
                            query_start_loc=self.query_start_loc_gpu,
                            num_seqs=1,
                            max_seq_len=n_rows,
                            n_q_heads=self.n_q_heads_local,
                        )
                    _ = F.linear(
                        self.attn_out_buf[:n_rows].zero_().reshape(n_rows, self.q_out_local_dim),
                        full_layer.w_o_proj,
                    )
            # Pre-compile distributed Gumbel-Max sampling kernel
            self.samp_temps_gpu[:1].fill_(1.0)
            self.samp_seeds_gpu[:1].fill_(1)
            qwen4_local_gumbel_top2(
                self.local_logits_buf[:1].zero_(),
                self.samp_temps_gpu[:1],
                self.samp_seeds_gpu[:1],
                local_top2_vals_buf=self.local_top2_vals_buf[:1],
                local_top2_ids_buf=self.local_top2_ids_buf[:1],
                vocab_offset=self.rank * self.vocab_per_rank,
                vocab_size=self.cfg.vocab_size,
            )
            # Pre-compile APC recurrent checkpoint save & restore kernels so live steps have 0 recompilations
            if (
                self.num_recurrent_checkpoints > 0
                and self._apc_conv_states is not None
                and self._apc_ssm_states is not None
                and self._apc_save_slot_ids_gpu is not None
                and self._apc_restore_src_gpu is not None
                and self._apc_restore_dst_gpu is not None
            ):
                if lin_layer is not None:
                    n_apc_w = warmup_sizes[0]
                    self.positions_gpu[:n_apc_w].copy_(
                        torch.arange(n_apc_w, dtype=torch.int32, device=self.device)
                    )
                    self.req_slots_gpu[:n_apc_w].zero_()
                    self.query_start_loc_gpu[0] = 0
                    self.query_start_loc_gpu[1] = n_apc_w
                    self._apc_save_slot_ids_gpu[:n_apc_w].fill_(-1)
                    self._apc_save_slot_ids_gpu[min(127, n_apc_w - 1)] = 0
                    qkvzba_w = F.linear(
                        self.ar_out_buf[:n_apc_w].zero_(), lin_layer.w_qkvzba
                    )
                    # Chunk-aligned WY + conv checkpoint save specialization
                    qwen4_linear_attn_prefill_varlen(
                        qkvzba_w,
                        self.conv_states[lin_layer.state_idx],
                        lin_layer.conv_w,
                        lin_layer.a_log,
                        lin_layer.dt_bias,
                        self.ssm_states[lin_layer.state_idx],
                        lin_layer.gated_norm_w,
                        self.query_start_loc_gpu,
                        self.positions_gpu[:n_apc_w],
                        self.req_slots_gpu[:n_apc_w],
                        num_seqs=1,
                        qkv_conv_buf=self.qkv_conv_buf,
                        attn_raw_buf=self.lin_raw_buf,
                        attn_normed_buf=self.lin_normed_buf,
                        eps=self.cfg.rms_norm_eps,
                        max_seq_len=n_apc_w,
                        gdn_wy_ws=self.gdn_wy_ws,
                        n_k_heads=self.n_k_heads_local,
                        n_v_heads=self.n_v_heads_local,
                        save_conv_state=self._apc_conv_states[lin_layer.state_idx],
                        save_ssm_state=self._apc_ssm_states[lin_layer.state_idx],
                        save_slot_ids=self._apc_save_slot_ids_gpu[:n_apc_w],
                        save_chunk_aligned=True,
                    )
                    # Unaligned / short-chunk varlen checkpoint save specialization
                    n_short = min(16, n_apc_w)
                    self.query_start_loc_gpu[1] = n_short
                    self._apc_save_slot_ids_gpu[:n_short].fill_(-1)
                    self._apc_save_slot_ids_gpu[n_short - 1] = 0
                    qwen4_linear_attn_prefill_varlen(
                        qkvzba_w[:n_short],
                        self.conv_states[lin_layer.state_idx],
                        lin_layer.conv_w,
                        lin_layer.a_log,
                        lin_layer.dt_bias,
                        self.ssm_states[lin_layer.state_idx],
                        lin_layer.gated_norm_w,
                        self.query_start_loc_gpu,
                        self.positions_gpu[:n_short],
                        self.req_slots_gpu[:n_short],
                        num_seqs=1,
                        qkv_conv_buf=self.qkv_conv_buf,
                        attn_raw_buf=self.lin_raw_buf,
                        attn_normed_buf=self.lin_normed_buf,
                        eps=self.cfg.rms_norm_eps,
                        max_seq_len=n_short,
                        gdn_wy_ws=self.gdn_wy_ws,
                        n_k_heads=self.n_k_heads_local,
                        n_v_heads=self.n_v_heads_local,
                        save_conv_state=self._apc_conv_states[lin_layer.state_idx],
                        save_ssm_state=self._apc_ssm_states[lin_layer.state_idx],
                        save_slot_ids=self._apc_save_slot_ids_gpu[:n_short],
                        save_chunk_aligned=False,
                    )
                if self.ple is not None and self._apc_ple_conv_state is not None:
                    n_ple_w = min(16, warmup_sizes[0])
                    self.query_start_loc_gpu[0] = 0
                    self.query_start_loc_gpu[1] = n_ple_w
                    self._apc_save_slot_ids_gpu[:n_ple_w].fill_(-1)
                    self._apc_save_slot_ids_gpu[n_ple_w - 1] = 0
                    qwen4_ple_ngram_varlen(
                        self.token_ids_gpu[:n_ple_w].zero_(),
                        self.positions_gpu[:n_ple_w],
                        self.req_slots_gpu[:n_ple_w],
                        self.query_start_loc_gpu,
                        self.ple_tok_hist,
                        num_seqs=1,
                        eos_id=self.cfg.eos_token_id,
                        t1_out=self.ple_t1_buf,
                        t2_out=self.ple_t2_buf,
                        save_slot_ids=self._apc_save_slot_ids_gpu[:n_ple_w],
                        save_ple_tok_hist=self._apc_ple_tok_hist,
                    )
                    qwen4_ple_dilated_conv(
                        self.hyper_buf[:n_ple_w].zero_(),
                        self.hc_norm_buf[:n_ple_w].zero_(),
                        self.ple_conv_state,
                        self.ple.conv_w,
                        self.positions_gpu[:n_ple_w],
                        self.req_slots_gpu[:n_ple_w],
                        is_decode=False,
                        num_active_rows=n_ple_w,
                        query_start_loc=self.query_start_loc_gpu,
                        num_seqs=1,
                        save_conv_state=self._apc_ple_conv_state,
                        save_slot_ids=self._apc_save_slot_ids_gpu[:n_ple_w],
                    )
                self._apc_restore_src_gpu[0] = 0
                self._apc_restore_dst_gpu[0] = self.dummy_slot
                qwen4_batch_rollback_states(
                    conv_states=self.conv_states,
                    conv_scratch=self._apc_conv_states,
                    ssm_states=self.ssm_states,
                    ssm_scratch=self._apc_ssm_states,
                    dst_slots=self._apc_restore_dst_gpu,
                    src_slots=self._apc_restore_src_gpu,
                    num_rb=1,
                    ple_conv_state=self.ple_conv_state if self.ple is not None else None,
                    ple_conv_scratch=self._apc_ple_conv_state if self.ple is not None else None,
                )
                self._apc_conv_states.zero_()
                self._apc_ssm_states.zero_()
                if self._apc_ple_conv_state is not None:
                    self._apc_ple_conv_state.zero_()
                if self._apc_ple_tok_hist is not None:
                    self._apc_ple_tok_hist.fill_(self.cfg.eos_token_id)
                self._apc_save_slot_ids_gpu.fill_(-1)
            self.conv_states.zero_()
            self.ssm_states.zero_()
            self.ple_conv_state.zero_()
            self.idx_k_comp_cache.zero_()
            self.idx_k_raw_tail.zero_()
            self.idx_hist_buf.zero_()
            torch.cuda.synchronize(self.device)

    def _calibrate_eplb(self) -> None:
        """One-time startup EPLB (Expert Parallelism Load Balancer) for Zero-A2A EP=8.

        Runs a deterministic 1024-token calibration pass through all 48 layers to
        measure each layer's natural router distribution, computes an identical
        LPT-balanced 64-expert-per-rank assignment on every rank, and migrates
        expert weights in-place via PCCL ``all_to_all_single``. Runs strictly
        outside the per-step hot path and resets all transient caches afterward.
        """
        if self.world_size <= 1 or self.pccl_group is None:
            return
        cal_rows = min(4096, self.max_step_tokens, self.num_kv_pages * self.page_block_tokens)
        if cal_rows < 128:
            return
        t0 = time.monotonic()
        n_pages = (cal_rows + self.page_block_tokens - 1) // self.page_block_tokens
        vocab_cap = min(self.cfg.vocab_size, 100000)
        tok_np = (
            ((np.arange(cal_rows, dtype=np.uint64) * np.uint64(2654435761)) & np.uint64(0x7FFFFFFF))
            % np.uint64(vocab_cap)
        ).astype(np.int32)
        pos_np = np.arange(cal_rows, dtype=np.int32)
        slot_np = np.zeros(cal_rows, dtype=np.int32)
        q_start_np = np.array([0, cal_rows], dtype=np.int32)

        with torch.inference_mode():
            self.token_ids_gpu[:cal_rows].copy_(torch.from_numpy(tok_np), non_blocking=True)
            self.positions_gpu[:cal_rows].copy_(torch.from_numpy(pos_np), non_blocking=True)
            self.req_slots_gpu[:cal_rows].zero_()
            self.slot_mapping_gpu[:cal_rows].copy_(
                torch.arange(cal_rows, dtype=torch.int32, device=self.device)
            )
            self.block_table_gpu[0].zero_()
            self.block_table_gpu[0, :n_pages].copy_(
                torch.arange(n_pages, dtype=torch.int32, device=self.device)
            )
            self.row_seq_ids_gpu[:cal_rows].zero_()
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = cal_rows

            eplb_counts: list[torch.Tensor] = []
            _ = self._forward_backbone(
                rows=cal_rows,
                num_active_rows=cal_rows,
                is_decode=False,
                num_seqs=1,
                q_start_np=q_start_np,
                slot_np=slot_np,
                pos_np=pos_np,
                tok_np=tok_np,
                eplb_counts=eplb_counts,
            )
            torch.cuda.synchronize(self.device)

            # Reset all KV/GDN/conv/PLE caches touched by the calibration pass
            self.conv_states.zero_()
            self.ssm_states.zero_()
            self.k_cache[:, :n_pages].zero_()
            self.v_cache[:, :n_pages].zero_()
            self.idx_k_comp_cache[:, :n_pages].zero_()
            self.idx_k_raw_tail.zero_()
            self.ple_conv_state.zero_()

            num_e = self.cfg.num_experts
            e_per_rank = self.experts_per_rank
            ws = self.world_size
            my_r = self.rank
            my_start = my_r * e_per_rank
            my_end = my_start + e_per_rank

            rebalanced = 0
            before_skews: list[float] = []
            after_skews: list[float] = []
            counts_stage = torch.empty((num_e,), dtype=torch.int64, device="cpu")
            for idx, layer in enumerate(self.layers):
                counts_stage.copy_(eplb_counts[idx])
                bc = [int(counts_stage[e]) for e in range(num_e)]
                mean_load = max(sum(bc) / float(ws), 1.0)
                contig_loads = [sum(bc[r * e_per_rank : (r + 1) * e_per_rank]) for r in range(ws)]
                before_skew = max(contig_loads) / mean_load
                before_skews.append(before_skew)
                if before_skew <= 1.10:
                    after_skews.append(before_skew)
                    continue

                # Deterministic LPT bin-packing (identical across all 8 ranks)
                order = sorted(range(num_e), key=lambda e: (-bc[e], e))
                loads = [0] * ws
                cnts = [0] * ws
                new_owner = [0] * num_e
                new_slot = [0] * num_e
                for e in order:
                    dst = min((r for r in range(ws) if cnts[r] < e_per_rank), key=lambda r: (loads[r], r))
                    new_owner[e] = dst
                    new_slot[e] = cnts[dst]
                    loads[dst] += bc[e]
                    cnts[dst] += 1
                after_skews.append(max(loads) / mean_load)

                # Pack outgoing experts grouped by destination rank
                send_by_dst: list[list[int]] = [[] for _ in range(ws)]
                for e in range(my_start, my_end):
                    send_by_dst[new_owner[e]].append(e - my_start)
                send_splits = [len(v) for v in send_by_dst]
                send_local_idx = [loc for v in send_by_dst for loc in v]

                # Compute incoming expert order grouped by source rank
                recv_by_src: list[list[int]] = [[] for _ in range(ws)]
                for src in range(ws):
                    for e in range(src * e_per_rank, (src + 1) * e_per_rank):
                        if new_owner[e] == my_r:
                            recv_by_src[src].append(new_slot[e])
                recv_splits = [len(v) for v in recv_by_src]
                recv_dst_slots = [sl for v in recv_by_src for sl in v]

                send_idx_t = torch.tensor(send_local_idx, dtype=torch.long, device=self.device)
                recv_dst_t = torch.tensor(recv_dst_slots, dtype=torch.long, device=self.device)

                # Exchange w_experts_gu in-place
                send_gu = layer.moe.w_experts_gu.index_select(0, send_idx_t).contiguous()
                recv_gu = torch.empty_like(send_gu)
                dist.all_to_all_single(
                    recv_gu,
                    send_gu,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                    group=self.pccl_group,
                )
                layer.moe.w_experts_gu.index_copy_(0, recv_dst_t, recv_gu)
                del send_gu, recv_gu

                # Exchange w_experts_down in-place
                send_dn = layer.moe.w_experts_down.index_select(0, send_idx_t).contiguous()
                recv_dn = torch.empty_like(send_dn)
                dist.all_to_all_single(
                    recv_dn,
                    send_dn,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                    group=self.pccl_group,
                )
                layer.moe.w_experts_down.index_copy_(0, recv_dst_t, recv_dn)
                del send_dn, recv_dn

                # Update expert_to_local lookup table in-place
                e2l_list = [new_slot[e] if new_owner[e] == my_r else -1 for e in range(num_e)]
                layer.moe.expert_to_local.copy_(
                    torch.tensor(e2l_list, dtype=torch.int32, device=self.device)
                )
                rebalanced += 1

            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            dist.barrier(group=self.exchange_group)
            if self.rank == 0 and before_skews:
                b_mean = sum(before_skews) / len(before_skews)
                a_mean = sum(after_skews) / len(after_skews)
                print(
                    f"[EPLB] rebalanced {rebalanced}/{len(self.layers)} layers in "
                    f"{time.monotonic() - t0:.2f}s (cal_rows={cal_rows}, "
                    f"mean_skew {b_mean:.2f}x -> {a_mean:.2f}x)",
                    flush=True,
                )

    def _capture_decode_graphs(self) -> None:
        capture_stream = torch.cuda.Stream(device=self.device)
        graph_pool = torch.cuda.graph_pool_handle()
        capture_mtp_h = self.target_multi_hidden_buf is not None
        for b in QWEN4_DECODE_GRAPH_BUCKETS:
            if b > self.max_seqs:
                continue
            self.token_ids_gpu[:b].zero_()
            self.positions_gpu[:b].fill_(1)
            self.req_slots_gpu[:b].copy_(
                torch.arange(b, dtype=torch.int32, device=self.device)
            )
            self.slot_mapping_gpu[:b].fill_(self.dummy_kv_page * self.page_block_tokens)
            self.seq_lens_gpu[:b].fill_(2)
            self.block_table_gpu[:b].fill_(self.dummy_kv_page)
            self.rope_positions_gpu[:b].copy_(self.positions_gpu[:b])

            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    h = self._forward_backbone(
                        rows=b,
                        num_active_rows=b,
                        is_decode=True,
                        num_seqs=b,
                        capture_multi_hidden=capture_mtp_h,
                    )
                    self._sample_rows_into_argmax(h, None, b, all_ranks=True)
            capture_stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                h = self._forward_backbone(
                    rows=b,
                    num_active_rows=b,
                    is_decode=True,
                    num_seqs=b,
                    capture_multi_hidden=capture_mtp_h,
                )
                self._sample_rows_into_argmax(h, None, b, all_ranks=True)
            capture_stream.synchronize()
            self.decode_graphs[b] = g

            # Capture length-bucketed long-context (>2048) QSA Block-4 Top-512 sparse decode Graphs
            if not self._disable_sparse_indexer and self.max_model_len > self.cfg.indexer_budget:
                lc_tiers = resolve_qwen4_longctx_seq_tiers(
                    self.max_model_len, indexer_budget=self.cfg.indexer_budget
                )
                for tier_len in lc_tiers:
                    if b > qwen4_longctx_tier_max_batch(tier_len, self.max_seqs):
                        continue
                    self.seq_lens_gpu[:b].fill_(self.cfg.indexer_budget + 8)
                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            h_lc = self._forward_backbone(
                                rows=b,
                                num_active_rows=b,
                                is_decode=True,
                                num_seqs=b,
                                is_longctx=True,
                                max_decode_seq_len=tier_len,
                                capture_multi_hidden=capture_mtp_h,
                            )
                            self._sample_rows_into_argmax(h_lc, None, b, all_ranks=True)
                    capture_stream.synchronize()

                    g_lc = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_lc, pool=graph_pool, stream=capture_stream):
                        h_lc = self._forward_backbone(
                            rows=b,
                            num_active_rows=b,
                            is_decode=True,
                            num_seqs=b,
                            is_longctx=True,
                            max_decode_seq_len=tier_len,
                            capture_multi_hidden=capture_mtp_h,
                        )
                        self._sample_rows_into_argmax(h_lc, None, b, all_ranks=True)
                    capture_stream.synchronize()
                    self.longctx_decode_graphs.setdefault(tier_len, {})[b] = g_lc

        # Reset states polluted by warmup/capture
        self.conv_states.zero_()
        self.ssm_states.zero_()
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_k_comp_cache.zero_()
        self.idx_k_raw_tail.zero_()
        self.idx_hist_buf.zero_()
        self.ple_tok_hist.fill_(self.cfg.eos_token_id)
        self.ple_conv_state.zero_()
        torch.cuda.synchronize(self.device)

    def _capture_verify_and_mtp_graphs(self) -> None:
        """Capture CUDA Graphs for target verify (M = b * (1 + K)) and MTP-K draft."""
        if self._verify_save_slot_ids_gpu is None:
            return
        width = self.num_spec_tokens + 1
        capture_stream = torch.cuda.Stream(device=self.device)
        graph_pool = torch.cuda.graph_pool_handle()
        max_verify_b = min(self.max_seqs, self.mtp_max_batch_size)
        if not self.runtime_config.disable_verify_graphs:
            assert self._vg_slab is not None
            vg = self._vg_slab.gpu
            saved_gpu_bufs = (
                self.token_ids_gpu,
                self.positions_gpu,
                self.rope_positions_gpu,
                self.req_slots_gpu,
                self.row_seq_ids_gpu,
                self.slot_mapping_gpu,
                self.query_start_loc_gpu,
                self.seq_lens_gpu,
            )
            self.token_ids_gpu = vg["token_ids"]
            self.positions_gpu = vg["positions"]
            self.rope_positions_gpu = vg["rope_positions"]
            self.req_slots_gpu = vg["req_slots"]
            self.row_seq_ids_gpu = vg["row_seq_ids"]
            self.slot_mapping_gpu = vg["slot_mapping"]
            self.query_start_loc_gpu = vg["query_start_loc"]
            self.seq_lens_gpu = vg["seq_lens"]
            vg_save_slots_gpu = vg["save_slot_ids"]
            snap_ple_in_graph = self.ple is not None and self._verify_ple_hist_snap is not None
            try:
                for b in QWEN4_VERIFY_GRAPH_BUCKETS:
                    rows = b * width
                    if b > max_verify_b or rows > self.max_step_tokens:
                        continue
                    self.token_ids_gpu[:rows].zero_()
                    self.positions_gpu[:rows].copy_(
                        torch.arange(1, width + 1, dtype=torch.int32, device=self.device).repeat(b)
                    )
                    self.rope_positions_gpu[:rows].copy_(self.positions_gpu[:rows])
                    self.req_slots_gpu[:rows].copy_(
                        torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(
                            width
                        )
                    )
                    self.row_seq_ids_gpu[:rows].copy_(
                        torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(
                            width
                        )
                    )
                    self.query_start_loc_gpu[: b + 1].copy_(
                        torch.arange(0, rows + 1, width, dtype=torch.int32, device=self.device)
                    )
                    self.seq_lens_gpu[:b].fill_(width + 1)
                    self.block_table_gpu[:b].fill_(self.dummy_kv_page)
                    dummy_slot_base = self.dummy_kv_page * self.page_block_tokens
                    self.slot_mapping_gpu[:rows].copy_(
                        (
                            dummy_slot_base
                            + torch.arange(1, width + 1, dtype=torch.int64, device=self.device)
                        ).repeat(b)
                    )
                    save_slots = torch.full((rows,), -1, dtype=torch.int32, device=self.device)
                    for s_i in range(b):
                        for j in range(width - 1):
                            save_slots[s_i * width + j] = s_i * self._verify_scratch_stride + j
                    vg_save_slots_gpu[:rows].copy_(save_slots)

                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            if snap_ple_in_graph and self._verify_ple_hist_snap is not None:
                                self._verify_ple_hist_snap.copy_(self.ple_tok_hist[: self.max_seqs])
                            h = self._forward_backbone(
                                rows=rows,
                                num_active_rows=rows,
                                is_decode=False,
                                num_seqs=b,
                                save_slot_ids_gpu=vg_save_slots_gpu[:rows],
                                capture_multi_hidden=True,
                                verify_width=width,
                            )
                            self._sample_rows_into_argmax(h, None, rows, all_ranks=True)
                    capture_stream.synchronize()

                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                        if snap_ple_in_graph and self._verify_ple_hist_snap is not None:
                            self._verify_ple_hist_snap.copy_(self.ple_tok_hist[: self.max_seqs])
                        h = self._forward_backbone(
                            rows=rows,
                            num_active_rows=rows,
                            is_decode=False,
                            num_seqs=b,
                            save_slot_ids_gpu=vg_save_slots_gpu[:rows],
                            capture_multi_hidden=True,
                            verify_width=width,
                        )
                        self._sample_rows_into_argmax(h, None, rows, all_ranks=True)
                    capture_stream.synchronize()
                    self.verify_graphs[b] = g

                    # Capture length-bucketed long-context (>2048) sparse verify CUDA Graphs
                    if (
                        not self._disable_sparse_indexer
                        and self.max_model_len > self.cfg.indexer_budget
                    ):
                        lc_tiers = resolve_qwen4_longctx_seq_tiers(
                            self.max_model_len, indexer_budget=self.cfg.indexer_budget
                        )
                        lc_base = self.cfg.indexer_budget + 8
                        for tier_len in lc_tiers:
                            if b > qwen4_longctx_tier_max_batch(tier_len, max_verify_b):
                                continue
                            self.positions_gpu[:rows].copy_(
                                torch.arange(
                                    lc_base, lc_base + width, dtype=torch.int32, device=self.device
                                ).repeat(b)
                            )
                            self.rope_positions_gpu[:rows].copy_(self.positions_gpu[:rows])
                            self.seq_lens_gpu[:b].fill_(lc_base + width)
                            with torch.cuda.stream(capture_stream):
                                for _ in range(2):
                                    if snap_ple_in_graph and self._verify_ple_hist_snap is not None:
                                        self._verify_ple_hist_snap.copy_(
                                            self.ple_tok_hist[: self.max_seqs]
                                        )
                                    h_lc = self._forward_backbone(
                                        rows=rows,
                                        num_active_rows=rows,
                                        is_decode=False,
                                        num_seqs=b,
                                        is_longctx=True,
                                        max_decode_seq_len=tier_len,
                                        save_slot_ids_gpu=vg_save_slots_gpu[:rows],
                                        capture_multi_hidden=True,
                                        verify_width=width,
                                    )
                                    self._sample_rows_into_argmax(h_lc, None, rows, all_ranks=True)
                            capture_stream.synchronize()

                            g_lc = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g_lc, pool=graph_pool, stream=capture_stream):
                                if snap_ple_in_graph and self._verify_ple_hist_snap is not None:
                                    self._verify_ple_hist_snap.copy_(
                                        self.ple_tok_hist[: self.max_seqs]
                                    )
                                h_lc = self._forward_backbone(
                                    rows=rows,
                                    num_active_rows=rows,
                                    is_decode=False,
                                    num_seqs=b,
                                    is_longctx=True,
                                    max_decode_seq_len=tier_len,
                                    save_slot_ids_gpu=vg_save_slots_gpu[:rows],
                                    capture_multi_hidden=True,
                                    verify_width=width,
                                )
                                self._sample_rows_into_argmax(h_lc, None, rows, all_ranks=True)
                            capture_stream.synchronize()
                            self.longctx_verify_graphs.setdefault(tier_len, {})[b] = g_lc
            finally:
                (
                    self.token_ids_gpu,
                    self.positions_gpu,
                    self.rope_positions_gpu,
                    self.req_slots_gpu,
                    self.row_seq_ids_gpu,
                    self.slot_mapping_gpu,
                    self.query_start_loc_gpu,
                    self.seq_lens_gpu,
                ) = saved_gpu_bufs

        if self.mtp_drafter is not None:
            self.mtp_drafter.capture_graphs(graph_pool, capture_stream)

        # Pre-compile fused rollback kernels before serving so zero JIT occurs on the hot path
        if (
            self._verify_conv_scratch is not None
            and self._verify_ssm_scratch is not None
            and self._rb_dst_slots_gpu is not None
            and self._rb_src_slots_gpu is not None
        ):
            self._rb_dst_slots_gpu[:1].fill_(self.dummy_slot)
            self._rb_src_slots_gpu[:1].zero_()
            if self._rb_hist_snap_flag_gpu is not None:
                self._rb_hist_snap_flag_gpu[:1].zero_()
            if self._rb_hist_t0_gpu is not None and self._rb_hist_t1_gpu is not None:
                self._rb_hist_t0_gpu[:1].fill_(self.cfg.eos_token_id)
                self._rb_hist_t1_gpu[:1].fill_(self.cfg.eos_token_id)
            qwen4_batch_rollback_states(
                conv_states=self.conv_states,
                conv_scratch=self._verify_conv_scratch,
                ssm_states=self.ssm_states,
                ssm_scratch=self._verify_ssm_scratch,
                dst_slots=self._rb_dst_slots_gpu,
                src_slots=self._rb_src_slots_gpu,
                num_rb=1,
                ple_conv_state=self.ple_conv_state if self.ple is not None else None,
                ple_conv_scratch=self._verify_ple_conv_scratch if self.ple is not None else None,
                ple_tok_hist=self.ple_tok_hist if self.ple is not None else None,
                ple_hist_snap=self._verify_ple_hist_snap if self.ple is not None else None,
                hist_t0=self._rb_hist_t0_gpu if self.ple is not None else None,
                hist_t1=self._rb_hist_t1_gpu if self.ple is not None else None,
                hist_snap_flag=self._rb_hist_snap_flag_gpu if self.ple is not None else None,
            )

        # Reset all states polluted by verify/MTP warmup & capture
        self.conv_states.zero_()
        self.ssm_states.zero_()
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_k_comp_cache.zero_()
        self.idx_k_raw_tail.zero_()
        self.idx_hist_buf.zero_()
        self.ple_tok_hist.fill_(self.cfg.eos_token_id)
        self.ple_conv_state.zero_()
        torch.cuda.synchronize(self.device)
        if self.rank == 0:
            lc_vg_summary = {
                tier: sorted(g_map.keys())
                for tier, g_map in sorted(self.longctx_verify_graphs.items())
            }
            print(
                f"[MTP] captured verify_graphs={sorted(self.verify_graphs.keys())}, "
                f"longctx_verify_graphs={lc_vg_summary} "
                f"(width={width}, max_batch={self.mtp_max_batch_size})",
                flush=True,
            )

    def _apply_stochastic_sampling(
        self,
        plan: StepPlanView,
        local_logits: torch.Tensor,
        num_sample: int,
        *,
        use_penalty: bool,
        use_logit_mask: bool = False,
        sample_slots_np: np.ndarray,
    ) -> None:
        if (
            not use_penalty
            and not use_logit_mask
            and num_sample > 0
            and num_sample <= self.icn_comm.max_top2_rows
            and num_sample <= self.samp_temps_cpu.shape[0]
        ):
            tk_np = plan.top_k(num_sample)
            tp_np = plan.top_p(num_sample)
            if bool((tk_np <= 0).all()) and bool((tp_np >= 1.0).all()):
                np.copyto(
                    self.samp_temps_cpu.numpy()[:num_sample],
                    plan.temperatures(num_sample),
                )
                np.copyto(
                    self.samp_seeds_cpu.numpy()[:num_sample],
                    plan.rng_seeds(num_sample).view(np.int64),
                )
                self.samp_temps_gpu[:num_sample].copy_(
                    self.samp_temps_cpu[:num_sample], non_blocking=True
                )
                self.samp_seeds_gpu[:num_sample].copy_(
                    self.samp_seeds_cpu[:num_sample], non_blocking=True
                )
                qwen4_local_gumbel_top2(
                    local_logits,
                    self.samp_temps_gpu[:num_sample],
                    self.samp_seeds_gpu[:num_sample],
                    local_top2_vals_buf=self.local_top2_vals_buf[:num_sample],
                    local_top2_ids_buf=self.local_top2_ids_buf[:num_sample],
                    vocab_offset=self.rank * self.vocab_per_rank,
                    vocab_size=self.cfg.vocab_size,
                )
                self.icn_comm.gather_top2_from_local_pairs(
                    local_top2_vals_buf=self.local_top2_vals_buf[:num_sample],
                    local_top2_ids_buf=self.local_top2_ids_buf[:num_sample],
                    out_tokens=self.out_tokens_gpu[:num_sample],
                    out_logprob_bits=self.out_logprobs_gpu[:num_sample],
                    vocab_per_rank=self.vocab_per_rank,
                )
                return

        full_ag = (
            self.full_logits_ag_buf[:num_sample]
            if num_sample <= self.full_logits_ag_buf.shape[0]
            else torch.empty(
                (num_sample, self.world_size * self.vocab_per_rank),
                dtype=torch.bfloat16,
                device=self.device,
            )
        )
        self.icn_comm.all_gather_bf16(local_logits, output=full_ag)
        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=full_ag[:, : self.cfg.vocab_size],
            count=num_sample,
            vocab_size=self.cfg.vocab_size,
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
            penalty_state=self.penalty_state,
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
                "received StepOpcode::EncodeMultimodal on a text-only Qwen4ExpSailStepRunner"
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
    def launch(self, plan: StepPlanView, header: StepHeader) -> _Qwen4LaunchedStep | None:
        total_tokens = int(header.num_encoder_tokens)
        num_seqs = int(header.num_seqs)
        num_sample = int(header.num_sample_rows)
        if total_tokens == 0 or num_seqs == 0:
            return None

        parity = int(header.step_id) & 1
        self.start_events[parity].record()

        flags = int(header.flags)
        is_decode = bool(flags & STEP_FLAG_DECODE_ONLY) and total_tokens == num_seqs
        use_dev_tok = bool(flags & STEP_FLAG_DEVICE_TOKENS) and is_decode
        is_sampling = bool(flags & STEP_FLAG_SAMPLING)
        is_penalty = bool(flags & STEP_FLAG_PENALTY)
        is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
        is_multimodal = bool(flags & STEP_FLAG_MULTIMODAL)
        need_stochastic_path = is_sampling or is_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        seq_lens_np = plan.seq_lens(num_seqs)
        sample_rows_np = plan.sample_row_indices(num_sample)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.max_pages_per_seq]

        is_speculative = (
            self.mtp_drafter is not None or int(getattr(header, "is_dspark_verify", 0)) != 0
        )
        restored_seq_indices: frozenset[int] = frozenset()
        apc_save_ids_np: np.ndarray | None = None
        if self.num_recurrent_checkpoints > 0 and not bool(flags & STEP_FLAG_DECODE_ONLY):
            restore_np = plan.compressor_slot_ids(num_seqs)
            restored_indices = np.flatnonzero(restore_np >= 0)
            if len(restored_indices) > 0:
                restored_seq_indices = frozenset(int(i) for i in restored_indices)
                assert (
                    self._apc_conv_states is not None
                    and self._apc_ssm_states is not None
                    and self._apc_restore_src_cpu is not None
                    and self._apc_restore_src_gpu is not None
                    and self._apc_restore_dst_cpu is not None
                    and self._apc_restore_dst_gpu is not None
                )
                n_rest = len(restored_indices)
                src_slots_np = restore_np[restored_indices].astype(np.int32, copy=False)
                dst_slots_np = slot_np[q_start_np[restored_indices]].astype(np.int32, copy=False)
                self._apc_restore_src_cpu[:n_rest].numpy()[:] = src_slots_np
                self._apc_restore_dst_cpu[:n_rest].numpy()[:] = dst_slots_np
                self._apc_restore_src_gpu[:n_rest].copy_(
                    self._apc_restore_src_cpu[:n_rest], non_blocking=True
                )
                self._apc_restore_dst_gpu[:n_rest].copy_(
                    self._apc_restore_dst_cpu[:n_rest], non_blocking=True
                )
                qwen4_batch_rollback_states(
                    conv_states=self.conv_states,
                    conv_scratch=self._apc_conv_states,
                    ssm_states=self.ssm_states,
                    ssm_scratch=self._apc_ssm_states,
                    dst_slots=self._apc_restore_dst_gpu,
                    src_slots=self._apc_restore_src_gpu,
                    num_rb=n_rest,
                    ple_conv_state=self.ple_conv_state if self.ple is not None else None,
                    ple_conv_scratch=self._apc_ple_conv_state if self.ple is not None else None,
                )
                if self.ple is not None and self._apc_ple_tok_hist is not None:
                    src_i64 = self._apc_restore_src_gpu[:n_rest].to(torch.int64)
                    dst_i64 = self._apc_restore_dst_gpu[:n_rest].to(torch.int64)
                    self.ple_tok_hist.index_copy_(
                        0, dst_i64, self._apc_ple_tok_hist.index_select(0, src_i64)
                    )
            raw_save = plan.replay_mask(total_tokens)
            if bool(np.any(raw_save != 0xFF)):
                apc_save_ids_np = np.where(raw_save == 0xFF, -1, raw_save.astype(np.int32))
        max_decode_seq_len = int(seq_lens_np.max()) if is_decode else 0
        is_longctx = (
            is_decode
            and not self._disable_sparse_indexer
            and max_decode_seq_len > self.cfg.indexer_budget
        )
        bucket = 0
        active_decode_graph: torch.cuda.CUDAGraph | None = None
        if is_decode and self.decode_graph_enabled and num_sample == num_seqs and apc_save_ids_np is None:
            if is_longctx:
                sel = select_qwen4_longctx_graph(
                    num_seqs, max_decode_seq_len, self.longctx_decode_graphs
                )
                if sel is not None:
                    _, bucket, active_decode_graph = sel
            else:
                cand = _select_qwen4_decode_bucket(num_seqs, self.max_seqs)
                if cand in self.decode_graphs:
                    bucket = cand
                    active_decode_graph = self.decode_graphs[cand]
        use_decode_graph = active_decode_graph is not None

        if use_decode_graph:
            self.slots_cpu[:num_seqs].numpy()[:] = slot_np.astype(np.int64)
            self.slots_gpu[:num_seqs].copy_(self.slots_cpu[:num_seqs], non_blocking=True)

            if not use_dev_tok:
                t_c = self.token_ids_cpu[:bucket].numpy()
                t_c[:num_seqs] = tok_np
                if bucket > num_seqs:
                    t_c[num_seqs:bucket] = 0
                self.token_ids_gpu[:bucket].copy_(self.token_ids_cpu[:bucket], non_blocking=True)
            else:
                torch.index_select(
                    self.slot_last_tok_gpu,
                    0,
                    self.slots_gpu[:num_seqs],
                    out=self.token_ids_gpu[:num_seqs],
                )
                if bucket > num_seqs:
                    self.token_ids_gpu[num_seqs:bucket].zero_()

            p_c = self.positions_cpu[:bucket].numpy()
            p_c[:num_seqs] = pos_np
            if bucket > num_seqs:
                p_c[num_seqs:bucket] = 1
            self.positions_gpu[:bucket].copy_(self.positions_cpu[:bucket], non_blocking=True)

            rp_c = self.rope_positions_cpu[:bucket].numpy()
            rp_c[:num_seqs] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
            if bucket > num_seqs:
                rp_c[num_seqs:bucket] = 1
            self.rope_positions_gpu[:bucket].copy_(
                self.rope_positions_cpu[:bucket], non_blocking=True
            )

            rs_c = self.req_slots_cpu[:bucket].numpy()
            rs_c[:num_seqs] = slot_np
            if bucket > num_seqs:
                rs_c[num_seqs:bucket] = self.dummy_slot
            self.req_slots_gpu[:bucket].copy_(self.req_slots_cpu[:bucket], non_blocking=True)

            sl_c = self.seq_lens_cpu[:bucket].numpy()
            sl_c[:num_seqs] = seq_lens_np
            if bucket > num_seqs:
                sl_c[num_seqs:bucket] = 1
            self.seq_lens_gpu[:bucket].copy_(self.seq_lens_cpu[:bucket], non_blocking=True)

            active_pages = compute_qwen4_active_pages(
                max_decode_seq_len, self.page_block_tokens, self.max_pages_per_seq
            )
            bt_c = self.block_table_cpu[:bucket, :active_pages].numpy()
            bt_c[:num_seqs] = pt_np[slot_np, :active_pages]
            if bucket > num_seqs:
                bt_c[num_seqs:bucket] = self.dummy_kv_page
            self.block_table_gpu[:bucket, :active_pages].copy_(
                self.block_table_cpu[:bucket, :active_pages], non_blocking=True
            )

            pos_i64 = pos_np.astype(np.int64)
            p_col = np.clip(pos_i64 // self.page_block_tokens, 0, self.max_pages_per_seq - 1)
            phys_p = pt_np[slot_np, p_col].astype(np.int64)
            sm_c = self.slot_mapping_cpu[:bucket].numpy()
            sm_c[:num_seqs] = phys_p * self.page_block_tokens + (pos_i64 % self.page_block_tokens)
            if bucket > num_seqs:
                sm_c[num_seqs:bucket] = -1
            self.slot_mapping_gpu[:bucket].copy_(
                self.slot_mapping_cpu[:bucket], non_blocking=True
            )

            assert active_decode_graph is not None
            active_decode_graph.replay()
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
                    phase="decode",
                    num_tokens=num_seqs,
                    bucket=bucket,
                    used_graph=True,
                )
                payload_b = bucket * self.cfg.hidden_size * 2
                ar_exec = (
                    "oneshot_icn"
                    if payload_b <= int(self.runtime_config.sail_ar_oneshot_max_bytes)
                    else (
                        "ring4_icn"
                        if self.runtime_config.sail_ar_algo == "ring4_icn"
                        else "hier_icn"
                    )
                )
                self.exec_auditor.record_collective(
                    "icn_allreduce",
                    algo_configured=str(self.runtime_config.sail_ar_algo),
                    algo_executed=ar_exec,
                    payload_bytes=payload_b,
                    is_fallback=False,
                )

            # Commit device-resident next token for `STEP_FLAG_DEVICE_TOKENS`
            self.slot_last_tok_gpu.index_copy_(
                0,
                self.slots_gpu[:num_seqs],
                self.out_tokens_gpu[:num_seqs, 0].to(torch.int64),
            )

            if self.is_result_rank or is_speculative:
                self.out_tokens_cpu[parity, :num_seqs].copy_(
                    self.out_tokens_gpu[:num_seqs], non_blocking=True
                )
                self.out_logprobs_cpu[parity, :num_seqs].copy_(
                    self.out_logprobs_gpu[:num_seqs], non_blocking=True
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
            verify_seq_indices = find_qwen4_spec_verify_seq_indices(
                q_start_np,
                sample_rows_np,
                is_speculative=is_speculative,
                is_decode=is_decode,
            )
            has_spec_verify_seqs = bool(verify_seq_indices)
            verify_is_longctx = (
                not self._disable_sparse_indexer
                and int(pos_np.max()) >= self.cfg.indexer_budget
            )
            width = self.num_spec_tokens + 1
            v_bucket = 0
            active_verify_graph: torch.cuda.CUDAGraph | None = None
            if (
                is_spec_verify
                and not need_stochastic_path
                and apc_save_ids_np is None
                and is_qwen4_verify_graph_eligible(q_lens, width)
            ):
                if verify_is_longctx:
                    sel_v = select_qwen4_longctx_graph(
                        num_seqs, int(pos_np.max()) + 1, self.longctx_verify_graphs
                    )
                    if sel_v is not None:
                        _, v_bucket, active_verify_graph = sel_v
                else:
                    cand_v = select_qwen4_verify_bucket(num_seqs, self.verify_graphs)
                    if cand_v > 0:
                        v_bucket = cand_v
                        active_verify_graph = self.verify_graphs[cand_v]
            use_verify_graph = active_verify_graph is not None
            copy_seqs = v_bucket if use_verify_graph else num_seqs
            copy_rows = v_bucket * width if use_verify_graph else total_tokens

            if self.exec_auditor.enabled:
                if use_verify_graph:
                    self.exec_auditor.record_graph_step(
                        phase="verify",
                        num_tokens=total_tokens,
                        bucket=v_bucket,
                        used_graph=True,
                    )
                else:
                    is_decode_only = bool(header.flags & STEP_FLAG_DECODE_ONLY)
                    eager_phase = (
                        "verify"
                        if is_spec_verify
                        else ("decode" if is_decode_only else "prefill")
                    )
                    eager_reason = (
                        "spec_verify_eager_or_stochastic"
                        if is_spec_verify
                        else (
                            "decode_sampling_or_bucket_miss"
                            if is_decode_only
                            else "varlen_prefill_or_mixed"
                        )
                    )
                    self.exec_auditor.record_graph_step(
                        phase=eager_phase,
                        num_tokens=total_tokens,
                        bucket=0,
                        used_graph=False,
                        fallback_reason=eager_reason,
                    )
                payload_b = copy_rows * self.cfg.hidden_size * 2
                pccl_min = int(self.runtime_config.sail_ar_pccl_min_bytes)
                ar_exec = (
                    "pccl"
                    if (self.pccl_group is not None and payload_b >= pccl_min)
                    else (
                        "oneshot_icn"
                        if payload_b <= int(self.runtime_config.sail_ar_oneshot_max_bytes)
                        else (
                            "ring4_icn"
                            if self.runtime_config.sail_ar_algo == "ring4_icn"
                            else "hier_icn"
                        )
                    )
                )
                self.exec_auditor.record_collective(
                    "icn_allreduce",
                    algo_configured=str(self.runtime_config.sail_ar_algo),
                    algo_executed=ar_exec,
                    payload_bytes=payload_b,
                    is_fallback=False,
                )

            if use_verify_graph and self._vg_slab is not None:
                vg_np = self._vg_slab.np
                t_c = vg_np["token_ids"]
                t_c[:total_tokens] = tok_np
                if copy_rows > total_tokens:
                    t_c[total_tokens:copy_rows] = 0

                p_c = vg_np["positions"]
                p_c[:total_tokens] = pos_np
                if copy_rows > total_tokens:
                    p_c[total_tokens:copy_rows] = 0

                rp_c = vg_np["rope_positions"]
                if bool(np.any(self._slot_mrope_deltas_np)):
                    rp_c[:total_tokens] = np.maximum(
                        0, pos_np + self._slot_mrope_deltas_np[slot_np]
                    )
                else:
                    rp_c[:total_tokens] = pos_np
                if copy_rows > total_tokens:
                    rp_c[total_tokens:copy_rows] = 0

                rs_c = vg_np["req_slots"]
                rs_c[:total_tokens] = slot_np
                if copy_rows > total_tokens:
                    rs_c[total_tokens:copy_rows] = self.dummy_slot

                qsl_c = vg_np["query_start_loc"]
                qsl_c[: num_seqs + 1] = q_start_np
                if copy_seqs > num_seqs:
                    qsl_c[num_seqs + 1 : copy_seqs + 1] = total_tokens

                sl_c = vg_np["seq_lens"]
                sl_c[:num_seqs] = seq_lens_np
                if copy_seqs > num_seqs:
                    sl_c[num_seqs:copy_seqs] = 1

                rseq_c = vg_np["row_seq_ids"]
                rseq_c[:total_tokens] = np.repeat(np.arange(num_seqs, dtype=np.int32), q_lens)
                if copy_rows > total_tokens:
                    rseq_c[total_tokens:copy_rows] = 0

                pos_i64 = pos_np.astype(np.int64)
                p_col = np.clip(pos_i64 // self.page_block_tokens, 0, self.max_pages_per_seq - 1)
                phys_p = pt_np[slot_np, p_col].astype(np.int64)
                sm_c = vg_np["slot_mapping"]
                sm_c[:total_tokens] = phys_p * self.page_block_tokens + (
                    pos_i64 % self.page_block_tokens
                )
                if copy_rows > total_tokens:
                    sm_c[total_tokens:copy_rows] = -1

                save_np = vg_np["save_slot_ids"]
                save_np[:copy_rows] = -1
                if num_seqs > 0 and width > 1:
                    base_s = (
                        np.arange(num_seqs, dtype=np.int32)[:, None] * self._verify_scratch_stride
                    )
                    offs_s = np.arange(width - 1, dtype=np.int32)[None, :]
                    save_np[: num_seqs * width].reshape(num_seqs, width)[:, :-1] = base_s + offs_s

                active_pages = compute_qwen4_active_pages(
                    int(seq_lens_np.max()), self.page_block_tokens, self.max_pages_per_seq
                )
                bt_c = self._block_table_np[:copy_seqs, :active_pages]
                bt_c[:num_seqs] = pt_np[seq_slots_np, :active_pages]
                if copy_seqs > num_seqs:
                    bt_c[num_seqs:copy_seqs] = self.dummy_kv_page

                self._vg_slab.copy_to_device()
                self.block_table_gpu[:copy_seqs, :active_pages].copy_(
                    self.block_table_cpu[:copy_seqs, :active_pages], non_blocking=True
                )
                assert active_verify_graph is not None
                active_verify_graph.replay()
            else:
                if use_dev_tok:
                    self.slots_cpu[:num_seqs].numpy()[:] = seq_slots_np.astype(np.int64)
                    self.slots_gpu[:num_seqs].copy_(self.slots_cpu[:num_seqs], non_blocking=True)
                    torch.index_select(
                        self.slot_last_tok_gpu,
                        0,
                        self.slots_gpu[:num_seqs],
                        out=self.token_ids_gpu[:num_seqs],
                    )
                else:
                    t_c = self.token_ids_cpu[:copy_rows].numpy()
                    t_c[:total_tokens] = tok_np
                    if copy_rows > total_tokens:
                        t_c[total_tokens:copy_rows] = 0
                    self.token_ids_gpu[:copy_rows].copy_(
                        self.token_ids_cpu[:copy_rows], non_blocking=True
                    )

                p_c = self.positions_cpu[:copy_rows].numpy()
                p_c[:total_tokens] = pos_np
                if copy_rows > total_tokens:
                    p_c[total_tokens:copy_rows] = 0
                self.positions_gpu[:copy_rows].copy_(
                    self.positions_cpu[:copy_rows], non_blocking=True
                )

                # Clear stale multimodal slot state when a recycled slot starts a fresh text-only prompt.
                if not is_decode and not is_spec_verify:
                    for s_i in range(num_seqs):
                        beg = int(q_start_np[s_i])
                        if int(pos_np[beg]) == 0:
                            s_slot = int(slot_np[beg])
                            if s_slot in self._slot_mm_fresh:
                                self._slot_mm_fresh.discard(s_slot)
                            elif not is_multimodal:
                                self._slot_mm_states.pop(s_slot, None)
                                self._slot_mrope_deltas_np[s_slot] = 0

                rp_c = self.rope_positions_cpu[:copy_rows].numpy()
                rp_c[:total_tokens] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
                if copy_rows > total_tokens:
                    rp_c[total_tokens:copy_rows] = 0
                self.rope_positions_gpu[:copy_rows].copy_(
                    self.rope_positions_cpu[:copy_rows], non_blocking=True
                )

                rs_c = self.req_slots_cpu[:copy_rows].numpy()
                rs_c[:total_tokens] = slot_np
                if copy_rows > total_tokens:
                    rs_c[total_tokens:copy_rows] = self.dummy_slot
                self.req_slots_gpu[:copy_rows].copy_(
                    self.req_slots_cpu[:copy_rows], non_blocking=True
                )

                qsl_c = self.query_start_loc_cpu[: copy_seqs + 1].numpy()
                qsl_c[: num_seqs + 1] = q_start_np
                if copy_seqs > num_seqs:
                    qsl_c[num_seqs + 1 : copy_seqs + 1] = total_tokens
                self.query_start_loc_gpu[: copy_seqs + 1].copy_(
                    self.query_start_loc_cpu[: copy_seqs + 1], non_blocking=True
                )

                sl_c = self.seq_lens_cpu[:copy_seqs].numpy()
                sl_c[:num_seqs] = seq_lens_np
                if copy_seqs > num_seqs:
                    sl_c[num_seqs:copy_seqs] = 1
                self.seq_lens_gpu[:copy_seqs].copy_(
                    self.seq_lens_cpu[:copy_seqs], non_blocking=True
                )

                active_pages = compute_qwen4_active_pages(
                    int(seq_lens_np.max()), self.page_block_tokens, self.max_pages_per_seq
                )
                bt_c = self.block_table_cpu[:copy_seqs, :active_pages].numpy()
                bt_c[:num_seqs] = pt_np[seq_slots_np, :active_pages]
                if copy_seqs > num_seqs:
                    bt_c[num_seqs:copy_seqs] = self.dummy_kv_page
                self.block_table_gpu[:copy_seqs, :active_pages].copy_(
                    self.block_table_cpu[:copy_seqs, :active_pages], non_blocking=True
                )

                rseq_c = self.row_seq_ids_cpu[:copy_rows].numpy()
                rseq_c[:total_tokens] = np.repeat(np.arange(num_seqs, dtype=np.int32), q_lens)
                if copy_rows > total_tokens:
                    rseq_c[total_tokens:copy_rows] = 0
                self.row_seq_ids_gpu[:copy_rows].copy_(
                    self.row_seq_ids_cpu[:copy_rows], non_blocking=True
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
                self.slot_mapping_gpu[:copy_rows].copy_(
                    self.slot_mapping_cpu[:copy_rows], non_blocking=True
                )

                if num_sample > 0 and not is_decode and not use_verify_graph:
                    self.sample_rows_cpu[:num_sample].numpy()[:] = sample_rows_np
                    self.sample_rows_gpu[:num_sample].copy_(
                        self.sample_rows_cpu[:num_sample], non_blocking=True
                    )

                save_slot_ids_gpu: torch.Tensor | None = None
                save_slot_ids_np_arg: np.ndarray | None = None
                save_conv_arg: torch.Tensor | None = None
                save_ssm_arg: torch.Tensor | None = None
                save_ple_conv_arg: torch.Tensor | None = None
                save_ple_hist_arg: torch.Tensor | None = None
                save_ple_hist_slot_ids_gpu: torch.Tensor | None = None
                save_chunk_aligned = False
                aux_save_slot_ids_gpu: torch.Tensor | None = None
                aux_save_conv_arg: torch.Tensor | None = None
                aux_save_ssm_arg: torch.Tensor | None = None
                aux_save_ple_conv_arg: torch.Tensor | None = None
                aux_save_chunk_aligned = False
                if (
                    has_spec_verify_seqs
                    and self._verify_save_slot_ids_cpu is not None
                    and self._verify_save_slot_ids_gpu is not None
                ):
                    save_np = self._verify_save_slot_ids_cpu[:copy_rows].numpy()
                    save_np.fill(-1)
                    if is_spec_verify and num_seqs > 0 and bool(np.all(q_lens == q_lens[0])):
                        ql0 = int(q_lens[0])
                        if ql0 > 1:
                            base_s = (
                                np.arange(num_seqs, dtype=np.int32)[:, None]
                                * self._verify_scratch_stride
                            )
                            offs_s = np.arange(ql0 - 1, dtype=np.int32)[None, :]
                            save_np[: num_seqs * ql0].reshape(num_seqs, ql0)[:, :-1] = (
                                base_s + offs_s
                            )
                    else:
                        for seq_idx in verify_seq_indices:
                            beg = int(q_start_np[seq_idx])
                            end = int(q_start_np[seq_idx + 1])
                            if end - beg > 1:
                                save_np[beg : end - 1] = seq_idx * self._verify_scratch_stride + np.arange(
                                    end - beg - 1, dtype=np.int32
                                )
                    self._verify_save_slot_ids_gpu[:copy_rows].copy_(
                        self._verify_save_slot_ids_cpu[:copy_rows], non_blocking=True
                    )
                    save_slot_ids_gpu = self._verify_save_slot_ids_gpu[:copy_rows]
                    save_conv_arg = self._verify_conv_scratch
                    save_ssm_arg = self._verify_ssm_scratch
                    save_ple_conv_arg = self._verify_ple_conv_scratch
                    if self.ple is not None and self._verify_ple_hist_snap is not None:
                        self._verify_ple_hist_snap.copy_(self.ple_tok_hist[: self.max_seqs])
                    if (
                        apc_save_ids_np is not None
                        and self._apc_save_slot_ids_cpu is not None
                        and self._apc_save_slot_ids_gpu is not None
                    ):
                        self._apc_save_slot_ids_cpu[:total_tokens].numpy()[:] = apc_save_ids_np
                        self._apc_save_slot_ids_gpu[:total_tokens].copy_(
                            self._apc_save_slot_ids_cpu[:total_tokens], non_blocking=True
                        )
                        aux_save_slot_ids_gpu = self._apc_save_slot_ids_gpu[:total_tokens]
                        aux_save_conv_arg = self._apc_conv_states
                        aux_save_ssm_arg = self._apc_ssm_states
                        aux_save_ple_conv_arg = self._apc_ple_conv_state
                        save_ple_hist_arg = self._apc_ple_tok_hist
                        save_ple_hist_slot_ids_gpu = aux_save_slot_ids_gpu
                        aux_save_chunk_aligned = are_qwen4_save_slots_chunk_aligned(
                            apc_save_ids_np, q_start_np, chunk_size=64
                        )
                elif (
                    apc_save_ids_np is not None
                    and self._apc_save_slot_ids_cpu is not None
                    and self._apc_save_slot_ids_gpu is not None
                ):
                    self._apc_save_slot_ids_cpu[:total_tokens].numpy()[:] = apc_save_ids_np
                    self._apc_save_slot_ids_gpu[:total_tokens].copy_(
                        self._apc_save_slot_ids_cpu[:total_tokens], non_blocking=True
                    )
                    save_slot_ids_gpu = self._apc_save_slot_ids_gpu[:total_tokens]
                    save_slot_ids_np_arg = apc_save_ids_np
                    save_conv_arg = self._apc_conv_states
                    save_ssm_arg = self._apc_ssm_states
                    save_ple_conv_arg = self._apc_ple_conv_state
                    save_ple_hist_arg = self._apc_ple_tok_hist
                    save_ple_hist_slot_ids_gpu = save_slot_ids_gpu
                    save_chunk_aligned = are_qwen4_save_slots_chunk_aligned(
                        apc_save_ids_np, q_start_np, chunk_size=64
                    )

                hidden = self._forward_backbone(
                    rows=total_tokens,
                    num_active_rows=total_tokens,
                    is_decode=is_decode,
                    num_seqs=num_seqs,
                    is_longctx=is_longctx,
                    max_decode_seq_len=max_decode_seq_len,
                    q_start_np=q_start_np,
                    slot_np=slot_np,
                    pos_np=pos_np,
                    tok_np=tok_np,
                    save_slot_ids_gpu=save_slot_ids_gpu,
                    save_slot_ids_np=save_slot_ids_np_arg,
                    save_conv_states=save_conv_arg,
                    save_ssm_states=save_ssm_arg,
                    save_ple_conv_state=save_ple_conv_arg,
                    save_ple_tok_hist=save_ple_hist_arg,
                    save_ple_tok_hist_slot_ids_gpu=save_ple_hist_slot_ids_gpu,
                    save_chunk_aligned=save_chunk_aligned,
                    aux_save_slot_ids_gpu=aux_save_slot_ids_gpu,
                    aux_save_conv_states=aux_save_conv_arg,
                    aux_save_ssm_states=aux_save_ssm_arg,
                    aux_save_ple_conv_state=aux_save_ple_conv_arg,
                    aux_save_chunk_aligned=aux_save_chunk_aligned,
                    save_short_only=has_spec_verify_seqs,
                    capture_multi_hidden=(self.mtp_drafter is not None),
                    is_multimodal=is_multimodal,
                )

                if num_sample > 0:
                    local_logits = self._sample_rows_into_argmax(
                        hidden,
                        None if is_decode else self.sample_rows_gpu[:num_sample],
                        num_sample,
                        all_ranks=(is_decode or is_speculative),
                        return_local_logits=need_stochastic_path,
                        skip_argmax=need_stochastic_path,
                    )
                    if need_stochastic_path and local_logits is not None:
                        sample_slots_arr = seq_slots_np if is_decode else slot_np[sample_rows_np]
                        self._apply_stochastic_sampling(
                            plan,
                            local_logits,
                            num_sample,
                            use_penalty=is_penalty,
                            use_logit_mask=is_logit_mask,
                            sample_slots_np=sample_slots_arr,
                        )

            if is_decode:
                self.slots_cpu[:num_seqs].numpy()[:] = seq_slots_np.astype(np.int64)
                self.slots_gpu[:num_seqs].copy_(self.slots_cpu[:num_seqs], non_blocking=True)
                self.slot_last_tok_gpu.index_copy_(
                    0,
                    self.slots_gpu[:num_seqs],
                    self.out_tokens_gpu[:num_seqs, 0].to(torch.int64),
                )
            elif num_sample > 0 and not has_spec_verify_seqs:
                s_slots = slot_np[sample_rows_np].astype(np.int64)
                self.slots_cpu[:num_sample].numpy()[:] = s_slots
                self.slots_gpu[:num_sample].copy_(
                    self.slots_cpu[:num_sample], non_blocking=True
                )
                self.slot_last_tok_gpu.index_copy_(
                    0,
                    self.slots_gpu[:num_sample],
                    self.out_tokens_gpu[:num_sample, 0].to(torch.int64),
                )

            if (self.is_result_rank or is_speculative) and num_sample > 0:
                self.out_tokens_cpu[parity, :num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self.out_logprobs_cpu[parity, :num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )
            sample_slots_out = (
                [int(seq_slots_np[i]) for i in range(num_seqs)]
                if is_decode
                else [int(slot_np[int(sample_rows_np[i])]) for i in range(num_sample)]
            )
            num_out = num_sample

        self.end_events[parity].record()
        mtp_pt_copy: np.ndarray | None = None
        if is_speculative:
            mtp_active_pages = compute_qwen4_active_pages(
                int(pos_np.max()),
                self.page_block_tokens,
                self.max_pages_per_seq,
                extra_tokens=self.num_spec_tokens + 1,
            )
            mtp_slots = slot_np if use_decode_graph else seq_slots_np
            mtp_pt_view = self._mtp_pt_buf[parity, :, :mtp_active_pages]
            mtp_pt_view[mtp_slots] = pt_np[mtp_slots, :mtp_active_pages]
            mtp_pt_copy = mtp_pt_view
        return _Qwen4LaunchedStep(
            parity=parity,
            num_out=num_out,
            sample_slots_out=sample_slots_out,
            is_speculative=is_speculative,
            sample_rows_np=sample_rows_np.copy() if is_speculative else None,
            slot_np=slot_np.copy() if is_speculative else None,
            tok_np=tok_np.copy() if is_speculative else None,
            pos_np=pos_np.copy() if is_speculative else None,
            q_start_np=q_start_np.copy() if is_speculative else None,
            pt_np=mtp_pt_copy,
            restored_seq_indices=restored_seq_indices,
        )

    def _rollback_recurrent_states(
        self, verified: list[VerifiedSequence], step: _Qwen4LaunchedStep
    ) -> None:
        if (
            self._verify_conv_scratch is None
            or self._verify_ssm_scratch is None
            or self._rb_dst_slots_cpu is None
            or self._rb_dst_slots_gpu is None
            or self._rb_src_slots_cpu is None
            or self._rb_src_slots_gpu is None
        ):
            return
        assert step.tok_np is not None and step.pos_np is not None
        eos_id = self.cfg.eos_token_id
        rb_np = self._rb_slab.np if self._rb_slab is not None else None
        dst_np = rb_np["dst_slots"] if rb_np is not None else self._rb_dst_slots_cpu.numpy()
        src_np = rb_np["src_slots"] if rb_np is not None else self._rb_src_slots_cpu.numpy()
        has_ple_hist = (
            self.ple is not None
            and self._verify_ple_conv_scratch is not None
            and self._verify_ple_hist_snap is not None
            and self._rb_hist_t0_cpu is not None
            and self._rb_hist_t0_gpu is not None
            and self._rb_hist_t1_cpu is not None
            and self._rb_hist_t1_gpu is not None
            and self._rb_hist_snap_flag_cpu is not None
            and self._rb_hist_snap_flag_gpu is not None
        )
        t0_np = (
            rb_np["hist_t0"]
            if (has_ple_hist and rb_np is not None)
            else (
                self._rb_hist_t0_cpu.numpy()
                if has_ple_hist and self._rb_hist_t0_cpu is not None
                else None
            )
        )
        t1_np = (
            rb_np["hist_t1"]
            if (has_ple_hist and rb_np is not None)
            else (
                self._rb_hist_t1_cpu.numpy()
                if has_ple_hist and self._rb_hist_t1_cpu is not None
                else None
            )
        )
        sf_np = (
            rb_np["hist_snap_flag"]
            if (has_ple_hist and rb_np is not None)
            else (
                self._rb_hist_snap_flag_cpu.numpy()
                if has_ple_hist and self._rb_hist_snap_flag_cpu is not None
                else None
            )
        )
        num_rb = 0
        for sequence in verified:
            num_drafts = len(sequence.rows) - 1
            num_accepted = len(sequence.accepted_tokens)
            if num_drafts <= 0 or num_accepted > num_drafts:
                continue
            dst_np[num_rb] = sequence.req_slot
            src_np[num_rb] = sequence.batch_index * self._verify_scratch_stride + num_accepted - 1
            if t0_np is not None and t1_np is not None and sf_np is not None:
                r0 = sequence.rows[0]
                if num_accepted >= 2:
                    sf_np[num_rb] = 0
                    t0_np[num_rb] = int(step.tok_np[r0 + num_accepted - 2])
                    t1_np[num_rb] = int(step.tok_np[r0 + num_accepted - 1])
                elif int(step.pos_np[r0]) == 0:
                    sf_np[num_rb] = 0
                    t0_np[num_rb] = eos_id
                    t1_np[num_rb] = int(step.tok_np[r0])
                else:
                    sf_np[num_rb] = 1
                    t0_np[num_rb] = 0
                    t1_np[num_rb] = int(step.tok_np[r0])
            num_rb += 1

        if num_rb == 0:
            return

        if self._rb_slab is not None:
            self._rb_slab.copy_to_device()
        else:
            self._rb_dst_slots_gpu[:num_rb].copy_(
                self._rb_dst_slots_cpu[:num_rb], non_blocking=True
            )
            self._rb_src_slots_gpu[:num_rb].copy_(
                self._rb_src_slots_cpu[:num_rb], non_blocking=True
            )
            if has_ple_hist:
                assert (
                    self._rb_hist_t0_gpu is not None
                    and self._rb_hist_t0_cpu is not None
                    and self._rb_hist_t1_gpu is not None
                    and self._rb_hist_t1_cpu is not None
                    and self._rb_hist_snap_flag_gpu is not None
                    and self._rb_hist_snap_flag_cpu is not None
                )
                self._rb_hist_t0_gpu[:num_rb].copy_(
                    self._rb_hist_t0_cpu[:num_rb], non_blocking=True
                )
                self._rb_hist_t1_gpu[:num_rb].copy_(
                    self._rb_hist_t1_cpu[:num_rb], non_blocking=True
                )
                self._rb_hist_snap_flag_gpu[:num_rb].copy_(
                    self._rb_hist_snap_flag_cpu[:num_rb], non_blocking=True
                )

        qwen4_batch_rollback_states(
            conv_states=self.conv_states,
            conv_scratch=self._verify_conv_scratch,
            ssm_states=self.ssm_states,
            ssm_scratch=self._verify_ssm_scratch,
            dst_slots=self._rb_dst_slots_gpu,
            src_slots=self._rb_src_slots_gpu,
            num_rb=num_rb,
            ple_conv_state=self.ple_conv_state if self.ple is not None else None,
            ple_conv_scratch=self._verify_ple_conv_scratch if self.ple is not None else None,
            ple_tok_hist=self.ple_tok_hist if has_ple_hist else None,
            ple_hist_snap=self._verify_ple_hist_snap if has_ple_hist else None,
            hist_t0=self._rb_hist_t0_gpu if has_ple_hist else None,
            hist_t1=self._rb_hist_t1_gpu if has_ple_hist else None,
            hist_snap_flag=self._rb_hist_snap_flag_gpu if has_ple_hist else None,
        )

    @torch.inference_mode()
    def finish(
        self, step: _Qwen4LaunchedStep | None
    ) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        if step.is_speculative:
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
            self._rollback_recurrent_states(verified, step)
            drafts: dict[int, list[int]] = {}
            if self.mtp_drafter is not None and self.target_multi_hidden_buf is not None:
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
            self.end_events[p].record()
            self.end_events[p].synchronize()
            outputs = seq_results(verified, drafts) if self.is_result_rank else []
            gpu_exec_us = max(
                1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0)
            )
            if self.is_result_rank and verified:
                verify_seqs = [s for s in verified if len(s.rows) > 1]
                if verify_seqs:
                    self._mtp_verify_steps += 1
                    self._mtp_verify_seq_steps += len(verify_seqs)
                    self._mtp_accepted_tokens += sum(len(s.accepted_tokens) for s in verify_seqs)
                    self._mtp_total_us += gpu_exec_us
            return outputs, gpu_exec_us
        outputs = []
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
        gpu_exec_us = max(
            1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0)
        )
        return outputs, gpu_exec_us

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def signal_abort(self) -> None:
        if self.icn_comm is not None:
            self.icn_comm.signal_abort()

    def recapture_graphs(self) -> list[str]:
        """Drop and recapture SAIL CUDA Graphs in place without reloading weights."""
        import gc

        torch.cuda.synchronize(self.device)
        if dist.is_initialized():
            dist.barrier()
        self.decode_graphs.clear()
        self.longctx_decode_graphs.clear()
        self.verify_graphs.clear()
        self.longctx_verify_graphs.clear()
        if self.mtp_drafter is not None:
            for attr in ("mtp_graphs", "longctx_mtp_graphs"):
                gdict = getattr(self.mtp_drafter, attr, None)
                if isinstance(gdict, dict):
                    gdict.clear()
        gc.collect()
        torch.cuda.empty_cache()
        self._capture_decode_graphs()
        self._capture_verify_and_mtp_graphs()
        if dist.is_initialized():
            dist.barrier()
        stages: list[str] = []
        if self.decode_graphs:
            stages.append("decode")
        if self.longctx_decode_graphs:
            stages.append("longctx_decode")
        if self.verify_graphs:
            stages.append("verify")
        return stages

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if abort:
            self.signal_abort()
        else:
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
        if self.icn_comm is not None:
            self.icn_comm.close()
        if dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
