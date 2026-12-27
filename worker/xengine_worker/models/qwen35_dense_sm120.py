# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=1/2/4 BF16 SM120 runner for dense Qwen3.5 (`qwen3_5`, e.g. MiMo-V2.6-Distill-Qwen-9B).

Architecture (`Qwen3_5ForConditionalGeneration`):
- Hybrid layers: GatedDeltaNet (`linear_attention`, `output_gate_type="swish"`, `head_dim=128`,
  `conv_k=4`) interleaved with Full Attention (`full_attention`, GQA with `attn_output_gate=True`,
  QK zero-centered RMSNorm, partial RoPE `0.25`, `head_dim=256`).
- Dense SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`) sharded across TP ranks.
- Zero-centered RMSNorm (`1.0 + weight`) for `input_layernorm`, `post_attention_layernorm`,
  `q_norm`, `k_norm`, and final `norm`.
- Vision tower + 3D mRoPE (`Qwen4VisionTower`, 27-layer ViT) for multimodal image/video inputs.
- Automatic Prefix Caching (APC) for both paged KV cache and GDN recurrent checkpoints.
- CUDA Graphs across decode buckets (`DECODE_GRAPH_BUCKETS`), zero vLLM runtime dependency.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.graph_lifecycle import PrivateCudaCaptureStream
from evokernels.sm120.qwen35_bf16_exact12 import (
    Exact12Weight,
    compress_bf16_exact12,
    decompress_bf16_exact12,
    get_exact12_cuda_mod,
    qwen35_bf16_exact12_gate_up_swiglu_decode,
    qwen35_bf16_exact12_linear_decode,
    qwen35_bf16_exact12_lm_head_f32,
    qwen35_bf16_exact12_lm_head_top2,
)
from evokernels.sm120.qwen35_dense_ops import (
    add_zero_centered_rmsnorm,
    fused_swiglu_bf16,
    group_zero_centered_rmsnorm,
    quantize_weight_2g128_int4_asym_mse,
    quantize_weight_per_channel_fp8_chunked,
    quantize_weight_per_channel_int6,
    quantize_weight_per_channel_int6_chunked,
    quantize_weight_per_tensor_fp8,
    qwen35_attn_prologue_multi_kv,
    qwen35_batch_rollback_states,
    qwen35_bf16_gate_up_swiglu_decode,
    qwen35_bf16_linear_bi,
    qwen35_bf16_lm_head_top2,
    qwen35_fp8_gate_up_swiglu_decode,
    qwen35_fp8_linear,
    qwen35_fp8_lm_head,
    qwen35_gdn_decode,
    qwen35_gdn_prefill_varlen,
    qwen35_int4_2g128_linear,
    qwen35_int6_gate_up_swiglu_decode,
    qwen35_int6_linear,
    qwen35_int6_lm_head,
    qwen35_int6_lm_head_top2,
    qwen35_paged_gqa_decode_multi_kv_gated,
    qwen35_paged_gqa_prefill_multi_kv_gated,
    qwen35_paged_gqa_verify_multi_kv_gated,
    qwen35_zero_ssm_slots,
)
from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce
from xengine_worker.models._deepseek_v41_common import stage_and_sample_stochastic_logits
from xengine_worker.models.qwen35_moe import _Tp8ArgmaxShmChannel
from xengine_worker.multimodal import (
    Qwen4VisionConfig,
    Qwen4VisionTower,
    SlotMultimodalState,
    load_staged_manifest,
    merge_qwen4_multimodal_prefill,
)
from xengine_worker.p2p_probe import configure_adaptive_p2p_env
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch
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


@dataclass(frozen=True)
class Qwen35DenseSm120TextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    rms_norm_eps: float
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
    output_gate_type: str
    eos_token_id: int
    max_position_embeddings: int
    tie_word_embeddings: bool

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen35DenseSm120TextConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc: dict[str, Any] = raw.get("text_config", raw)
        rope = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        eos_raw = tc.get("eos_token_id", raw.get("eos_token_id", 248044))
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        num_layers = int(tc["num_hidden_layers"])
        raw_types = tc.get("layer_types")
        if isinstance(raw_types, list) and len(raw_types) == num_layers:
            layer_types = tuple(str(x) for x in raw_types)
        else:
            interval = int(tc.get("full_attention_interval", 4))
            layer_types = tuple(
                "full_attention" if ((i + 1) % interval == 0) else "linear_attention"
                for i in range(num_layers)
            )
        cfg = cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            intermediate_size=int(tc["intermediate_size"]),
            num_hidden_layers=num_layers,
            layer_types=layer_types,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc.get("head_dim", 256)),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(tc.get("output_gate_type", "swish")).strip().lower(),
            eos_token_id=eos_id,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
            tie_word_embeddings=bool(
                tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
            ),
        )
        if (
            cfg.head_dim != 256
            or cfg.linear_key_head_dim != 128
            or cfg.linear_value_head_dim != 128
            or cfg.linear_conv_kernel_dim != 4
            or abs(cfg.partial_rotary_factor - 0.25) > 1e-6
        ):
            raise ValueError(f"Unsupported Qwen3.5 Dense SM120 shape profile: {cfg}")
        return cfg


@dataclass
class _LinearWeight:
    w_bf16: torch.Tensor | None = None
    w_exact12: Exact12Weight | None = None
    w_fp8: torch.Tensor | None = None
    w_scale_1d: torch.Tensor | None = None
    w_scale_1n: torch.Tensor | None = None
    w_int6_lo: torch.Tensor | None = None
    w_int6_hi: torch.Tensor | None = None
    w_int6_scale: torch.Tensor | None = None
    w_int4_q: torch.Tensor | None = None
    w_int4_sc: torch.Tensor | None = None
    w_int4_off: torch.Tensor | None = None


@dataclass
class _DenseMlpWeights:
    w_gate_up: _LinearWeight  # [2 * inter_local, hidden]
    w_down: _LinearWeight  # [hidden, inter_local]


@dataclass
class _LinearLayerWeights:
    layer_idx: int
    state_idx: int
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkvzba: _LinearWeight
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    gated_norm_w: torch.Tensor
    w_out_proj: _LinearWeight
    mlp: _DenseMlpWeights


@dataclass
class _FullLayerWeights:
    layer_idx: int
    kv_idx: int
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkv: _LinearWeight  # [n_kv_local * (n_q_per_kv * 512 + 512), hidden]
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    w_o_proj: _LinearWeight  # [hidden, n_q_local * 256]
    mlp: _DenseMlpWeights


@dataclass
class _LaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_speculative: bool = False
    token_ids_np: np.ndarray | None = None
    sample_rows_np: np.ndarray | None = None
    query_start_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None


def _build_rope_cos_sin(
    rotary_dim: int, max_pos: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    pos = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().contiguous(), emb.sin().contiguous()


def _are_save_slots_chunk_aligned(
    q_start_np: np.ndarray, save_ids_np: np.ndarray, *, chunk_size: int = 64
) -> bool:
    num_seqs = len(q_start_np) - 1
    for s_i in range(num_seqs):
        beg = int(q_start_np[s_i])
        end = int(q_start_np[s_i + 1])
        local = save_ids_np[beg:end]
        hits = np.flatnonzero(local >= 0)
        if len(hits) > 0 and bool(np.any(((hits + 1) % chunk_size) != 0)):
            return False
    return True


class Qwen35DenseSm120StepRunner:
    """Explicit TP=1/2/4 BF16 SM120 runner for dense Qwen3.5 (`qwen3_5`) + Vision."""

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
        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.geometry = bridge.superblock.geometry
        self.world_size = int(self.geometry.world_size)
        self.runtime_config = (
            runtime_config if runtime_config is not None else WorkerRuntimeConfig.from_env()
        )
        self.is_result_rank = self.rank == 0
        self._closed = False

        if self.world_size not in (1, 2, 4):
            raise ValueError(
                f"Qwen35DenseSm120StepRunner supports world_size in (1, 2, 4), got {self.world_size}"
            )
        if self.geometry.page_block_tokens != 16:
            raise ValueError(
                f"Qwen35DenseSm120StepRunner requires page_block_tokens=16, got {self.geometry.page_block_tokens}"
            )

        self.cfg = Qwen35DenseSm120TextConfig.from_model_dir(self.model_dir)
        if (
            self.cfg.num_attention_heads % self.world_size != 0
            or self.cfg.num_key_value_heads % self.world_size != 0
            or self.cfg.linear_num_key_heads % self.world_size != 0
            or self.cfg.linear_num_value_heads % self.world_size != 0
            or self.cfg.intermediate_size % self.world_size != 0
            or self.cfg.vocab_size % self.world_size != 0
        ):
            raise ValueError(
                f"Model dims not divisible by world_size={self.world_size}: {self.cfg}"
            )

        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)

        self.gdn_gate_silu: bool = self.cfg.output_gate_type in ("swish", "silu")
        self.use_fp8: bool = bool(self.runtime_config.qwen35_dense_fp8)
        self.use_bf16_exact12: bool = (not self.use_fp8) and (get_exact12_cuda_mod() is not None)
        self.spec_method: str = str(self.runtime_config.spec_method)
        self.num_spec_tokens: int = int(self.runtime_config.num_spec_tokens)
        if self.spec_method not in {"none", "ngram"}:
            raise ValueError(
                f"Qwen35DenseSm120StepRunner does not support speculative method {self.spec_method!r}"
            )
        self.spec_scratch_per_seq: int = max(1, self.num_spec_tokens) if self.spec_method != "none" else 0
        max_spec_b = int(getattr(self.runtime_config, "max_spec_batch_size", 0))
        self.spec_scratch_seqs: int = (
            min(int(self.geometry.max_seqs), max_spec_b)
            if max_spec_b > 0
            else int(self.geometry.max_seqs)
        )

        # Sharded dimensions
        self.n_q_heads_local = self.cfg.num_attention_heads // self.world_size
        self.n_kv_heads_local = self.cfg.num_key_value_heads // self.world_size
        self.n_q_per_kv = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        self.qkv_group_dim = self.n_q_per_kv * 512 + 512
        self.q_out_local_dim = self.n_q_heads_local * self.cfg.head_dim
        self.n_k_heads_local = self.cfg.linear_num_key_heads // self.world_size
        self.n_v_heads_local = self.cfg.linear_num_value_heads // self.world_size
        self.gdn_q_dim_global = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        self.gdn_q_dim_local = self.n_k_heads_local * self.cfg.linear_key_head_dim
        self.gdn_v_dim_local = self.n_v_heads_local * self.cfg.linear_value_head_dim
        self.gdn_conv_dim_local = self.gdn_q_dim_local * 2 + self.gdn_v_dim_local
        self.inter_local = self.cfg.intermediate_size // self.world_size
        self.vocab_per_rank = self.cfg.vocab_size // self.world_size
        self.vocab_start = self.rank * self.vocab_per_rank
        self.rotary_dim = int(round(self.cfg.head_dim * self.cfg.partial_rotary_factor))

        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        self.max_pages_per_seq = int(self.geometry.max_pages_per_seq)
        self.page_block_tokens = int(self.geometry.page_block_tokens)
        self.num_kv_pages = int(num_kv_pages)
        # VRAM-aware BF16 prefill cache tiering for BF16-Exact12 (100% strictly lossless):
        # - <= 8192 pages (<= 128K KV): cache all 5 non-down matrix types
        # - 8193..16384 pages (128K..256K KV): drop MLP gate_up (-6.44 GiB, async overlapped)
        # - 16385..20480 pages (256K..320K KV): also drop GDN out / GQA qkv / GQA o_proj (-7.92 GiB)
        # - > 20480 pages (320K..450K+ KV): drop all duplicate BF16 prefill caches (-10.35 GiB)
        kv_pages_scaled = self.num_kv_pages // self.world_size
        # On TP>=4, embed/lm_head/Exact12 weights shrink enough that 2M KV (kv_pages_scaled=32768)
        # still leaves ~7.3 GiB/GPU free, easily fitting all 5 BF16 prefill caches (~3.2 GiB/GPU).
        tp4_bonus = 32768 if self.world_size >= 4 else 20480
        self._keep_mlp_gu_bf16_cache: bool = kv_pages_scaled <= (8192 if self.world_size == 1 else tp4_bonus)
        self._keep_qkvzba_bf16_cache: bool = kv_pages_scaled <= tp4_bonus
        self._keep_extra_bf16_prefill_cache: bool = (
            kv_pages_scaled <= (32768 if self.world_size >= 4 else 16384)
            and (
                self.spec_method == "none"
                or (self.spec_scratch_seqs * self.spec_scratch_per_seq <= 10)
            )
        )
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            self.cfg.max_position_embeddings,
            self.max_pages_per_seq * self.page_block_tokens,
        )
        self.max_sample_rows = max(
            self.max_seqs,
            min(
                self.max_step_tokens,
                self.max_seqs * (self.num_spec_tokens + 1 if self.spec_method != "none" else 2),
            ),
        )

        # SM120 collectives for TP > 1
        self.exchange_group: dist.ProcessGroup | None = None
        self.nccl_group: dist.ProcessGroup | None = None
        self.communicator: HostMappedShmAllReduce | None = None
        self.argmax_channel: _Tp8ArgmaxShmChannel | None = None
        self.shm_max_ar_numel: int = 0
        if self.world_size > 1:
            p2p_report = configure_adaptive_p2p_env(
                rank=self.rank,
                world_size=self.world_size,
                device_index=self.rank,
                dist_init_file=dist_init_file,
            )
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="gloo",
                    init_method=f"file://{dist_init_file}",
                    rank=self.rank,
                    world_size=self.world_size,
                    timeout=timedelta(seconds=300),
                )
            self.exchange_group = dist.group.WORLD
            self.nccl_group = (
                dist.new_group(backend="nccl") if dist.is_nccl_available() else None
            )
            self.communicator = HostMappedShmAllReduce(
                name=allreduce_name,
                rank=self.rank,
                world_size=self.world_size,
                capacity_elements=self.max_step_tokens * self.cfg.hidden_size,
                blocks=allreduce_blocks,
                threads=allreduce_threads,
                exchange_group=self.exchange_group,
                enable_pxb_p2p=p2p_report.pxb_shm_enabled,
                enable_pxb_bfp=self.runtime_config.shm_pxb_bfp_mode,
            )
            default_ar_rows = (
                4096
                if (self.communicator.dual_socket_hier or self.world_size >= 4)
                else (2048 if self.communicator.pxb_enabled else 384)
            )
            self.shm_max_ar_numel = self.runtime_config.effective_shm_max_ar_numel(
                default_ar_rows * self.cfg.hidden_size
            )
            self.argmax_channel = _Tp8ArgmaxShmChannel(
                name=f"{allreduce_name}_argmax",
                rank=self.rank,
                world_size=self.world_size,
                device=self.device,
                exchange_group=self.exchange_group,
                max_rows_per_step=max(512, self.max_step_tokens, self.max_seqs),
            )

        # RoPE cos/sin table
        self.cos_gpu, self.sin_gpu = _build_rope_cos_sin(
            self.rotary_dim, self.max_model_len + 64, self.cfg.rope_theta, self.device
        )

        # GDN recurrent state & KV cache precision (BF16 SSM cuts state bandwidth 2x; BF16 KV in pure BF16 mode)
        self.ssm_state_dtype = torch.bfloat16
        self.use_fp8_kv: bool = self.use_fp8 and (self.n_q_per_kv == 4) and (self.page_block_tokens == 16)
        self.num_recurrent_checkpoints = int(self.runtime_config.num_recurrent_checkpoints)
        self.num_cached_recurrent_slots = self.num_recurrent_checkpoints + (
            self.spec_scratch_seqs * self.spec_scratch_per_seq if self.spec_method != "none" else 0
        )
        self._apc_conv_states: torch.Tensor | None = None
        self._apc_ssm_states: torch.Tensor | None = None
        self._apc_save_slot_ids_cpu: torch.Tensor | None = None
        self._apc_save_slot_ids_gpu: torch.Tensor | None = None
        self._apc_restore_src_cpu: torch.Tensor | None = None
        self._apc_restore_src_gpu: torch.Tensor | None = None
        self._apc_restore_dst_cpu: torch.Tensor | None = None
        self._apc_restore_dst_gpu: torch.Tensor | None = None

        # Load text weights & multimodal vision tower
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
        torch.cuda.empty_cache()
        self._allocate_caches_and_workspaces()

        # Events & penalties
        self.start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self._mm_start_event = torch.cuda.Event(enable_timing=True)
        self._mm_end_event = torch.cuda.Event(enable_timing=True)
        self.penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)

        # Warmup prefill kernels (rank 0 populates Triton cache first)
        if self.rank == 0:
            self._warmup_prefill_kernels()
        if self.exchange_group is not None:
            dist.barrier(group=self.exchange_group)
        if self.rank != 0:
            self._warmup_prefill_kernels()

        # Capture decode & speculative verify CUDA Graphs
        self._capture_stream = PrivateCudaCaptureStream()
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_buckets: list[int] = []
        self.verify_qsl_gpu: torch.Tensor | None = None
        self.decode_graph_enabled = True
        if self.decode_graph_enabled:
            self._capture_decode_graphs()

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
        )

    def _to_gpu(self, tensor_cpu: torch.Tensor) -> torch.Tensor:
        return tensor_cpu.contiguous().to(self.device, non_blocking=False)

    def _pack_linear(
        self,
        tensor_cpu: torch.Tensor,
        *,
        keep_bf16: bool = False,
        decode_mode: str = "int6",
        keep_bf16_prefill_cache: bool = False,
    ) -> _LinearWeight:
        w_gpu = self._to_gpu(tensor_cpu.to(torch.bfloat16))
        if (
            self.use_fp8
            and not keep_bf16
            and w_gpu.shape[0] % 16 == 0
            and w_gpu.shape[1] % 128 == 0
        ):
            w_fp8, ws_scalar = quantize_weight_per_tensor_fp8(w_gpu)
            w_i6_lo: torch.Tensor | None = None
            w_i6_hi: torch.Tensor | None = None
            w_i6_sc: torch.Tensor | None = None
            w_i4_q: torch.Tensor | None = None
            w_i4_sc: torch.Tensor | None = None
            w_i4_off: torch.Tensor | None = None
            if w_gpu.shape[1] % 256 == 0:
                if decode_mode == "int4":
                    w_i4_q, w_i4_sc, w_i4_off = quantize_weight_2g128_int4_asym_mse(w_gpu)
                else:
                    w_i6_lo, w_i6_hi, w_i6_sc = quantize_weight_per_channel_int6(w_gpu, sub_k=64)
            return _LinearWeight(
                w_fp8=w_fp8,
                w_scale_1d=ws_scalar,
                w_scale_1n=ws_scalar,
                w_int6_lo=w_i6_lo,
                w_int6_hi=w_i6_hi,
                w_int6_scale=w_i6_sc,
                w_int4_q=w_i4_q,
                w_int4_sc=w_i4_sc,
                w_int4_off=w_i4_off,
            )
        if self.use_bf16_exact12 and (w_gpu.shape[1] % 128 == 0):
            w_exact12 = compress_bf16_exact12(w_gpu)
            return _LinearWeight(
                w_bf16=(w_gpu if keep_bf16_prefill_cache else None),
                w_exact12=w_exact12,
            )
        return _LinearWeight(w_bf16=w_gpu)

    def _linear(
        self,
        x: torch.Tensor,
        lw: _LinearWeight,
        *,
        out: torch.Tensor,
        precomputed_amax: bool = False,
        is_decode: bool = False,
        is_verify: bool = False,
    ) -> torch.Tensor:
        if (
            (is_decode or is_verify)
            and x.shape[0] <= 16
            and lw.w_int4_q is not None
            and lw.w_int4_sc is not None
            and lw.w_int4_off is not None
        ):
            return qwen35_int4_2g128_linear(
                x,
                lw.w_int4_q,
                lw.w_int4_sc,
                lw.w_int4_off,
                out=out,
                splitk_buf=self.w8a16_splitk_buf,
            )
        if (
            (is_decode or is_verify)
            and x.shape[0] <= 16
            and lw.w_int6_lo is not None
            and lw.w_int6_hi is not None
            and lw.w_int6_scale is not None
        ):
            return qwen35_int6_linear(
                x,
                lw.w_int6_lo,
                lw.w_int6_hi,
                lw.w_int6_scale,
                out=out,
                splitk_buf=self.w8a16_splitk_buf,
                sub_k=64,
            )
        if lw.w_fp8 is not None:
            assert lw.w_scale_1d is not None and lw.w_scale_1n is not None
            return qwen35_fp8_linear(
                x,
                lw.w_fp8,
                lw.w_scale_1d,
                lw.w_scale_1n,
                out=out,
                x_fp8_buf=self.x_fp8_buf,
                x_scale_buf=self.x_scale_buf,
                x_amax_buf=self.x_amax_buf,
                precomputed_amax=precomputed_amax,
                w8a16_splitk_buf=self.w8a16_splitk_buf,
            )
        if (is_decode or is_verify) and x.shape[0] <= 16 and lw.w_exact12 is not None:
            if (
                x.shape[0] >= 12
                and lw.w_bf16 is not None
                and lw.w_exact12.n_dim <= 4096
                and lw.w_exact12.k_dim <= 3072
            ):
                return qwen35_bf16_linear_bi(
                    x, lw.w_bf16, out=out, is_decode=False, splitk_buf=self.w8a16_splitk_buf
                )
            return qwen35_bf16_exact12_linear_decode(
                x, lw.w_exact12, out=out, splitk_buf=self.w8a16_splitk_buf
            )
        if lw.w_bf16 is None and lw.w_exact12 is not None:
            assert self._exact12_prefill_w_buf is not None
            ew = lw.w_exact12
            w_tmp = self._exact12_prefill_w_buf[: ew.n_dim * ew.k_dim].view(ew.n_dim, ew.k_dim)
            decompress_bf16_exact12(ew, w_tmp)
            return qwen35_bf16_linear_bi(
                x,
                w_tmp,
                out=out,
                is_decode=is_decode,
                splitk_buf=self.w8a16_splitk_buf,
            )
        assert lw.w_bf16 is not None
        return qwen35_bf16_linear_bi(
            x,
            lw.w_bf16,
            out=out,
            is_decode=is_decode,
            splitk_buf=self.w8a16_splitk_buf,
        )

    def _all_reduce(
        self,
        tensor: torch.Tensor,
        *,
        is_decode: bool,
        skip_collectives: bool = False,
    ) -> torch.Tensor:
        if self.world_size == 1 or self.communicator is None or skip_collectives:
            return tensor
        out = self.ar_out_buf[: tensor.shape[0]]
        if (
            not is_decode
            and self.nccl_group is not None
            and not torch.cuda.is_current_stream_capturing()
            and tensor.numel() > self.shm_max_ar_numel
        ):
            out.copy_(tensor)
            dist.all_reduce(out, group=self.nccl_group)
            return out
        self.communicator.all_reduce(tensor, output=out)
        return out

    def _all_reduce_into(
        self,
        tensor: torch.Tensor,
        out: torch.Tensor,
        *,
        is_decode: bool,
        skip_collectives: bool = False,
    ) -> torch.Tensor:
        if self.world_size == 1 or self.communicator is None or skip_collectives:
            return tensor
        if (
            not is_decode
            and self.nccl_group is not None
            and not torch.cuda.is_current_stream_capturing()
            and tensor.numel() > self.shm_max_ar_numel
        ):
            out.copy_(tensor)
            dist.all_reduce(out, group=self.nccl_group)
            return out
        self.communicator.all_reduce(tensor, output=out)
        return out

    def _resolve_prefill_w(self, lw: _LinearWeight, scratch: torch.Tensor | None) -> torch.Tensor:
        if lw.w_bf16 is not None:
            return lw.w_bf16
        assert lw.w_exact12 is not None and scratch is not None
        ew = lw.w_exact12
        w_tmp = scratch[: ew.n_dim * ew.k_dim].view(ew.n_dim, ew.k_dim)
        decompress_bf16_exact12(ew, w_tmp)
        return w_tmp

    def _all_reduce_add_rmsnorm(
        self,
        tensor: torch.Tensor,
        hidden: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        normed_out: torch.Tensor,
        amax_out: torch.Tensor | None,
        is_decode: bool,
        skip_collectives: bool = False,
    ) -> None:
        if (
            self.world_size > 1
            and self.communicator is not None
            and not skip_collectives
            and amax_out is None
        ):
            use_nccl = (
                not is_decode
                and self.nccl_group is not None
                and not torch.cuda.is_current_stream_capturing()
                and tensor.numel() > self.shm_max_ar_numel
            )
            if (
                not use_nccl
                and (is_decode or tensor.shape[0] <= 64)
                and self.communicator.can_fuse_add_rmsnorm(tensor)
            ):
                self.communicator.all_reduce_add_rmsnorm(
                    tensor,
                    hidden,
                    norm_w,
                    normed_out=normed_out,
                    eps=self.cfg.rms_norm_eps,
                    zero_centered=True,
                    scratch_out=self.ar_out_buf[: tensor.shape[0]],
                )
                return
        reduced = self._all_reduce(tensor, is_decode=is_decode, skip_collectives=skip_collectives)
        add_zero_centered_rmsnorm(
            hidden,
            reduced,
            norm_w,
            eps=self.cfg.rms_norm_eps,
            out=normed_out,
            amax_out=amax_out,
        )

    def _load_all_weights(self) -> None:
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            files: dict[str, Any] = {}
            for fname in sorted(set(wmap.values())):
                files[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")

            def get_slice(name: str):
                if name in wmap:
                    return files[wmap[name]].get_slice(name)
                alt = name.replace("model.language_model.", "model.", 1)
                if alt in wmap:
                    return files[wmap[alt]].get_slice(alt)
                raise KeyError(f"Weight {name!r} not found in checkpoint")

            def has_key(name: str) -> bool:
                alt = name.replace("model.language_model.", "model.", 1)
                return name in wmap or alt in wmap

        else:
            single = safe_open(str(self.model_dir / "model.safetensors"), framework="pt", device="cpu")
            avail = set(single.keys())

            def get_slice(name: str):
                if name in avail:
                    return single.get_slice(name)
                alt = name.replace("model.language_model.", "model.", 1)
                if alt in avail:
                    return single.get_slice(alt)
                raise KeyError(f"Weight {name!r} not found in checkpoint")

            def has_key(name: str) -> bool:
                alt = name.replace("model.language_model.", "model.", 1)
                return name in avail or alt in avail

        def load_full(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return self._to_gpu(get_slice(name)[:].to(dtype))

        r = self.rank
        self.embed_w = load_full("model.language_model.embed_tokens.weight")
        self.final_norm_w = load_full("model.language_model.norm.weight")

        if has_key("lm_head.weight"):
            lm_slice = get_slice("lm_head.weight")
        else:
            lm_slice = get_slice("model.language_model.embed_tokens.weight")
        lm_cpu = lm_slice[self.vocab_start : self.vocab_start + self.vocab_per_rank]
        self.lm_head_w_fp8: torch.Tensor | None = None
        self.lm_head_w_scale_1d: torch.Tensor | None = None
        self.lm_head_w_int6_lo: torch.Tensor | None = None
        self.lm_head_w_int6_hi: torch.Tensor | None = None
        self.lm_head_w_int6_scale: torch.Tensor | None = None
        self.lm_head_w_exact12: Exact12Weight | None = None
        if self.use_fp8 and self.world_size == 1 and (lm_cpu.shape[1] % 512 == 0):
            (
                self.lm_head_w_int6_lo,
                self.lm_head_w_int6_hi,
                self.lm_head_w_int6_scale,
            ) = quantize_weight_per_channel_int6_chunked(lm_cpu, self.device, sub_k=128)
            self.lm_head_w = torch.empty((0, 0), dtype=torch.bfloat16, device=self.device)
        elif self.use_fp8 and self.world_size == 1 and (lm_cpu.shape[1] % 256 == 0):
            self.lm_head_w_fp8, self.lm_head_w_scale_1d = quantize_weight_per_channel_fp8_chunked(
                lm_cpu, self.device
            )
            self.lm_head_w = torch.empty((0, 0), dtype=torch.bfloat16, device=self.device)
        elif self.use_bf16_exact12 and (lm_cpu.shape[1] % 128 == 0):
            lm_gpu = self._to_gpu(lm_cpu.to(torch.bfloat16))
            self.lm_head_w_exact12 = compress_bf16_exact12(lm_gpu)
            if self.world_size >= 4 and (self.num_kv_pages // self.world_size) <= 49152:
                # TP>=4 fits 485 MiB BF16 lm_head copy even at 3.15M KV for M>8 cuBLAS GEMM
                self.lm_head_w = lm_gpu
            else:
                del lm_gpu
                self.lm_head_w = torch.empty((0, 0), dtype=torch.bfloat16, device=self.device)
        else:
            self.lm_head_w = self._to_gpu(lm_cpu.to(torch.bfloat16))

        self.layers: list[_LinearLayerWeights | _FullLayerWeights] = []
        lin_idx = 0
        kv_idx = 0
        inter_l = self.inter_local
        for lidx in range(self.cfg.num_hidden_layers):
            lpfx = f"model.language_model.layers.{lidx}"
            keep_bf16 = False
            in_norm = load_full(f"{lpfx}.input_layernorm.weight")
            post_norm = load_full(f"{lpfx}.post_attention_layernorm.weight")

            w_gate = get_slice(f"{lpfx}.mlp.gate_proj.weight")[r * inter_l : (r + 1) * inter_l]
            w_up = get_slice(f"{lpfx}.mlp.up_proj.weight")[r * inter_l : (r + 1) * inter_l]
            w_down = get_slice(f"{lpfx}.mlp.down_proj.weight")[:, r * inter_l : (r + 1) * inter_l]
            dn_decode_mode = "int6"
            mlp = _DenseMlpWeights(
                w_gate_up=self._pack_linear(
                    torch.cat([w_gate, w_up], dim=0),
                    keep_bf16=keep_bf16,
                    decode_mode="int4",
                    keep_bf16_prefill_cache=self._keep_mlp_gu_bf16_cache,
                ),
                w_down=self._pack_linear(
                    w_down, keep_bf16=keep_bf16, decode_mode=dn_decode_mode
                ),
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
                w_qkvzba = self._pack_linear(
                    torch.cat([wq, wk, wv, wz, wb, wa], dim=0),
                    keep_bf16=keep_bf16,
                    decode_mode="int6",
                    keep_bf16_prefill_cache=self._keep_qkvzba_bf16_cache,
                )
                cw_s = get_slice(f"{apfx}.conv1d.weight")
                cw_q = cw_s[r * qd_l : (r + 1) * qd_l]
                cw_k = cw_s[qd_g + r * qd_l : qd_g + (r + 1) * qd_l]
                cw_v = cw_s[2 * qd_g + r * vd_l : 2 * qd_g + (r + 1) * vd_l]
                conv_w = self._to_gpu(
                    torch.cat([cw_q, cw_k, cw_v], dim=0).squeeze(1).to(torch.bfloat16)
                )
                self.layers.append(
                    _LinearLayerWeights(
                        layer_idx=lidx,
                        state_idx=lin_idx,
                        input_norm_w=in_norm,
                        post_attn_norm_w=post_norm,
                        w_qkvzba=w_qkvzba,
                        conv_w=conv_w,
                        a_log=self._to_gpu(
                            get_slice(f"{apfx}.A_log")[r * vh_l : (r + 1) * vh_l].to(torch.float32)
                        ),
                        dt_bias=self._to_gpu(
                            get_slice(f"{apfx}.dt_bias")[r * vh_l : (r + 1) * vh_l].to(
                                torch.float32
                            )
                        ),
                        gated_norm_w=load_full(f"{apfx}.norm.weight"),
                        w_out_proj=self._pack_linear(
                            get_slice(f"{apfx}.out_proj.weight")[:, r * vd_l : (r + 1) * vd_l],
                            keep_bf16=keep_bf16,
                            keep_bf16_prefill_cache=self._keep_extra_bf16_prefill_cache,
                        ),
                        mlp=mlp,
                    )
                )
                lin_idx += 1
            else:
                apfx = f"{lpfx}.self_attn"
                q_s = get_slice(f"{apfx}.q_proj.weight")
                k_s = get_slice(f"{apfx}.k_proj.weight")
                v_s = get_slice(f"{apfx}.v_proj.weight")
                hd = self.cfg.head_dim
                q_group_rows = self.n_q_per_kv * hd * 2
                kv_start = r * self.n_kv_heads_local
                groups: list[torch.Tensor] = []
                for kh in range(self.n_kv_heads_local):
                    g_kv = kv_start + kh
                    wq_g = q_s[g_kv * q_group_rows : (g_kv + 1) * q_group_rows]
                    wk_g = k_s[g_kv * hd : (g_kv + 1) * hd]
                    wv_g = v_s[g_kv * hd : (g_kv + 1) * hd]
                    groups.extend([wq_g, wk_g, wv_g])
                w_qkv = self._pack_linear(
                    torch.cat(groups, dim=0),
                    keep_bf16=keep_bf16,
                    keep_bf16_prefill_cache=self._keep_extra_bf16_prefill_cache,
                )
                qo_l = self.q_out_local_dim
                w_o_proj = self._pack_linear(
                    get_slice(f"{apfx}.o_proj.weight")[:, r * qo_l : (r + 1) * qo_l],
                    keep_bf16=keep_bf16,
                    keep_bf16_prefill_cache=self._keep_extra_bf16_prefill_cache,
                )
                self.layers.append(
                    _FullLayerWeights(
                        layer_idx=lidx,
                        kv_idx=kv_idx,
                        input_norm_w=in_norm,
                        post_attn_norm_w=post_norm,
                        w_qkv=w_qkv,
                        q_norm_w=load_full(f"{apfx}.q_norm.weight"),
                        k_norm_w=load_full(f"{apfx}.k_norm.weight"),
                        w_o_proj=w_o_proj,
                        mlp=mlp,
                    )
                )
                kv_idx += 1

        self.num_linear_layers = lin_idx
        self.num_full_layers = kv_idx

    def _allocate_caches_and_workspaces(self) -> None:
        dev = self.device
        max_t = self.max_step_tokens
        max_s = self.max_seqs
        h = self.cfg.hidden_size
        self.dummy_slot = max_s
        self.dummy_page = self.num_kv_pages
        num_slots = max_s + 1
        num_pages_alloc = self.num_kv_pages + 1

        # Paged KV cache: [num_full_layers, n_kv_heads_local, num_pages, page_size, 256]
        kv_dtype = torch.float8_e4m3fn if self.use_fp8_kv else torch.bfloat16
        self.k_cache = torch.zeros(
            (self.num_full_layers, self.n_kv_heads_local, num_pages_alloc, self.page_block_tokens, 256),
            dtype=kv_dtype,
            device=dev,
        )
        self.v_cache = torch.zeros(
            (self.num_full_layers, self.n_kv_heads_local, num_pages_alloc, self.page_block_tokens, 256),
            dtype=kv_dtype,
            device=dev,
        )
        self.k_scale_cache: torch.Tensor | None = (
            torch.ones(
                (self.num_full_layers, self.n_kv_heads_local, num_pages_alloc, self.page_block_tokens),
                dtype=torch.float32,
                device=dev,
            )
            if self.use_fp8_kv
            else None
        )
        self.v_scale_cache: torch.Tensor | None = (
            torch.ones(
                (self.num_full_layers, self.n_kv_heads_local, num_pages_alloc, self.page_block_tokens),
                dtype=torch.float32,
                device=dev,
            )
            if self.use_fp8_kv
            else None
        )
        # GDN recurrent states
        self.conv_states = torch.zeros(
            (self.num_linear_layers, num_slots, self.gdn_conv_dim_local, self.cfg.linear_conv_kernel_dim - 1),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.ssm_states = torch.zeros(
            (self.num_linear_layers, num_slots, self.n_v_heads_local, 128, 128),
            dtype=self.ssm_state_dtype,
            device=dev,
        )

        # Optional APC recurrent checkpoint + speculative rollback pool
        if self.num_cached_recurrent_slots > 0:
            n_ckpt = self.num_cached_recurrent_slots
            self._apc_conv_states = torch.zeros(
                (self.num_linear_layers, n_ckpt, self.gdn_conv_dim_local, self.cfg.linear_conv_kernel_dim - 1),
                dtype=torch.bfloat16,
                device=dev,
            )
            self._apc_ssm_states = torch.zeros(
                (self.num_linear_layers, n_ckpt, self.n_v_heads_local, 128, 128),
                dtype=self.ssm_state_dtype,
                device=dev,
            )
            self._apc_save_slot_ids_cpu = torch.full((max_t,), -1, dtype=torch.int32, pin_memory=True)
            self._apc_save_slot_ids_gpu = torch.full((max_t,), -1, dtype=torch.int32, device=dev)
            self._apc_restore_src_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
            self._apc_restore_src_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
            self._apc_restore_dst_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
            self._apc_restore_dst_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)

        # Preallocated workspaces (zero-alloc CUDA Graphs & GEMMs)
        self.hidden_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.normed_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.ar_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.sub_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.mlp_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        qkvzba_dim = self.gdn_conv_dim_local + self.gdn_v_dim_local + 2 * self.n_v_heads_local
        self.qkvzba_buf = torch.empty((max_t, qkvzba_dim), dtype=torch.bfloat16, device=dev)
        self.qkv_all_buf = torch.empty(
            (max_t, self.n_kv_heads_local * self.qkv_group_dim), dtype=torch.bfloat16, device=dev
        )
        self.mlp_gate_up_buf = torch.empty(
            (max_t, 2 * self.inter_local), dtype=torch.bfloat16, device=dev
        )
        self.qkv_conv_buf = torch.empty((max_t, self.gdn_conv_dim_local), dtype=torch.bfloat16, device=dev)
        self.lin_raw_buf = torch.empty((max_t, self.gdn_v_dim_local), dtype=torch.bfloat16, device=dev)
        self.lin_normed_buf = torch.empty((max_t, self.gdn_v_dim_local), dtype=torch.bfloat16, device=dev)
        self.q_buf = torch.empty((max_t, self.n_q_heads_local, 256), dtype=torch.bfloat16, device=dev)
        self.gate_buf = torch.empty((max_t, self.n_q_heads_local, 256), dtype=torch.bfloat16, device=dev)
        self.attn_out_buf = torch.empty((max_t, self.q_out_local_dim), dtype=torch.bfloat16, device=dev)
        # On TP>=2, n_kv_heads_local=1, so 256 splits saturates all 170 SM120 SMs on 32K-250K GQA decode!
        self.gqa_decode_max_splits = 256 if self.world_size >= 2 else 32
        self.gqa_partial_out = torch.empty(
            (max_s, self.n_q_heads_local, self.gqa_decode_max_splits, 256),
            dtype=torch.float32,
            device=dev,
        )
        self.gqa_partial_lse = torch.empty(
            (max_s, self.n_q_heads_local, self.gqa_decode_max_splits),
            dtype=torch.float32,
            device=dev,
        )
        self.mlp_act_buf = torch.empty((max_t, self.inter_local), dtype=torch.bfloat16, device=dev)
        max_k_fp8 = max(h, self.inter_local, self.gdn_v_dim_local, self.q_out_local_dim)
        self.x_fp8_buf = (
            torch.empty((max_t, max_k_fp8), dtype=torch.float8_e4m3fn, device=dev)
            if self.use_fp8
            else torch.empty((1, 1), dtype=torch.float8_e4m3fn, device=dev)
        )
        self.x_scale_buf = torch.empty((max_t, 1), dtype=torch.float32, device=dev)
        self.x_amax_buf = torch.zeros((1,), dtype=torch.float32, device=dev)
        self.w8a16_splitk_buf = torch.empty((8, 16, 16384), dtype=torch.float32, device=dev)
        self._exact12_prefill_w_buf: torch.Tensor | None = None
        self._exact12_buf_attn: torch.Tensor | None = None
        self._exact12_decomp_stream: torch.cuda.Stream | None = None
        self._exact12_ev_ready_attn: torch.cuda.Event | None = None
        self._exact12_ev_done_attn: torch.cuda.Event | None = None
        self._exact12_ev_ready_down: torch.cuda.Event | None = None
        self._exact12_ev_done_down: torch.cuda.Event | None = None
        if self.use_bf16_exact12:
            # buf_A (_exact12_prefill_w_buf): holds qkvzba / gqa_qkv / mlp_gate_up (up to 2*inter*h)
            # buf_B (_exact12_buf_attn): holds gdn_out / gqa_o_proj / mlp_down (up to inter*h)
            max_nc_elems = max(
                (2 * self.inter_local if not self._keep_mlp_gu_bf16_cache else self.inter_local) * h,
                self.n_kv_heads_local * self.qkv_group_dim * h,
                (self.gdn_conv_dim_local + self.gdn_v_dim_local + 2 * self.n_v_heads_local) * h,
                12288 * h,
            )
            self._exact12_prefill_w_buf = torch.empty(
                (max_nc_elems,), dtype=torch.bfloat16, device=dev
            )
            max_attn_o_elems = max(
                h * self.inter_local,
                h * self.gdn_v_dim_local,
                h * self.q_out_local_dim,
            )
            self._exact12_buf_attn = torch.empty(
                (max_attn_o_elems,), dtype=torch.bfloat16, device=dev
            )
            self._exact12_decomp_stream = torch.cuda.Stream(device=dev)
            self._exact12_ev_ready_attn = torch.cuda.Event()
            self._exact12_ev_done_attn = torch.cuda.Event()
            self._exact12_ev_ready_down = torch.cuda.Event()
            self._exact12_ev_done_down = torch.cuda.Event()
        self._prefill_comm_stream: torch.cuda.Stream | None = None
        self._ovl_ev_c: list[torch.cuda.Event] = []
        self._ovl_ev_ar: list[torch.cuda.Event] = []
        if self.world_size > 1:
            self._prefill_comm_stream = torch.cuda.Stream(device=dev)
            self._ovl_ev_c = [torch.cuda.Event() for _ in range(8)]
            self._ovl_ev_ar = [torch.cuda.Event() for _ in range(8)]
        self.lm_logits_f32_buf = (
            torch.empty((self.max_sample_rows, self.vocab_per_rank), dtype=torch.float32, device=dev)
            if (self.lm_head_w_fp8 is not None or self.lm_head_w_int6_lo is not None)
            else None
        )
        lm_top2_nb = (self.vocab_per_rank + 63) // 64
        self._lm_top2_b_max1 = torch.empty((self.max_sample_rows, lm_top2_nb), dtype=torch.float32, device=dev)
        self._lm_top2_b_id1 = torch.empty((self.max_sample_rows, lm_top2_nb), dtype=torch.int32, device=dev)
        self._lm_top2_b_max2 = torch.empty((self.max_sample_rows, lm_top2_nb), dtype=torch.float32, device=dev)
        self._lm_top2_b_id2 = torch.empty((self.max_sample_rows, lm_top2_nb), dtype=torch.int32, device=dev)
        self._lm_top2_b_lse = torch.empty((self.max_sample_rows, lm_top2_nb), dtype=torch.float32, device=dev)
        self.gdn_fi_ws: dict[str, torch.Tensor] = {
            "q": torch.empty((max_t, self.n_k_heads_local, 128), dtype=torch.bfloat16, device=dev),
            "k": torch.empty((max_t, self.n_k_heads_local, 128), dtype=torch.bfloat16, device=dev),
            "v": torch.empty((max_t, self.n_v_heads_local, 128), dtype=torch.bfloat16, device=dev),
            "out": torch.empty((max_t, self.n_v_heads_local, 128), dtype=torch.bfloat16, device=dev),
            "g": torch.empty((max_t, self.n_v_heads_local), dtype=torch.float32, device=dev),
            "beta": torch.empty((max_t, self.n_v_heads_local), dtype=torch.float32, device=dev),
            "init_s": torch.empty((max_s, self.n_v_heads_local, 128, 128), dtype=self.ssm_state_dtype, device=dev),
            "final_s": torch.empty((max_s, self.n_v_heads_local, 128, 128), dtype=self.ssm_state_dtype, device=dev),
            "ckpts": torch.empty((max(1, max_t // 64), self.n_v_heads_local, 128, 128), dtype=self.ssm_state_dtype, device=dev),
        }
        # Preallocated hybrid GDN prefill plan buffers (misaligned prefixes + FlashInfer bulk)
        self._gdn_pre_starts_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self._gdn_pre_starts_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self._gdn_pre_ends_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self._gdn_pre_ends_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self._gdn_fi_cu_cpu = torch.zeros(max_s + 1, dtype=torch.int64, pin_memory=True)
        self._gdn_fi_cu_gpu = torch.zeros(max_s + 1, dtype=torch.int64, device=dev)
        self._gdn_fi_orig_starts_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self._gdn_fi_orig_starts_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self._gdn_fi_row_map_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self._gdn_fi_row_map_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self._gdn_fi_state_idx_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self._gdn_fi_state_idx_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self._gdn_fi_zero_slots_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self._gdn_fi_zero_slots_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self._gdn_fi_ckpt_cu_cpu = torch.zeros(max_s + 1, dtype=torch.int32, pin_memory=True)
        self._gdn_fi_ckpt_cu_gpu = torch.zeros(max_s + 1, dtype=torch.int32, device=dev)

        # Step metadata CPU pinned + GPU buffers
        self.token_ids_cpu = torch.zeros(max_t, dtype=torch.int64, pin_memory=True)
        self.token_ids_gpu = torch.zeros(max_t, dtype=torch.int64, device=dev)
        self.positions_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.positions_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.rope_positions_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.rope_positions_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.req_slots_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.req_slots_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.slot_mapping_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.slot_mapping_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.query_start_loc_cpu = torch.zeros(max_s + 1, dtype=torch.int32, pin_memory=True)
        self.query_start_loc_gpu = torch.zeros(max_s + 1, dtype=torch.int32, device=dev)
        self.seq_lens_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self.seq_lens_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self.block_table_cpu = torch.zeros((max_s, self.max_pages_per_seq), dtype=torch.int32, pin_memory=True)
        self.block_table_gpu = torch.zeros((max_s, self.max_pages_per_seq), dtype=torch.int32, device=dev)
        self.sample_rows_cpu = torch.zeros(self.max_sample_rows, dtype=torch.int64, pin_memory=True)
        self.sample_rows_gpu = torch.zeros(self.max_sample_rows, dtype=torch.int64, device=dev)
        self.slots_cpu = torch.zeros(max_s, dtype=torch.int64, pin_memory=True)
        self.slots_gpu = torch.zeros(max_s, dtype=torch.int64, device=dev)
        self.slot_last_tok_gpu = torch.zeros(num_slots, dtype=torch.int64, device=dev)
        self._row_idx_i32_gpu = torch.arange(max_t, dtype=torch.int32, device=dev)

        # Logits & double-buffered output staging
        self.local_logits_buf = (
            torch.empty(
                (self.max_sample_rows, self.vocab_per_rank), dtype=torch.bfloat16, device=dev
            )
            if self.world_size > 1
            else torch.empty((1, 1), dtype=torch.bfloat16, device=dev)
        )
        self.local_top2_vals_buf = torch.empty((self.max_sample_rows, 2), dtype=torch.float32, device=dev)
        self.local_top2_ids_buf = torch.empty((self.max_sample_rows, 2), dtype=torch.int32, device=dev)
        self.out_tokens_gpu = torch.zeros((self.max_sample_rows, 2), dtype=torch.int32, device=dev)
        self.out_logprobs_gpu = torch.zeros((self.max_sample_rows, 2), dtype=torch.int32, device=dev)
        self._out_tokens_cpu = [
            torch.zeros((self.max_sample_rows, 2), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._out_logprobs_cpu = [
            torch.zeros((self.max_sample_rows, 2), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._out_tokens_np = [t.numpy() for t in self._out_tokens_cpu]
        self._out_logprobs_np = [t.numpy() for t in self._out_logprobs_cpu]

        # Sampling / penalty staging buffers
        sr_cap = self.max_sample_rows
        self.samp_temps_cpu = torch.zeros(sr_cap, dtype=torch.float32, pin_memory=True)
        self.samp_top_p_cpu = torch.ones(sr_cap, dtype=torch.float32, pin_memory=True)
        self.samp_top_k_cpu = torch.zeros(sr_cap, dtype=torch.int32, pin_memory=True)
        self.samp_seeds_cpu = torch.zeros(sr_cap, dtype=torch.int64, pin_memory=True)
        self.samp_temps_gpu = torch.zeros(sr_cap, dtype=torch.float32, device=dev)
        self.samp_top_p_gpu = torch.ones(sr_cap, dtype=torch.float32, device=dev)
        self.samp_top_k_gpu = torch.zeros(sr_cap, dtype=torch.int32, device=dev)
        self.samp_seeds_gpu = torch.zeros(sr_cap, dtype=torch.int64, device=dev)
        self.samp_slots_cpu = torch.zeros(sr_cap, dtype=torch.int32, pin_memory=True)
        self.samp_pres_cpu = torch.zeros(sr_cap, dtype=torch.float32, pin_memory=True)
        self.samp_freq_cpu = torch.zeros(sr_cap, dtype=torch.float32, pin_memory=True)
        self.samp_reset_cpu = torch.zeros(sr_cap, dtype=torch.int32, pin_memory=True)
        self.samp_slots_gpu = torch.zeros(sr_cap, dtype=torch.int32, device=dev)
        self.samp_pres_gpu = torch.zeros(sr_cap, dtype=torch.float32, device=dev)
        self.samp_freq_gpu = torch.zeros(sr_cap, dtype=torch.float32, device=dev)
        self.samp_reset_gpu = torch.zeros(sr_cap, dtype=torch.int32, device=dev)

    def _build_gdn_hybrid_plan(
        self,
        q_start_np: np.ndarray,
        pos_np: np.ndarray,
        slot_np: np.ndarray,
        apc_save_ids_np: np.ndarray | None,
        total_tokens: int,
    ) -> dict[str, Any] | None:
        """Split misaligned/mixed prefill sequences into tiny <=63-token prefixes + 64-aligned FlashInfer bulk."""
        num_seqs = len(q_start_np) - 1
        pre_starts: list[int] = []
        pre_ends: list[int] = []
        fi_starts: list[int] = []
        fi_ends: list[int] = []
        fi_has_save = False

        for s_i in range(num_seqs):
            beg = int(q_start_np[s_i])
            end = int(q_start_np[s_i + 1])
            seq_len = end - beg
            if seq_len <= 0:
                continue
            if seq_len < 64:
                pre_starts.append(beg)
                pre_ends.append(end)
                continue

            if apc_save_ids_np is not None:
                seq_saves = apc_save_ids_np[beg:end]
                has_seq_save = bool(np.any(seq_saves >= 0))
            else:
                has_seq_save = False

            if not has_seq_save:
                fi_starts.append(beg)
                fi_ends.append(end)
                continue

            start_pos = int(pos_np[beg])
            prefix_len = (64 - (start_pos % 64)) % 64
            rem_len = seq_len - prefix_len
            if rem_len >= 64:
                assert apc_save_ids_np is not None
                local_rem = apc_save_ids_np[beg + prefix_len : end]
                hits = np.flatnonzero(local_rem >= 0)
                if len(hits) == 0 or not bool(np.any(((hits + 1) % 64) != 0)):
                    if prefix_len > 0:
                        pre_starts.append(beg)
                        pre_ends.append(beg + prefix_len)
                    fi_starts.append(beg + prefix_len)
                    fi_ends.append(end)
                    if len(hits) > 0:
                        fi_has_save = True
                    continue

            pre_starts.append(beg)
            pre_ends.append(end)

        fi_num = len(fi_starts)
        if fi_num == 0:
            return None

        pre_num = len(pre_starts)
        if pre_num > 0:
            self._gdn_pre_starts_cpu[:pre_num].numpy()[:] = np.asarray(pre_starts, dtype=np.int32)
            self._gdn_pre_ends_cpu[:pre_num].numpy()[:] = np.asarray(pre_ends, dtype=np.int32)
            self._gdn_pre_starts_gpu[:pre_num].copy_(
                self._gdn_pre_starts_cpu[:pre_num], non_blocking=True
            )
            self._gdn_pre_ends_gpu[:pre_num].copy_(
                self._gdn_pre_ends_cpu[:pre_num], non_blocking=True
            )

        fi_lens = [e - b for b, e in zip(fi_starts, fi_ends, strict=True)]
        fi_total = sum(fi_lens)
        fi_max_len = max(fi_lens)
        fi_cu_np = np.empty(fi_num + 1, dtype=np.int64)
        fi_cu_np[0] = 0
        np.cumsum(np.asarray(fi_lens, dtype=np.int64), out=fi_cu_np[1:])
        self._gdn_fi_cu_cpu[: fi_num + 1].numpy()[:] = fi_cu_np
        self._gdn_fi_cu_gpu[: fi_num + 1].copy_(
            self._gdn_fi_cu_cpu[: fi_num + 1], non_blocking=True
        )
        self._gdn_fi_orig_starts_cpu[:fi_num].numpy()[:] = np.asarray(fi_starts, dtype=np.int32)
        self._gdn_fi_orig_starts_gpu[:fi_num].copy_(
            self._gdn_fi_orig_starts_cpu[:fi_num], non_blocking=True
        )

        use_row_map = (fi_total != total_tokens) or (pre_num > 0)
        if use_row_map:
            row_map_np = self._gdn_fi_row_map_cpu[:fi_total].numpy()
            dst = 0
            for b, e in zip(fi_starts, fi_ends, strict=True):
                ln = e - b
                row_map_np[dst : dst + ln] = np.arange(b, e, dtype=np.int32)
                dst += ln
            self._gdn_fi_row_map_gpu[:fi_total].copy_(
                self._gdn_fi_row_map_cpu[:fi_total], non_blocking=True
            )

        # In-place state pool indices (eliminates 48 gather/scatter launches/chunk)
        fi_slots_np = np.asarray([int(slot_np[b]) for b in fi_starts], dtype=np.int32)
        self._gdn_fi_state_idx_cpu[:fi_num].numpy()[:] = fi_slots_np
        self._gdn_fi_state_idx_gpu[:fi_num].copy_(
            self._gdn_fi_state_idx_cpu[:fi_num], non_blocking=True
        )
        zero_slots = [int(slot_np[b]) for b in fi_starts if int(pos_np[b]) == 0]
        if zero_slots:
            n_zero = len(zero_slots)
            self._gdn_fi_zero_slots_cpu[:n_zero].numpy()[:] = np.asarray(zero_slots, dtype=np.int32)
            self._gdn_fi_zero_slots_gpu[:n_zero].copy_(
                self._gdn_fi_zero_slots_cpu[:n_zero], non_blocking=True
            )
            qwen35_zero_ssm_slots(self.ssm_states, self._gdn_fi_zero_slots_gpu, n_zero)

        # Adaptive APC checkpoint stride (256 when all save hits align to 256 -> 4x less HBM)
        fi_ckpt_every = 64
        fi_ckpt_cu_gpu: torch.Tensor | None = None
        if fi_has_save and apc_save_ids_np is not None:
            can_256 = fi_max_len >= 256
            if can_256:
                for b, e in zip(fi_starts, fi_ends, strict=True):
                    local_sv = apc_save_ids_np[b:e]
                    hits = np.flatnonzero(local_sv >= 0)
                    if len(hits) > 0 and bool(np.any(((hits + 1) % 256) != 0)):
                        can_256 = False
                        break
            fi_ckpt_every = 256 if can_256 else 64
            ck_counts = np.asarray([ln // fi_ckpt_every for ln in fi_lens], dtype=np.int32)
            ck_cu = self._gdn_fi_ckpt_cu_cpu[: fi_num + 1].numpy()
            ck_cu[0] = 0
            np.cumsum(ck_counts, out=ck_cu[1:])
            self._gdn_fi_ckpt_cu_gpu[: fi_num + 1].copy_(
                self._gdn_fi_ckpt_cu_cpu[: fi_num + 1], non_blocking=True
            )
            fi_ckpt_cu_gpu = self._gdn_fi_ckpt_cu_gpu[: fi_num + 1]

        return {
            "pre_num_seqs": pre_num,
            "pre_starts": self._gdn_pre_starts_gpu[:pre_num],
            "pre_ends": self._gdn_pre_ends_gpu[:pre_num],
            "fi_num_seqs": fi_num,
            "fi_total_rows": fi_total,
            "fi_max_len": fi_max_len,
            "fi_cu_i64": self._gdn_fi_cu_gpu[: fi_num + 1],
            "fi_cu_cpu": self._gdn_fi_cu_cpu[: fi_num + 1],
            "fi_orig_starts": self._gdn_fi_orig_starts_gpu[:fi_num],
            "fi_row_map": self._gdn_fi_row_map_gpu[:fi_total],
            "use_row_map": use_row_map,
            "fi_has_save": fi_has_save,
            "fi_state_indices": self._gdn_fi_state_idx_gpu[:fi_num],
            "fi_ckpt_every": fi_ckpt_every,
            "fi_ckpt_cu": fi_ckpt_cu_gpu,
        }

    def _forward_backbone(
        self,
        *,
        rows: int,
        num_seqs: int,
        num_active_rows: int,
        is_decode: bool,
        is_verify: bool = False,
        max_seq_len: int = 0,
        qsl_override: torch.Tensor | None = None,
        mm_embeds_override: torch.Tensor | None = None,
        mm_cos_row: torch.Tensor | None = None,
        mm_sin_row: torch.Tensor | None = None,
        save_slot_ids_gpu: torch.Tensor | None = None,
        save_chunk_aligned: bool = False,
        gdn_hybrid_plan: dict[str, Any] | None = None,
        skip_collectives: bool = False,
    ) -> torch.Tensor:
        tok_ids = self.token_ids_gpu[:rows]
        positions = self.positions_gpu[:rows]
        rope_positions = self.rope_positions_gpu[:rows]
        req_slots = self.req_slots_gpu[:rows]
        slot_mapping = self.slot_mapping_gpu[:rows]
        eff_qsl = qsl_override if qsl_override is not None else self.query_start_loc_gpu

        hidden = self.hidden_buf[:rows]
        if mm_embeds_override is not None:
            hidden.copy_(mm_embeds_override)
        else:
            torch.index_select(self.embed_w, 0, tok_ids, out=hidden)

        track_fp8_amax = (not is_decode) and self.use_fp8 and (rows > 128)
        amax_buf = self.x_amax_buf if track_fp8_amax else None
        normed = self.normed_buf[:rows]
        group_zero_centered_rmsnorm(
            hidden,
            self.layers[0].input_norm_w,
            group_size=self.cfg.hidden_size,
            eps=self.cfg.rms_norm_eps,
            out=normed,
            amax_out=amax_buf,
        )

        if rows <= 2:
            decode_splits = self.gqa_decode_max_splits
        elif rows <= 4:
            decode_splits = min(self.gqa_decode_max_splits, 32 * self.world_size)
        elif rows <= 8:
            decode_splits = min(self.gqa_decode_max_splits, 16 * self.world_size)
        else:
            decode_splits = min(self.gqa_decode_max_splits, 8 * self.world_size)
        use_async_exact12 = (
            (not is_decode)
            and rows >= 512
            and self.use_bf16_exact12
            and self._exact12_decomp_stream is not None
            and self._exact12_buf_attn is not None
            and self._exact12_prefill_w_buf is not None
        )
        use_prefill_ar_overlap = (
            self.world_size > 1
            and self.communicator is not None
            and not is_decode
            and not is_verify
            and not skip_collectives
            and rows >= 512
            and amax_buf is None
            and (not self.use_fp8)
            and self._prefill_comm_stream is not None
        )
        ovl_n_splits = 4 if rows >= 2048 else 2
        ovl_n_splits = max(2, min(8, ovl_n_splits))
        ovl_slices: list[slice] = []
        if use_prefill_ar_overlap:
            step = (rows // ovl_n_splits) & ~15
            if step < 256:
                ovl_n_splits = 2
                step = (rows // 2) & ~15
            if step < 256 or (rows - step * (ovl_n_splits - 1)) < 256:
                use_prefill_ar_overlap = False
            else:
                for j in range(ovl_n_splits):
                    st = j * step
                    ed = rows if j == ovl_n_splits - 1 else (j + 1) * step
                    ovl_slices.append(slice(st, ed))
        if use_prefill_ar_overlap:
            use_async_exact12 = False
        main_stream = (
            torch.cuda.current_stream(self.device)
            if (use_async_exact12 or use_prefill_ar_overlap)
            else None
        )
        has_attn_done_ev = False
        has_down_done_ev = False
        ovl_qkv_s0_ready = False
        ovl_w_next_qkv: torch.Tensor | None = None

        for idx, layer in enumerate(self.layers):
            if isinstance(layer, _LinearLayerWeights):
                if use_prefill_ar_overlap and ovl_qkv_s0_ready:
                    assert main_stream is not None and ovl_w_next_qkv is not None
                    last_j = ovl_n_splits - 1
                    last_s = ovl_slices[last_j]
                    main_stream.wait_event(self._ovl_ev_ar[last_j])
                    add_zero_centered_rmsnorm(
                        hidden[last_s],
                        self.ar_out_buf[last_s],
                        layer.input_norm_w,
                        eps=self.cfg.rms_norm_eps,
                        out=normed[last_s],
                        amax_out=None,
                    )
                    qwen35_bf16_linear_bi(
                        normed[last_s],
                        ovl_w_next_qkv,
                        out=self.qkvzba_buf[last_s],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    qkvzba = self.qkvzba_buf[:rows]
                    ovl_qkv_s0_ready = False
                    ovl_w_next_qkv = None
                else:
                    qkvzba = self._linear(
                        normed,
                        layer.w_qkvzba,
                        out=self.qkvzba_buf[:rows],
                        precomputed_amax=track_fp8_amax,
                        is_decode=is_decode,
                        is_verify=is_verify,
                    )
                if (
                    use_async_exact12
                    and layer.w_qkvzba.w_bf16 is None
                    and main_stream is not None
                    and self._exact12_ev_done_down is not None
                ):
                    self._exact12_ev_done_down.record(main_stream)
                    has_down_done_ev = True
                async_gdn_o = (
                    use_async_exact12
                    and layer.w_out_proj.w_bf16 is None
                    and layer.w_out_proj.w_exact12 is not None
                )
                if async_gdn_o:
                    assert (
                        self._exact12_decomp_stream is not None
                        and self._exact12_buf_attn is not None
                        and self._exact12_ev_ready_attn is not None
                        and self._exact12_ev_done_attn is not None
                        and layer.w_out_proj.w_exact12 is not None
                    )
                    if has_attn_done_ev:
                        self._exact12_decomp_stream.wait_event(self._exact12_ev_done_attn)
                    ew_o = layer.w_out_proj.w_exact12
                    w_o_tmp = self._exact12_buf_attn[: ew_o.n_dim * ew_o.k_dim].view(
                        ew_o.n_dim, ew_o.k_dim
                    )
                    with torch.cuda.stream(self._exact12_decomp_stream):
                        decompress_bf16_exact12(ew_o, w_o_tmp)
                        self._exact12_ev_ready_attn.record(self._exact12_decomp_stream)
                if is_decode:
                    attn_normed = qwen35_gdn_decode(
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
                        gate_silu=self.gdn_gate_silu,
                    )
                else:
                    attn_normed = qwen35_gdn_prefill_varlen(
                        qkvzba,
                        self.conv_states[layer.state_idx],
                        layer.conv_w,
                        layer.a_log,
                        layer.dt_bias,
                        self.ssm_states[layer.state_idx],
                        layer.gated_norm_w,
                        eff_qsl,
                        positions,
                        req_slots,
                        num_seqs=num_seqs,
                        qkv_conv_buf=self.qkv_conv_buf,
                        attn_raw_buf=self.lin_raw_buf,
                        attn_normed_buf=self.lin_normed_buf,
                        eps=self.cfg.rms_norm_eps,
                        max_seq_len=max_seq_len,
                        n_k_heads=self.n_k_heads_local,
                        n_v_heads=self.n_v_heads_local,
                        save_conv_state=(
                            self._apc_conv_states[layer.state_idx]
                            if (save_slot_ids_gpu is not None and self._apc_conv_states is not None)
                            else None
                        ),
                        save_ssm_state=(
                            self._apc_ssm_states[layer.state_idx]
                            if (save_slot_ids_gpu is not None and self._apc_ssm_states is not None)
                            else None
                        ),
                        save_slot_ids=save_slot_ids_gpu,
                        save_chunk_aligned=save_chunk_aligned,
                        gdn_fi_ws=self.gdn_fi_ws,
                        gdn_hybrid_plan=gdn_hybrid_plan,
                        amax_out=amax_buf,
                        gate_silu=self.gdn_gate_silu,
                    )
                if async_gdn_o:
                    assert (
                        main_stream is not None
                        and self._exact12_ev_ready_attn is not None
                        and self._exact12_ev_done_attn is not None
                    )
                    main_stream.wait_event(self._exact12_ev_ready_attn)
                    sub_out = qwen35_bf16_linear_bi(
                        attn_normed,
                        w_o_tmp,
                        out=self.sub_out_buf[:rows],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    self._exact12_ev_done_attn.record(main_stream)
                    has_attn_done_ev = True
                elif use_prefill_ar_overlap:
                    ovl_attn_in = attn_normed
                    ovl_o_proj_w = layer.w_out_proj
                else:
                    sub_out = self._linear(
                        attn_normed,
                        layer.w_out_proj,
                        out=self.sub_out_buf[:rows],
                        precomputed_amax=track_fp8_amax,
                        is_decode=is_decode,
                        is_verify=is_verify,
                    )
            else:
                if use_prefill_ar_overlap and ovl_qkv_s0_ready:
                    assert main_stream is not None and ovl_w_next_qkv is not None
                    last_j = ovl_n_splits - 1
                    last_s = ovl_slices[last_j]
                    main_stream.wait_event(self._ovl_ev_ar[last_j])
                    add_zero_centered_rmsnorm(
                        hidden[last_s],
                        self.ar_out_buf[last_s],
                        layer.input_norm_w,
                        eps=self.cfg.rms_norm_eps,
                        out=normed[last_s],
                        amax_out=None,
                    )
                    qwen35_bf16_linear_bi(
                        normed[last_s],
                        ovl_w_next_qkv,
                        out=self.qkv_all_buf[last_s],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    qkv_all = self.qkv_all_buf[:rows].view(
                        rows, self.n_kv_heads_local, self.qkv_group_dim
                    )
                    ovl_qkv_s0_ready = False
                    ovl_w_next_qkv = None
                else:
                    qkv_all = self._linear(
                        normed,
                        layer.w_qkv,
                        out=self.qkv_all_buf[:rows],
                        precomputed_amax=track_fp8_amax,
                        is_decode=is_decode,
                        is_verify=is_verify,
                    ).view(rows, self.n_kv_heads_local, self.qkv_group_dim)
                if (
                    use_async_exact12
                    and layer.w_qkv.w_bf16 is None
                    and main_stream is not None
                    and self._exact12_ev_done_down is not None
                ):
                    self._exact12_ev_done_down.record(main_stream)
                    has_down_done_ev = True
                async_gqa_o = (
                    use_async_exact12
                    and layer.w_o_proj.w_bf16 is None
                    and layer.w_o_proj.w_exact12 is not None
                )
                if async_gqa_o:
                    assert (
                        self._exact12_decomp_stream is not None
                        and self._exact12_buf_attn is not None
                        and self._exact12_ev_ready_attn is not None
                        and self._exact12_ev_done_attn is not None
                        and layer.w_o_proj.w_exact12 is not None
                    )
                    if has_attn_done_ev:
                        self._exact12_decomp_stream.wait_event(self._exact12_ev_done_attn)
                    ew_o = layer.w_o_proj.w_exact12
                    w_o_tmp = self._exact12_buf_attn[: ew_o.n_dim * ew_o.k_dim].view(
                        ew_o.n_dim, ew_o.k_dim
                    )
                    with torch.cuda.stream(self._exact12_decomp_stream):
                        decompress_bf16_exact12(ew_o, w_o_tmp)
                        self._exact12_ev_ready_attn.record(self._exact12_decomp_stream)
                use_row_cs = (not is_decode) and (mm_cos_row is not None and mm_sin_row is not None)
                eff_cos = mm_cos_row if use_row_cs else self.cos_gpu
                eff_sin = mm_sin_row if use_row_cs else self.sin_gpu
                assert eff_cos is not None and eff_sin is not None
                prologue_pos = self._row_idx_i32_gpu[:rows] if use_row_cs else rope_positions

                ks_layer = self.k_scale_cache[layer.kv_idx] if self.k_scale_cache is not None else None
                vs_layer = self.v_scale_cache[layer.kv_idx] if self.v_scale_cache is not None else None
                q_all, gate_all = qwen35_attn_prologue_multi_kv(
                    qkv_all,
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
                    n_kv_heads=self.n_kv_heads_local,
                    n_q_per_kv=self.n_q_per_kv,
                    page_size=self.page_block_tokens,
                    eps=self.cfg.rms_norm_eps,
                    k_scale_layer=ks_layer,
                    v_scale_layer=vs_layer,
                )
                if is_decode:
                    qwen35_paged_gqa_decode_multi_kv_gated(
                        q_all,
                        gate_all,
                        self.k_cache[layer.kv_idx],
                        self.v_cache[layer.kv_idx],
                        self.block_table_gpu[:rows],
                        self.seq_lens_gpu[:rows],
                        num_active_rows=num_active_rows,
                        partial_out_buf=self.gqa_partial_out,
                        partial_lse_buf=self.gqa_partial_lse,
                        out_buf=self.attn_out_buf,
                        n_q_heads=self.n_q_heads_local,
                        n_q_per_kv=self.n_q_per_kv,
                        num_splits=decode_splits,
                        page_size=self.page_block_tokens,
                        use_grouped=True,
                        k_scale_layer=ks_layer,
                        v_scale_layer=vs_layer,
                    )
                elif (
                    is_verify
                    and not self.use_fp8_kv
                    and num_seqs > 0
                    and rows <= self.gqa_partial_out.shape[0]
                    and (rows % num_seqs == 0)
                    and 2 <= (rows // num_seqs) <= 8
                ):
                    verify_width = rows // num_seqs
                    verify_splits = (
                        self.gqa_decode_max_splits
                        if num_seqs == 1
                        else (32 if num_seqs == 2 else 16)
                    )
                    qwen35_paged_gqa_verify_multi_kv_gated(
                        q_all,
                        gate_all,
                        self.k_cache[layer.kv_idx],
                        self.v_cache[layer.kv_idx],
                        self.block_table_gpu[:num_seqs],
                        self.seq_lens_gpu[:num_seqs],
                        positions,
                        num_seqs=num_seqs,
                        width=verify_width,
                        num_active_rows=num_active_rows,
                        partial_out_buf=self.gqa_partial_out,
                        partial_lse_buf=self.gqa_partial_lse,
                        out_buf=self.attn_out_buf,
                        n_q_heads=self.n_q_heads_local,
                        n_q_per_kv=self.n_q_per_kv,
                        num_splits=verify_splits,
                        page_size=self.page_block_tokens,
                    )
                else:
                    qwen35_paged_gqa_prefill_multi_kv_gated(
                        q_all,
                        gate_all,
                        self.k_cache[layer.kv_idx],
                        self.v_cache[layer.kv_idx],
                        self.block_table_gpu[:num_seqs],
                        eff_qsl,
                        positions,
                        out_buf=self.attn_out_buf,
                        num_seqs=num_seqs,
                        max_seq_len=max_seq_len,
                        n_q_heads=self.n_q_heads_local,
                        n_q_per_kv=self.n_q_per_kv,
                        page_size=self.page_block_tokens,
                        k_scale_layer=ks_layer,
                        v_scale_layer=vs_layer,
                    )
                if async_gqa_o:
                    assert (
                        main_stream is not None
                        and self._exact12_ev_ready_attn is not None
                        and self._exact12_ev_done_attn is not None
                    )
                    main_stream.wait_event(self._exact12_ev_ready_attn)
                    sub_out = qwen35_bf16_linear_bi(
                        self.attn_out_buf[:rows],
                        w_o_tmp,
                        out=self.sub_out_buf[:rows],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    self._exact12_ev_done_attn.record(main_stream)
                    has_attn_done_ev = True
                elif use_prefill_ar_overlap:
                    ovl_attn_in = self.attn_out_buf[:rows]
                    ovl_o_proj_w = layer.w_o_proj
                else:
                    sub_out = self._linear(
                        self.attn_out_buf[:rows],
                        layer.w_o_proj,
                        out=self.sub_out_buf[:rows],
                        is_decode=is_decode,
                        is_verify=is_verify,
                    )

            if use_prefill_ar_overlap:
                assert main_stream is not None and self._prefill_comm_stream is not None
                comm_stream = self._prefill_comm_stream
                ev_c = self._ovl_ev_c
                ev_ar = self._ovl_ev_ar

                # 1. o_proj(s_j) -> AR(s_j) on comm_stream (resolve weight once into buf_attn)
                w_o_mat = self._resolve_prefill_w(ovl_o_proj_w, self._exact12_buf_attn)
                for j in range(ovl_n_splits):
                    sj = ovl_slices[j]
                    qwen35_bf16_linear_bi(
                        ovl_attn_in[sj],
                        w_o_mat,
                        out=self.sub_out_buf[sj],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    ev_c[j].record(main_stream)
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_c[j])
                        self._all_reduce_into(
                            self.sub_out_buf[sj],
                            self.ar_out_buf[sj],
                            is_decode=False,
                            skip_collectives=False,
                        )
                        ev_ar[j].record(comm_stream)

                # 2. MLP(s_j) overlaps with AR(s_{j+1}) & MLP_AR(s_{j-1})
                # Resolve gate_up into prefill_w_buf and down into buf_attn ONCE for all slices!
                w_gu_mat = self._resolve_prefill_w(layer.mlp.w_gate_up, self._exact12_prefill_w_buf)
                w_dn_mat = self._resolve_prefill_w(layer.mlp.w_down, self._exact12_buf_attn)
                for j in range(ovl_n_splits):
                    sj = ovl_slices[j]
                    main_stream.wait_event(ev_ar[j])
                    add_zero_centered_rmsnorm(
                        hidden[sj],
                        self.ar_out_buf[sj],
                        layer.post_attn_norm_w,
                        eps=self.cfg.rms_norm_eps,
                        out=normed[sj],
                        amax_out=None,
                    )
                    gu_j = qwen35_bf16_linear_bi(
                        normed[sj],
                        w_gu_mat,
                        out=self.mlp_gate_up_buf[sj],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    act_j = fused_swiglu_bf16(gu_j, out=self.mlp_act_buf[sj], amax_out=None)
                    qwen35_bf16_linear_bi(
                        act_j,
                        w_dn_mat,
                        out=self.mlp_out_buf[sj],
                        is_decode=False,
                        splitk_buf=self.w8a16_splitk_buf,
                    )
                    ev_c[j].record(main_stream)
                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(ev_c[j])
                        self._all_reduce_into(
                            self.mlp_out_buf[sj],
                            self.ar_out_buf[sj],
                            is_decode=False,
                            skip_collectives=False,
                        )
                        ev_ar[j].record(comm_stream)

                # 3. Next layer input_norm + qkv_proj for slices 0..N-2 overlaps with MLP_AR(N-1)!
                has_next = idx + 1 < len(self.layers)
                next_norm_w = (
                    self.layers[idx + 1].input_norm_w if has_next else self.final_norm_w
                )
                if has_next:
                    next_layer = self.layers[idx + 1]
                    if isinstance(next_layer, _LinearLayerWeights):
                        ovl_w_next_qkv = self._resolve_prefill_w(
                            next_layer.w_qkvzba, self._exact12_prefill_w_buf
                        )
                        next_qkv_buf = self.qkvzba_buf
                    else:
                        ovl_w_next_qkv = self._resolve_prefill_w(
                            next_layer.w_qkv, self._exact12_prefill_w_buf
                        )
                        next_qkv_buf = self.qkv_all_buf
                    for j in range(ovl_n_splits - 1):
                        sj = ovl_slices[j]
                        main_stream.wait_event(ev_ar[j])
                        add_zero_centered_rmsnorm(
                            hidden[sj],
                            self.ar_out_buf[sj],
                            next_norm_w,
                            eps=self.cfg.rms_norm_eps,
                            out=normed[sj],
                            amax_out=None,
                        )
                        qwen35_bf16_linear_bi(
                            normed[sj],
                            ovl_w_next_qkv,
                            out=next_qkv_buf[sj],
                            is_decode=False,
                            splitk_buf=self.w8a16_splitk_buf,
                        )
                    ovl_qkv_s0_ready = True
                else:
                    for j in range(ovl_n_splits):
                        sj = ovl_slices[j]
                        main_stream.wait_event(ev_ar[j])
                        add_zero_centered_rmsnorm(
                            hidden[sj],
                            self.ar_out_buf[sj],
                            self.final_norm_w,
                            eps=self.cfg.rms_norm_eps,
                            out=normed[sj],
                            amax_out=None,
                        )
                continue

            async_mlp_gu = (
                use_async_exact12
                and layer.mlp.w_gate_up.w_bf16 is None
                and layer.mlp.w_gate_up.w_exact12 is not None
            )
            if async_mlp_gu:
                assert (
                    self._exact12_decomp_stream is not None
                    and self._exact12_prefill_w_buf is not None
                    and self._exact12_ev_ready_down is not None
                    and self._exact12_ev_done_down is not None
                    and layer.mlp.w_gate_up.w_exact12 is not None
                )
                if has_down_done_ev:
                    self._exact12_decomp_stream.wait_event(self._exact12_ev_done_down)
                ew_gu = layer.mlp.w_gate_up.w_exact12
                w_gu_tmp = self._exact12_prefill_w_buf[: ew_gu.n_dim * ew_gu.k_dim].view(
                    ew_gu.n_dim, ew_gu.k_dim
                )
                with torch.cuda.stream(self._exact12_decomp_stream):
                    decompress_bf16_exact12(ew_gu, w_gu_tmp)
                    self._exact12_ev_ready_down.record(self._exact12_decomp_stream)

            self._all_reduce_add_rmsnorm(
                sub_out,
                hidden,
                layer.post_attn_norm_w,
                normed_out=normed,
                amax_out=amax_buf,
                is_decode=is_decode,
                skip_collectives=skip_collectives,
            )

            async_mlp_down = (
                use_async_exact12
                and layer.mlp.w_down.w_bf16 is None
                and layer.mlp.w_down.w_exact12 is not None
            )
            if async_mlp_down:
                assert (
                    self._exact12_decomp_stream is not None
                    and self._exact12_buf_attn is not None
                    and self._exact12_ev_ready_attn is not None
                    and self._exact12_ev_done_attn is not None
                    and layer.mlp.w_down.w_exact12 is not None
                )
                if has_attn_done_ev:
                    self._exact12_decomp_stream.wait_event(self._exact12_ev_done_attn)
                ew_dn = layer.mlp.w_down.w_exact12
                w_dn_tmp = self._exact12_buf_attn[: ew_dn.n_dim * ew_dn.k_dim].view(
                    ew_dn.n_dim, ew_dn.k_dim
                )
                with torch.cuda.stream(self._exact12_decomp_stream):
                    decompress_bf16_exact12(ew_dn, w_dn_tmp)
                    self._exact12_ev_ready_attn.record(self._exact12_decomp_stream)

            if (
                is_decode
                and rows <= 16
                and layer.mlp.w_gate_up.w_int4_q is not None
                and layer.mlp.w_gate_up.w_int4_sc is not None
                and layer.mlp.w_gate_up.w_int4_off is not None
            ):
                gate_up = qwen35_int4_2g128_linear(
                    normed,
                    layer.mlp.w_gate_up.w_int4_q,
                    layer.mlp.w_gate_up.w_int4_sc,
                    layer.mlp.w_gate_up.w_int4_off,
                    out=self.mlp_gate_up_buf[:rows],
                )
                act = fused_swiglu_bf16(gate_up, out=self.mlp_act_buf)
            elif (
                is_decode
                and rows <= 16
                and layer.mlp.w_gate_up.w_int6_lo is not None
                and layer.mlp.w_gate_up.w_int6_hi is not None
                and layer.mlp.w_gate_up.w_int6_scale is not None
            ):
                act = qwen35_int6_gate_up_swiglu_decode(
                    normed,
                    layer.mlp.w_gate_up.w_int6_lo,
                    layer.mlp.w_gate_up.w_int6_hi,
                    layer.mlp.w_gate_up.w_int6_scale,
                    out=self.mlp_act_buf,
                    sub_k=64,
                )
            elif (
                is_decode
                and rows <= 16
                and layer.mlp.w_gate_up.w_fp8 is not None
                and layer.mlp.w_gate_up.w_scale_1d is not None
                and layer.mlp.w_gate_up.w_scale_1d.numel() == 1
            ):
                act = qwen35_fp8_gate_up_swiglu_decode(
                    normed,
                    layer.mlp.w_gate_up.w_fp8,
                    layer.mlp.w_gate_up.w_scale_1d,
                    out=self.mlp_act_buf,
                )
            elif (
                (is_decode or is_verify)
                and 5 <= rows <= 16
                and self.inter_local <= 4096
                and layer.mlp.w_gate_up.w_bf16 is not None
            ):
                gate_up = qwen35_bf16_linear_bi(
                    normed,
                    layer.mlp.w_gate_up.w_bf16,
                    out=self.mlp_gate_up_buf[:rows],
                    is_decode=False,
                    splitk_buf=self.w8a16_splitk_buf,
                )
                act = fused_swiglu_bf16(gate_up, out=self.mlp_act_buf, amax_out=amax_buf)
            elif (
                (is_decode or is_verify)
                and rows <= 16
                and layer.mlp.w_gate_up.w_exact12 is not None
            ):
                act = qwen35_bf16_exact12_gate_up_swiglu_decode(
                    normed,
                    layer.mlp.w_gate_up.w_exact12,
                    out=self.mlp_act_buf,
                    tmp_gu_buf=self.mlp_gate_up_buf,
                    fused_swiglu_fn=fused_swiglu_bf16,
                )
            elif (
                (is_decode or is_verify)
                and rows <= 16
                and layer.mlp.w_gate_up.w_bf16 is not None
                and (layer.mlp.w_gate_up.w_bf16.shape[1] % 128 == 0)
            ):
                act = qwen35_bf16_gate_up_swiglu_decode(
                    normed,
                    layer.mlp.w_gate_up.w_bf16,
                    out=self.mlp_act_buf,
                )
            elif async_mlp_gu:
                assert (
                    main_stream is not None
                    and self._exact12_ev_ready_down is not None
                    and self._exact12_ev_done_down is not None
                )
                main_stream.wait_event(self._exact12_ev_ready_down)
                gate_up = qwen35_bf16_linear_bi(
                    normed,
                    w_gu_tmp,
                    out=self.mlp_gate_up_buf[:rows],
                    is_decode=False,
                    splitk_buf=self.w8a16_splitk_buf,
                )
                self._exact12_ev_done_down.record(main_stream)
                has_down_done_ev = True
                act = fused_swiglu_bf16(gate_up, out=self.mlp_act_buf, amax_out=amax_buf)
            else:
                gate_up = self._linear(
                    normed,
                    layer.mlp.w_gate_up,
                    out=self.mlp_gate_up_buf[:rows],
                    precomputed_amax=track_fp8_amax,
                    is_decode=is_decode,
                    is_verify=is_verify,
                )
                act = fused_swiglu_bf16(gate_up, out=self.mlp_act_buf, amax_out=amax_buf)
            if async_mlp_down:
                assert (
                    main_stream is not None
                    and self._exact12_ev_ready_attn is not None
                    and self._exact12_ev_done_attn is not None
                )
                main_stream.wait_event(self._exact12_ev_ready_attn)
                mlp_out = qwen35_bf16_linear_bi(
                    act,
                    w_dn_tmp,
                    out=self.mlp_out_buf[:rows],
                    is_decode=False,
                    splitk_buf=self.w8a16_splitk_buf,
                )
                self._exact12_ev_done_attn.record(main_stream)
                has_attn_done_ev = True
            else:
                mlp_out = self._linear(
                    act,
                    layer.mlp.w_down,
                    out=self.mlp_out_buf[:rows],
                    precomputed_amax=track_fp8_amax,
                    is_decode=is_decode,
                    is_verify=is_verify,
                )
            has_next = idx + 1 < len(self.layers)
            next_norm_w = (
                self.layers[idx + 1].input_norm_w if has_next else self.final_norm_w
            )
            self._all_reduce_add_rmsnorm(
                mlp_out,
                hidden,
                next_norm_w,
                normed_out=normed,
                amax_out=(amax_buf if has_next else None),
                is_decode=is_decode,
                skip_collectives=skip_collectives,
            )

        return normed

    def _lm_head_f32(self, h_sel: torch.Tensor) -> torch.Tensor:
        if (
            self.lm_head_w_int6_lo is not None
            and self.lm_head_w_int6_hi is not None
            and self.lm_head_w_int6_scale is not None
        ):
            num_rows = h_sel.shape[0]
            if self.lm_logits_f32_buf is not None and num_rows <= self.lm_logits_f32_buf.shape[0]:
                out = self.lm_logits_f32_buf[:num_rows]
            else:
                out = torch.empty(
                    (num_rows, self.vocab_per_rank), dtype=torch.float32, device=self.device
                )
            return qwen35_int6_lm_head(
                h_sel,
                self.lm_head_w_int6_lo,
                self.lm_head_w_int6_hi,
                self.lm_head_w_int6_scale,
                out=out,
                sub_k=128,
            )
        if self.lm_head_w_fp8 is not None and self.lm_head_w_scale_1d is not None:
            num_rows = h_sel.shape[0]
            if self.lm_logits_f32_buf is not None and num_rows <= self.lm_logits_f32_buf.shape[0]:
                out = self.lm_logits_f32_buf[:num_rows]
            else:
                out = torch.empty((num_rows, self.vocab_per_rank), dtype=torch.float32, device=self.device)
            return qwen35_fp8_lm_head(h_sel, self.lm_head_w_fp8, self.lm_head_w_scale_1d, out=out)
        if self.lm_head_w_exact12 is not None:
            assert self._exact12_prefill_w_buf is not None
            num_rows = h_sel.shape[0]
            out = torch.empty(
                (num_rows, self.vocab_per_rank), dtype=torch.float32, device=self.device
            )
            return qwen35_bf16_exact12_lm_head_f32(
                h_sel,
                self.lm_head_w_exact12,
                staging_buf=self._exact12_prefill_w_buf,
                out=out,
            )
        return torch.mm(h_sel, self.lm_head_w.T, out_dtype=torch.float32)

    def _sample_rows_into_argmax(
        self,
        hidden: torch.Tensor,
        sample_rows: torch.Tensor | None,
        num_sample: int,
        *,
        return_local_logits: bool = False,
        skip_argmax: bool = False,
    ) -> torch.Tensor | None:
        h_sel = hidden[:num_sample] if sample_rows is None else hidden.index_select(0, sample_rows)
        if self.argmax_channel is None:
            if (
                (not return_local_logits)
                and (not skip_argmax)
                and self.lm_head_w_int6_lo is not None
                and self.lm_head_w_int6_hi is not None
                and self.lm_head_w_int6_scale is not None
                and num_sample <= self._lm_top2_b_max1.shape[0]
            ):
                qwen35_int6_lm_head_top2(
                    h_sel,
                    self.lm_head_w_int6_lo,
                    self.lm_head_w_int6_hi,
                    self.lm_head_w_int6_scale,
                    b_max1=self._lm_top2_b_max1,
                    b_id1=self._lm_top2_b_id1,
                    b_max2=self._lm_top2_b_max2,
                    b_id2=self._lm_top2_b_id2,
                    b_lse=self._lm_top2_b_lse,
                    out_tokens=self.out_tokens_gpu,
                    out_logprobs=self.out_logprobs_gpu,
                    sub_k=128,
                )
                return None
            if (
                (not return_local_logits)
                and (not skip_argmax)
                and self.lm_head_w_exact12 is not None
                and 0 < num_sample <= 16
                and num_sample <= self._lm_top2_b_max1.shape[0]
            ):
                qwen35_bf16_exact12_lm_head_top2(
                    h_sel,
                    self.lm_head_w_exact12,
                    b_max1=self._lm_top2_b_max1,
                    b_id1=self._lm_top2_b_id1,
                    b_max2=self._lm_top2_b_max2,
                    b_id2=self._lm_top2_b_id2,
                    b_lse=self._lm_top2_b_lse,
                    out_tokens=self.out_tokens_gpu,
                    out_logprobs=self.out_logprobs_gpu,
                )
                return None
            if (
                (not return_local_logits)
                and (not skip_argmax)
                and self.lm_head_w_fp8 is None
                and self.lm_head_w_int6_lo is None
                and self.lm_head_w.numel() > 0
                and (self.lm_head_w.shape[1] % 128 == 0)
                and num_sample <= self._lm_top2_b_max1.shape[0]
            ):
                qwen35_bf16_lm_head_top2(
                    h_sel,
                    self.lm_head_w,
                    b_max1=self._lm_top2_b_max1,
                    b_id1=self._lm_top2_b_id1,
                    b_max2=self._lm_top2_b_max2,
                    b_id2=self._lm_top2_b_id2,
                    b_lse=self._lm_top2_b_lse,
                    out_tokens=self.out_tokens_gpu,
                    out_logprobs=self.out_logprobs_gpu,
                )
                return None
            logits_f32 = self._lm_head_f32(h_sel)
            if not skip_argmax:
                top2_vals, top2_ids = torch.topk(logits_f32, k=2, dim=-1)
                lse = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
                top2_lps = (top2_vals - lse).to(torch.float32)
                self.out_tokens_gpu[:num_sample].copy_(top2_ids.to(torch.int32))
                self.out_logprobs_gpu[:num_sample].copy_(top2_lps.view(torch.int32))
            if return_local_logits:
                return logits_f32.to(torch.bfloat16)
            return None

        if (
            (not return_local_logits)
            and (not skip_argmax)
            and self.lm_head_w_exact12 is not None
            and 0 < num_sample <= (8 if self.lm_head_w.numel() > 0 else 16)
            and num_sample <= self._lm_top2_b_max1.shape[0]
        ):
            qwen35_bf16_exact12_lm_head_top2(
                h_sel,
                self.lm_head_w_exact12,
                b_max1=self._lm_top2_b_max1,
                b_id1=self._lm_top2_b_id1,
                b_max2=self._lm_top2_b_max2,
                b_id2=self._lm_top2_b_id2,
                b_lse=self._lm_top2_b_lse,
                out_tokens=self.local_top2_ids_buf[:num_sample],
                out_logprobs=self.local_top2_vals_buf[:num_sample].view(torch.int32),
                raw_logits=True,
            )
            self.argmax_channel.gather_argmax_from_top2(
                num_sample,
                local_top2_vals=self.local_top2_vals_buf[:num_sample],
                local_top2_ids=self.local_top2_ids_buf[:num_sample],
                out_tokens=self.out_tokens_gpu[:num_sample],
                out_logprob_bits=self.out_logprobs_gpu[:num_sample],
                vocab_per_rank=self.vocab_per_rank,
            )
            return None

        if self.lm_head_w.numel() == 0 and self.lm_head_w_exact12 is not None:
            local_logits = self._lm_head_f32(h_sel).to(torch.bfloat16)
        elif num_sample <= self.local_logits_buf.shape[0]:
            local_logits = torch.mm(h_sel, self.lm_head_w.T, out=self.local_logits_buf[:num_sample])
        else:
            local_logits = F.linear(h_sel, self.lm_head_w).contiguous()

        if not skip_argmax:
            self.argmax_channel.gather_argmax(
                local_logits,
                local_top2_vals=self.local_top2_vals_buf[:num_sample],
                local_top2_ids=self.local_top2_ids_buf[:num_sample],
                out_tokens=self.out_tokens_gpu[:num_sample],
                out_logprob_bits=self.out_logprobs_gpu[:num_sample],
                vocab_per_rank=self.vocab_per_rank,
            )

        return local_logits if return_local_logits else None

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
        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=local_logits,
            count=num_sample,
            vocab_size=self.cfg.vocab_size,
            world_size=self.world_size,
            tp_group=self.nccl_group if self.world_size > 1 else None,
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

    def _warmup_prefill_kernels(self) -> None:
        warm_sizes = [t for t in (1, 16, 32, 64, 128, 256, self.max_step_tokens) if t <= self.max_step_tokens]
        # Deduplicate while preserving order
        seen_t: set[int] = set()
        for t in warm_sizes:
            if t in seen_t:
                continue
            seen_t.add(t)
            self.token_ids_gpu[:t].zero_()
            self.positions_gpu[:t].copy_(torch.arange(t, dtype=torch.int32, device=self.device))
            self.rope_positions_gpu[:t].copy_(self.positions_gpu[:t])
            self.req_slots_gpu[:t].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:t].fill_(self.dummy_page * self.page_block_tokens)
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = t
            self.seq_lens_gpu[0] = t
            self.block_table_gpu[0].fill_(self.dummy_page)
            h_plan_1 = None
            if t >= 64:
                q_s_1 = np.array([0, t], dtype=np.int32)
                p_1 = np.arange(t, dtype=np.int32)
                sl_1 = np.full(t, self.dummy_slot, dtype=np.int32)
                h_plan_1 = self._build_gdn_hybrid_plan(q_s_1, p_1, sl_1, None, t)
            h = self._forward_backbone(
                rows=t,
                num_seqs=1,
                num_active_rows=t,
                is_decode=False,
                max_seq_len=t,
                gdn_hybrid_plan=h_plan_1,
                skip_collectives=True,
            )
            self._sample_rows_into_argmax(h, None, 1, skip_argmax=True)
            if (
                t in (256, self.max_step_tokens)
                and self._apc_conv_states is not None
                and self._apc_save_slot_ids_gpu is not None
            ):
                sv_t = np.full(t, -1, dtype=np.int32)
                sv_t[255 if t >= 256 else 63] = 0
                self._apc_save_slot_ids_gpu[:t].copy_(torch.from_numpy(sv_t).to(self.device))
                q_s_1 = np.array([0, t], dtype=np.int32)
                p_1 = np.arange(t, dtype=np.int32)
                sl_1 = np.full(t, self.dummy_slot, dtype=np.int32)
                h_plan_sv = self._build_gdn_hybrid_plan(q_s_1, p_1, sl_1, sv_t, t)
                self._forward_backbone(
                    rows=t,
                    num_seqs=1,
                    num_active_rows=t,
                    is_decode=False,
                    max_seq_len=t,
                    save_slot_ids_gpu=self._apc_save_slot_ids_gpu[:t],
                    save_chunk_aligned=True,
                    gdn_hybrid_plan=h_plan_sv,
                    skip_collectives=True,
                )
        # Warmup multi-sequence varlen FlashInfer CuTe-DSL & hybrid paths (save=False & save=True)
        if self.max_seqs >= 2 and self.max_step_tokens >= 512:
            self.token_ids_gpu[:512].zero_()
            pos2 = torch.cat(
                [
                    torch.arange(256, dtype=torch.int32, device=self.device),
                    torch.arange(256, dtype=torch.int32, device=self.device),
                ]
            )
            self.positions_gpu[:512].copy_(pos2)
            self.rope_positions_gpu[:512].copy_(pos2)
            self.req_slots_gpu[:512].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:512].fill_(self.dummy_page * self.page_block_tokens)
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = 256
            self.query_start_loc_gpu[2] = 512
            self.seq_lens_gpu[:2].fill_(256)
            self.block_table_gpu[:2].fill_(self.dummy_page)
            self._forward_backbone(
                rows=512,
                num_seqs=2,
                num_active_rows=512,
                is_decode=False,
                max_seq_len=256,
                skip_collectives=True,
            )
            # Warmup hybrid path with HAS_SAVE_STATES=False (mixed short+long batch without APC save)
            q_s_nosave = np.array([0, 168, 200], dtype=np.int32)
            p_nosave = np.concatenate(
                [np.arange(168, dtype=np.int32), np.arange(32, dtype=np.int32)]
            )
            sl_nosave = np.full(200, self.dummy_slot, dtype=np.int32)
            self.positions_gpu[:200].copy_(torch.from_numpy(p_nosave).to(self.device))
            self.rope_positions_gpu[:200].copy_(self.positions_gpu[:200])
            self.query_start_loc_gpu[:3].copy_(torch.from_numpy(q_s_nosave).to(self.device))
            h_plan_nosave = self._build_gdn_hybrid_plan(q_s_nosave, p_nosave, sl_nosave, None, 200)
            self._forward_backbone(
                rows=200,
                num_seqs=2,
                num_active_rows=200,
                is_decode=False,
                max_seq_len=168,
                gdn_hybrid_plan=h_plan_nosave,
                skip_collectives=True,
            )
            if self._apc_conv_states is not None and self._apc_save_slot_ids_gpu is not None:
                self.positions_gpu[:512].copy_(pos2)
                self.rope_positions_gpu[:512].copy_(pos2)
                self.query_start_loc_gpu[0] = 0
                self.query_start_loc_gpu[1] = 256
                self.query_start_loc_gpu[2] = 512
                self._apc_save_slot_ids_gpu[:512].fill_(-1)
                self._apc_save_slot_ids_gpu[255] = 0
                self._apc_save_slot_ids_gpu[511] = 0
                sv256_np = np.full(512, -1, dtype=np.int32)
                sv256_np[255] = 0
                sv256_np[511] = 0
                q_s_512 = np.array([0, 256, 512], dtype=np.int32)
                p_512 = np.concatenate([np.arange(256, dtype=np.int32), np.arange(256, dtype=np.int32)])
                sl_512 = np.full(512, self.dummy_slot, dtype=np.int32)
                h_plan_256 = self._build_gdn_hybrid_plan(q_s_512, p_512, sl_512, sv256_np, 512)
                self._forward_backbone(
                    rows=512,
                    num_seqs=2,
                    num_active_rows=512,
                    is_decode=False,
                    max_seq_len=256,
                    save_slot_ids_gpu=self._apc_save_slot_ids_gpu[:512],
                    save_chunk_aligned=True,
                    gdn_hybrid_plan=h_plan_256,
                    skip_collectives=True,
                )
                # Warmup hybrid misaligned-prefix + mixed-decode GDN path (HAS_SAVE_STATES=True, stride=64)
                q_s_np = np.array([0, 257, 258], dtype=np.int32)
                p_np = np.concatenate(
                    [np.arange(63, 63 + 257, dtype=np.int32), np.array([10], dtype=np.int32)]
                )
                sv_np = np.full(258, -1, dtype=np.int32)
                sv_np[0] = 0
                sv_np[64] = 0
                sl_258 = np.full(258, self.dummy_slot, dtype=np.int32)
                self.positions_gpu[:258].copy_(torch.from_numpy(p_np).to(self.device))
                self.rope_positions_gpu[:258].copy_(self.positions_gpu[:258])
                self.query_start_loc_gpu[:3].copy_(torch.from_numpy(q_s_np).to(self.device))
                self._apc_save_slot_ids_gpu[:258].copy_(torch.from_numpy(sv_np).to(self.device))
                h_plan = self._build_gdn_hybrid_plan(q_s_np, p_np, sl_258, sv_np, 258)
                self._forward_backbone(
                    rows=258,
                    num_seqs=2,
                    num_active_rows=258,
                    is_decode=False,
                    max_seq_len=257,
                    save_slot_ids_gpu=self._apc_save_slot_ids_gpu[:258],
                    save_chunk_aligned=False,
                    gdn_hybrid_plan=h_plan,
                    skip_collectives=True,
                )
        # Warmup non-CP SM120 FlashInfer GDN path (num_seqs * n_v_heads >= SMs, e.g. C=8/16)
        # so high-concurrency prefill never triggers a live CuTe-DSL JIT compile.
        n_ncp = min(self.max_seqs, 8)
        if n_ncp >= 6 and self.max_step_tokens >= n_ncp * 128:
            for seq_len_w, ckpt_stride_w in ((128, 0), (256, 256), (64, 64)):
                tot_w = n_ncp * seq_len_w
                if tot_w > self.max_step_tokens:
                    continue
                if ckpt_stride_w > 0 and (
                    self._apc_conv_states is None or self._apc_save_slot_ids_gpu is None
                ):
                    continue
                q_s_ncp = np.arange(0, tot_w + 1, seq_len_w, dtype=np.int32)
                p_ncp = np.tile(np.arange(seq_len_w, dtype=np.int32), n_ncp)
                sl_ncp = np.repeat(np.arange(n_ncp, dtype=np.int32), seq_len_w)
                self.token_ids_gpu[:tot_w].zero_()
                self.positions_gpu[:tot_w].copy_(torch.from_numpy(p_ncp).to(self.device))
                self.rope_positions_gpu[:tot_w].copy_(self.positions_gpu[:tot_w])
                self.req_slots_gpu[:tot_w].copy_(torch.from_numpy(sl_ncp).to(self.device))
                self.slot_mapping_gpu[:tot_w].fill_(self.dummy_page * self.page_block_tokens)
                self.query_start_loc_gpu[: n_ncp + 1].copy_(torch.from_numpy(q_s_ncp).to(self.device))
                self.seq_lens_gpu[:n_ncp].fill_(seq_len_w)
                self.block_table_gpu[:n_ncp].fill_(self.dummy_page)
                sv_ncp: np.ndarray | None = None
                sv_gpu_ncp: torch.Tensor | None = None
                if ckpt_stride_w > 0:
                    sv_ncp = np.full(tot_w, -1, dtype=np.int32)
                    for i_s in range(n_ncp):
                        sv_ncp[i_s * seq_len_w + ckpt_stride_w - 1] = 0
                    assert self._apc_save_slot_ids_gpu is not None
                    self._apc_save_slot_ids_gpu[:tot_w].copy_(torch.from_numpy(sv_ncp).to(self.device))
                    sv_gpu_ncp = self._apc_save_slot_ids_gpu[:tot_w]
                h_plan_ncp = self._build_gdn_hybrid_plan(q_s_ncp, p_ncp, sl_ncp, sv_ncp, tot_w)
                self._forward_backbone(
                    rows=tot_w,
                    num_seqs=n_ncp,
                    num_active_rows=tot_w,
                    is_decode=False,
                    max_seq_len=seq_len_w,
                    save_slot_ids_gpu=sv_gpu_ncp,
                    save_chunk_aligned=(ckpt_stride_w > 0),
                    gdn_hybrid_plan=h_plan_ncp,
                    skip_collectives=True,
                )
            self.conv_states[:, :n_ncp].zero_()
            self.ssm_states[:, :n_ncp].zero_()
        torch.cuda.synchronize(self.device)

    def _capture_decode_graphs(self) -> None:
        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_seqs and b <= self.max_step_tokens]
        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = self._capture_stream.stream(self.device)
        for b in buckets:
            self.token_ids_gpu[:b].zero_()
            self.positions_gpu[:b].fill_(1)
            self.rope_positions_gpu[:b].fill_(1)
            self.req_slots_gpu[:b].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:b].fill_(self.dummy_page * self.page_block_tokens)
            self.seq_lens_gpu[:b].fill_(2)
            self.block_table_gpu[:b].fill_(self.dummy_page)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                h = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h, None, b)
            capture_stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                h_g = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h_g, None, b)
            capture_stream.synchronize()
            self.decode_graphs[b] = g

        # Capture speculative verify CUDA Graphs (e.g. width=4 -> b in {1, 2, 4} -> M in {4, 8, 16})
        if (
            self.spec_method != "none"
            and not self.runtime_config.disable_verify_graphs
            and self._apc_save_slot_ids_gpu is not None
        ):
            width = self.num_spec_tokens + 1
            self.verify_qsl_gpu = (
                torch.arange(self.max_seqs + 1, dtype=torch.int32, device=self.device) * width
            )
            self.verify_buckets = [
                b
                for b in DECODE_GRAPH_BUCKETS
                if b <= self.spec_scratch_seqs and b * width <= min(16, self.max_sample_rows)
            ]
            for b in self.verify_buckets:
                rows = b * width
                self.token_ids_gpu[:rows].zero_()
                pos_v = torch.arange(rows, dtype=torch.int32, device=self.device) % width
                self.positions_gpu[:rows].copy_(pos_v)
                self.rope_positions_gpu[:rows].copy_(pos_v)
                self.req_slots_gpu[:rows].fill_(self.dummy_slot)
                self.slot_mapping_gpu[:rows].fill_(self.dummy_page * self.page_block_tokens)
                self.seq_lens_gpu[:b].fill_(width)
                self.block_table_gpu[:b].fill_(self.dummy_page)
                self._apc_save_slot_ids_gpu[:rows].fill_(-1)
                qsl_b = self.verify_qsl_gpu[: b + 1]
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        h_v = self._forward_backbone(
                            rows=rows,
                            num_seqs=b,
                            num_active_rows=rows,
                            is_decode=False,
                            is_verify=True,
                            max_seq_len=width,
                            qsl_override=qsl_b,
                            save_slot_ids_gpu=self._apc_save_slot_ids_gpu[:rows],
                            save_chunk_aligned=False,
                            gdn_hybrid_plan=None,
                        )
                        self._sample_rows_into_argmax(h_v, None, rows)
                capture_stream.synchronize()

                vg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(vg, pool=graph_pool, stream=capture_stream):
                    h_vg = self._forward_backbone(
                        rows=rows,
                        num_seqs=b,
                        num_active_rows=rows,
                        is_decode=False,
                        is_verify=True,
                        max_seq_len=width,
                        qsl_override=qsl_b,
                        save_slot_ids_gpu=self._apc_save_slot_ids_gpu[:rows],
                        save_chunk_aligned=False,
                        gdn_hybrid_plan=None,
                    )
                    self._sample_rows_into_argmax(h_vg, None, rows)
                capture_stream.synchronize()
                self.verify_graphs[b] = vg
            self.conv_states.zero_()
            self.ssm_states.zero_()
            if self._apc_conv_states is not None:
                self._apc_conv_states.zero_()
            if self._apc_ssm_states is not None:
                self._apc_ssm_states.zero_()
            self.k_cache.zero_()
            self.v_cache.zero_()
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def encode_multimodal(self, plan: StepPlanView, header: StepHeader) -> int:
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
                "received StepOpcode::EncodeMultimodal on a text-only Qwen35DenseSm120StepRunner"
            )
        manifest_path = plan.mm_manifest_path(path_len)
        manifest = load_staged_manifest(manifest_path)
        self._mm_start_event.record()
        state = self.vision_tower.encode_manifest(manifest, cached_prefix_tokens=cached_prefix)
        self._mm_end_event.record()
        self._mm_end_event.synchronize()
        self._slot_mm_states[req_slot] = state
        self._slot_mm_fresh.add(req_slot)
        if 0 <= req_slot < len(self._slot_mrope_deltas_np):
            self._slot_mrope_deltas_np[req_slot] = int(state.mrope_position_delta)
        return max(1, int(self._mm_start_event.elapsed_time(self._mm_end_event) * 1000.0))

    @torch.inference_mode()
    def launch(self, plan: StepPlanView, header: StepHeader) -> _LaunchedStep | None:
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
        need_stochastic = is_sampling or is_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        seq_lens_np = plan.seq_lens(num_seqs)
        sample_rows_np = plan.sample_row_indices(num_sample)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.max_pages_per_seq]

        is_spec_verify = bool(header.is_dspark_verify != 0) and (not is_decode)
        # APC recurrent checkpoint restore on non-verify prefill
        apc_save_ids_np: np.ndarray | None = None
        if self.num_recurrent_checkpoints > 0 and not is_decode and not is_spec_verify:
            restore_np = plan.compressor_slot_ids(num_seqs)
            restored_indices = np.flatnonzero(restore_np >= 0)
            if len(restored_indices) > 0:
                assert (
                    self._apc_conv_states is not None
                    and self._apc_ssm_states is not None
                    and self._apc_restore_src_cpu is not None
                    and self._apc_restore_src_gpu is not None
                    and self._apc_restore_dst_cpu is not None
                    and self._apc_restore_dst_gpu is not None
                )
                n_rest = len(restored_indices)
                self._apc_restore_src_cpu[:n_rest].numpy()[:] = restore_np[restored_indices].astype(
                    np.int32, copy=False
                )
                self._apc_restore_dst_cpu[:n_rest].numpy()[:] = slot_np[
                    q_start_np[restored_indices]
                ].astype(np.int32, copy=False)
                self._apc_restore_src_gpu[:n_rest].copy_(
                    self._apc_restore_src_cpu[:n_rest], non_blocking=True
                )
                self._apc_restore_dst_gpu[:n_rest].copy_(
                    self._apc_restore_dst_cpu[:n_rest], non_blocking=True
                )
                qwen35_batch_rollback_states(
                    conv_states=self.conv_states,
                    conv_scratch=self._apc_conv_states,
                    ssm_states=self.ssm_states,
                    ssm_scratch=self._apc_ssm_states,
                    dst_slots=self._apc_restore_dst_gpu,
                    src_slots=self._apc_restore_src_gpu,
                    num_rb=n_rest,
                )
            raw_save = plan.replay_mask(total_tokens)
            if bool(np.any(raw_save != 0xFF)):
                apc_save_ids_np = np.where(raw_save == 0xFF, -1, raw_save.astype(np.int32))

        q_lens_np = q_start_np[1:] - q_start_np[:-1]
        verify_width = self.num_spec_tokens + 1
        v_bucket = (
            select_decode_bucket(num_seqs, self.verify_buckets[-1])
            if (
                is_spec_verify
                and not need_stochastic
                and self.verify_graphs
                and self.verify_buckets
                and num_seqs <= self.verify_buckets[-1]
                and num_sample == total_tokens
                and total_tokens == num_seqs * verify_width
                and bool(np.all(q_lens_np == verify_width))
            )
            else 0
        )
        use_verify_graph = v_bucket > 0 and v_bucket in self.verify_graphs

        bucket = (
            select_decode_bucket(num_seqs, min(self.max_seqs, 128))
            if (is_decode and self.decode_graph_enabled)
            else 0
        )
        use_graph = bucket > 0 and bucket in self.decode_graphs
        copy_rows = (
            v_bucket * verify_width if use_verify_graph else (bucket if use_graph else total_tokens)
        )
        copy_seqs = v_bucket if use_verify_graph else (bucket if use_graph else num_seqs)

        seq_slots_np = slot_np[q_start_np[:-1]]
        if use_dev_tok:
            self.slots_cpu[:num_seqs].numpy()[:] = seq_slots_np.astype(np.int64)
            self.slots_gpu[:num_seqs].copy_(self.slots_cpu[:num_seqs], non_blocking=True)
            torch.index_select(
                self.slot_last_tok_gpu, 0, self.slots_gpu[:num_seqs], out=self.token_ids_gpu[:num_seqs]
            )
        else:
            t_c = self.token_ids_cpu[:copy_rows].numpy()
            t_c[:total_tokens] = tok_np
            if copy_rows > total_tokens:
                t_c[total_tokens:copy_rows] = 0
            self.token_ids_gpu[:copy_rows].copy_(self.token_ids_cpu[:copy_rows], non_blocking=True)

        p_c = self.positions_cpu[:copy_rows].numpy()
        p_c[:total_tokens] = pos_np
        if copy_rows > total_tokens:
            p_c[total_tokens:copy_rows] = 0
        self.positions_gpu[:copy_rows].copy_(self.positions_cpu[:copy_rows], non_blocking=True)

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
        self.req_slots_gpu[:copy_rows].copy_(self.req_slots_cpu[:copy_rows], non_blocking=True)

        sm_c = self.slot_mapping_cpu[:copy_rows].numpy()
        page_idx = pos_np // self.page_block_tokens
        page_off = pos_np % self.page_block_tokens
        phys_pages = pt_np[slot_np, page_idx]
        sm_c[:total_tokens] = phys_pages * self.page_block_tokens + page_off
        if copy_rows > total_tokens:
            sm_c[total_tokens:copy_rows] = self.dummy_page * self.page_block_tokens
        self.slot_mapping_gpu[:copy_rows].copy_(
            self.slot_mapping_cpu[:copy_rows], non_blocking=True
        )

        bt_c = self.block_table_cpu[:copy_seqs].numpy()
        bt_c[:num_seqs, :] = pt_np[seq_slots_np, :]
        if copy_seqs > num_seqs:
            bt_c[num_seqs:copy_seqs, :] = self.dummy_page
        self.block_table_gpu[:copy_seqs].copy_(self.block_table_cpu[:copy_seqs], non_blocking=True)

        sl_c = self.seq_lens_cpu[:copy_seqs].numpy()
        sl_c[:num_seqs] = seq_lens_np
        if copy_seqs > num_seqs:
            sl_c[num_seqs:copy_seqs] = 2
        self.seq_lens_gpu[:copy_seqs].copy_(self.seq_lens_cpu[:copy_seqs], non_blocking=True)

        if not is_decode:
            qsl_c = self.query_start_loc_cpu[: num_seqs + 1].numpy()
            qsl_c[:] = q_start_np
            self.query_start_loc_gpu[: num_seqs + 1].copy_(
                self.query_start_loc_cpu[: num_seqs + 1], non_blocking=True
            )

        # Multimodal prefill merge (vision embeddings + 3D mRoPE)
        mm_embeds_override: torch.Tensor | None = None
        mm_cos_row: torch.Tensor | None = None
        mm_sin_row: torch.Tensor | None = None
        if (
            not is_decode
            and self.vision_cfg is not None
            and self._slot_mm_states
            and any(int(s) in self._slot_mm_states for s in seq_slots_np)
        ):
            base_embeds = torch.index_select(self.embed_w, 0, self.token_ids_gpu[:total_tokens])
            mm_cos_row, mm_sin_row, _deepstack = merge_qwen4_multimodal_prefill(
                slot_states=self._slot_mm_states,
                emb=base_embeds,
                q_start_np=q_start_np,
                slot_np=slot_np,
                pos_np=pos_np,
                positions_gpu=self.positions_gpu[:total_tokens],
                cos_table=self.cos_gpu,
                sin_table=self.sin_gpu,
                mrope_section=self.vision_cfg.mrope_section,
                mrope_interleaved=self.vision_cfg.mrope_interleaved,
            )
            mm_embeds_override = base_embeds

        # Execute forward pass
        if use_verify_graph:
            assert (
                self._apc_save_slot_ids_cpu is not None
                and self._apc_save_slot_ids_gpu is not None
            )
            save_dest = self._apc_save_slot_ids_cpu[:copy_rows].numpy()
            save_dest.fill(-1)
            for s_i in range(num_seqs):
                beg = s_i * verify_width
                for rel in range(verify_width - 1):
                    save_dest[beg + rel] = (
                        self.num_recurrent_checkpoints + s_i * self.spec_scratch_per_seq + rel
                    )
            self._apc_save_slot_ids_gpu[:copy_rows].copy_(
                self._apc_save_slot_ids_cpu[:copy_rows], non_blocking=True
            )
            self.verify_graphs[v_bucket].replay()
        elif use_graph:
            self.decode_graphs[bucket].replay()
            if need_stochastic:
                sample_slots_arr = np.asarray(
                    [int(slot_np[int(r_i)]) for r_i in sample_rows_np], dtype=np.int32
                )
                # Exact12 graph replay can write only top-2, leaving local_logits_buf stale.
                local_logits = self._sample_rows_into_argmax(
                    self.normed_buf, None, num_sample, return_local_logits=True, skip_argmax=True
                )
                assert local_logits is not None
                self._apply_stochastic_sampling(
                    plan=plan,
                    local_logits=local_logits,
                    num_sample=num_sample,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=sample_slots_arr,
                )
        else:
            save_gpu: torch.Tensor | None = None
            save_aligned = False
            if (
                is_spec_verify
                and self._apc_save_slot_ids_cpu is not None
                and self._apc_save_slot_ids_gpu is not None
            ):
                save_dest = self._apc_save_slot_ids_cpu[:total_tokens].numpy()
                save_dest.fill(-1)
                for s_i in range(num_seqs):
                    beg = int(q_start_np[s_i])
                    end = int(q_start_np[s_i + 1])
                    for row_i in range(beg, end - 1):
                        save_dest[row_i] = (
                            self.num_recurrent_checkpoints
                            + s_i * self.spec_scratch_per_seq
                            + (row_i - beg)
                        )
                self._apc_save_slot_ids_gpu[:total_tokens].copy_(
                    self._apc_save_slot_ids_cpu[:total_tokens], non_blocking=True
                )
                save_gpu = self._apc_save_slot_ids_gpu[:total_tokens]
                save_aligned = False
            elif (
                apc_save_ids_np is not None
                and self._apc_save_slot_ids_cpu is not None
                and self._apc_save_slot_ids_gpu is not None
            ):
                self._apc_save_slot_ids_cpu[:total_tokens].numpy()[:] = apc_save_ids_np
                self._apc_save_slot_ids_gpu[:total_tokens].copy_(
                    self._apc_save_slot_ids_cpu[:total_tokens], non_blocking=True
                )
                save_gpu = self._apc_save_slot_ids_gpu[:total_tokens]
                save_aligned = _are_save_slots_chunk_aligned(q_start_np, apc_save_ids_np)

            max_seq_len = int(np.max(q_lens_np)) if not is_decode else 1
            gdn_hybrid_plan = (
                self._build_gdn_hybrid_plan(
                    q_start_np, pos_np, slot_np, apc_save_ids_np, total_tokens
                )
                if (not is_decode and not is_spec_verify)
                else None
            )
            final_hidden = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                num_active_rows=total_tokens,
                is_decode=is_decode,
                is_verify=is_spec_verify,
                max_seq_len=max_seq_len,
                mm_embeds_override=mm_embeds_override,
                mm_cos_row=mm_cos_row,
                mm_sin_row=mm_sin_row,
                save_slot_ids_gpu=save_gpu,
                save_chunk_aligned=save_aligned,
                gdn_hybrid_plan=gdn_hybrid_plan,
            )

            sr_gpu: torch.Tensor | None = None
            if not ((is_decode or is_spec_verify) and num_sample == total_tokens):
                self.sample_rows_cpu[:num_sample].numpy()[:] = sample_rows_np
                self.sample_rows_gpu[:num_sample].copy_(
                    self.sample_rows_cpu[:num_sample], non_blocking=True
                )
                sr_gpu = self.sample_rows_gpu[:num_sample]

            if need_stochastic:
                local_logits = self._sample_rows_into_argmax(
                    final_hidden, sr_gpu, num_sample, return_local_logits=True, skip_argmax=True
                )
                assert local_logits is not None
                sample_slots_arr = np.asarray(
                    [int(slot_np[int(r_i)]) for r_i in sample_rows_np], dtype=np.int32
                )
                self._apply_stochastic_sampling(
                    plan=plan,
                    local_logits=local_logits,
                    num_sample=num_sample,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=sample_slots_arr,
                )
            else:
                self._sample_rows_into_argmax(final_hidden, sr_gpu, num_sample)

        # Update device-resident last token for pipelined decode
        sample_slots_out = [int(slot_np[int(r_i)]) for r_i in sample_rows_np]
        if num_sample > 0:
            if not is_spec_verify:
                self.slots_cpu[:num_sample].numpy()[:] = np.asarray(sample_slots_out, dtype=np.int64)
                self.slots_gpu[:num_sample].copy_(self.slots_cpu[:num_sample], non_blocking=True)
                self.slot_last_tok_gpu.index_copy_(
                    0, self.slots_gpu[:num_sample], self.out_tokens_gpu[:num_sample, 0].to(torch.int64)
                )
            if self.is_result_rank or is_spec_verify:
                self._out_tokens_cpu[parity][:num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self._out_logprobs_cpu[parity][:num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )

        self.end_events[parity].record()
        return _LaunchedStep(
            parity=parity,
            num_out=num_sample,
            sample_slots_out=sample_slots_out,
            is_speculative=is_spec_verify,
            token_ids_np=(tok_np.copy() if is_spec_verify else None),
            sample_rows_np=(sample_rows_np.copy() if is_spec_verify else None),
            query_start_np=(q_start_np.copy() if is_spec_verify else None),
            slot_np=(slot_np.copy() if is_spec_verify else None),
        )

    def _rollback_recurrent_states(self, verified: list[VerifiedSequence]) -> None:
        if (
            self._apc_conv_states is None
            or self._apc_ssm_states is None
            or self._apc_restore_src_cpu is None
            or self._apc_restore_src_gpu is None
            or self._apc_restore_dst_cpu is None
            or self._apc_restore_dst_gpu is None
        ):
            raise RuntimeError("speculative verification requires recurrent scratch states")
        rb_src: list[int] = []
        rb_dst: list[int] = []
        for sequence in verified:
            num_drafts = len(sequence.rows) - 1
            num_accepted = len(sequence.accepted_tokens)
            if num_drafts <= 0 or num_accepted > num_drafts:
                continue
            scratch_slot = (
                self.num_recurrent_checkpoints
                + sequence.batch_index * self.spec_scratch_per_seq
                + num_accepted
                - 1
            )
            rb_src.append(scratch_slot)
            rb_dst.append(sequence.req_slot)
        if rb_src:
            n_rb = len(rb_src)
            self._apc_restore_src_cpu[:n_rb].numpy()[:] = np.asarray(rb_src, dtype=np.int32)
            self._apc_restore_dst_cpu[:n_rb].numpy()[:] = np.asarray(rb_dst, dtype=np.int32)
            self._apc_restore_src_gpu[:n_rb].copy_(
                self._apc_restore_src_cpu[:n_rb], non_blocking=True
            )
            self._apc_restore_dst_gpu[:n_rb].copy_(
                self._apc_restore_dst_cpu[:n_rb], non_blocking=True
            )
            qwen35_batch_rollback_states(
                conv_states=self.conv_states,
                conv_scratch=self._apc_conv_states,
                ssm_states=self.ssm_states,
                ssm_scratch=self._apc_ssm_states,
                dst_slots=self._apc_restore_dst_gpu,
                src_slots=self._apc_restore_src_gpu,
                num_rb=n_rb,
            )

    @torch.inference_mode()
    def finish(self, step: _LaunchedStep | None) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        outputs: list[SeqResult] = []
        if step.is_speculative and step.num_out > 0:
            assert (
                step.token_ids_np is not None
                and step.sample_rows_np is not None
                and step.query_start_np is not None
                and step.slot_np is not None
            )
            toks_np = self._out_tokens_np[p][: step.num_out, 0]
            lps_np = self._out_logprobs_np[p][: step.num_out, 0]
            ru_toks_np = self._out_tokens_np[p][: step.num_out, 1]
            ru_lps_np = self._out_logprobs_np[p][: step.num_out, 1]
            verified = verify_batch(
                predictions=toks_np,
                logprob_bits=lps_np,
                token_ids=step.token_ids_np,
                sample_rows=step.sample_rows_np,
                query_start_loc=step.query_start_np,
                req_slot_ids=step.slot_np,
                runner_up_tokens=ru_toks_np,
                runner_up_logprob_bits=ru_lps_np,
            )
            self._rollback_recurrent_states(verified)
            if verified:
                n_v = len(verified)
                self.slots_cpu[:n_v].numpy()[:] = np.asarray(
                    [seq.req_slot for seq in verified], dtype=np.int64
                )
                self.token_ids_cpu[:n_v].numpy()[:] = np.asarray(
                    [seq.accepted_tokens[-1] for seq in verified], dtype=np.int64
                )
                self.slots_gpu[:n_v].copy_(self.slots_cpu[:n_v], non_blocking=True)
                self.token_ids_gpu[:n_v].copy_(self.token_ids_cpu[:n_v], non_blocking=True)
                self.slot_last_tok_gpu.index_copy_(
                    0, self.slots_gpu[:n_v], self.token_ids_gpu[:n_v]
                )
            self.end_events[p].record()
            self.end_events[p].synchronize()
            if self.is_result_rank:
                outputs = seq_results(verified, {})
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

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def signal_abort(self) -> None:
        if self.communicator is not None:
            self.communicator.signal_abort()
        if self.argmax_channel is not None:
            self.argmax_channel.signal_abort()

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if abort:
            self.signal_abort()
        self.decode_graphs.clear()
        self.verify_graphs.clear()
        self._capture_stream.close()
        if self.argmax_channel is not None:
            self.argmax_channel.close(abort=abort)
        if self.communicator is not None:
            self.communicator.close()
        if self.exchange_group is not None and dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
