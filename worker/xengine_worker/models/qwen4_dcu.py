# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=1/2/4/8 BF16 Hygon DCU BW1000 (`gfx936`) runner for Qwen4-35B-A3B (`qwen4_moe`).

Architecture (`Qwen4MoeForConditionalGeneration` text backbone, strictly isolated from SM120/SAIL/Ascend):
- 40 layers: 10 x (3 x GatedDeltaNet with `output_gate_type="sigmoid"` + 1 x Qwen Sparse
  Attention (`QSA`, Block-4 compressed-K indexer, Top-512 block budget)), each with 256-expert
  Top-8 BF16 MoE + sigmoid-gated shared expert.
- 4-stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`, `hc_hidden=8192`) with mandatory
  post-combine BF16 rounding before the next `GroupedGemmaRMSNorm`, plus final
  `hyper_connection_mixer` (`[T, 8192] -> [T, 2048]`, no `model.norm`).
- Layer-1 Per-Layer Embedding (`PLE`, `ple_layer_ids=[2]`): 16 SplitMix64 n-gram heads across
  128 pre-sharded embedding tables (`128 / TP` shards/rank resident in HBM), signed-sqrt
  sigmoid gating, and 9-frame dilated (`k=4, d=3`) depthwise causal conv1d.
- Native Wave64 HIP C++ kernels (`dcu_qwen4_kernels.hip`, `dcu_qwen35_kernels.hip`,
  `hsw_allreduce_kernels.hip`, `dcu_skinny_gemv_kernels.hip`), full-40-layer HIP Graph decode
  capture (orthogonal to sampling flags) including HSW P2P AllReduce and HSW P2P Top-2 Argmax.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
from datetime import timedelta
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

from xengine_worker.dcu_config import DcuRuntimeConfig
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.kernels_dcu.dcu_ops import dcu_linear_bf16
from xengine_worker.kernels_dcu.hip_runtime import (
    current_hip_stream_ptr,
    get_dcu_kernel_library,
)
from xengine_worker.kernels_dcu.hsw_collectives import HswP2pAllReduce
from xengine_worker.models._deepseek_v41_common import stage_and_sample_stochastic_logits
from xengine_worker.models._qwen4_common import (
    QWEN4_DECODE_GRAPH_BUCKETS,
    compute_qwen4_sample_capacity,
    select_qwen4_decode_bucket,
    select_qwen4_verify_bucket,
)
from xengine_worker.models.qwen4_dcu_mtp import Qwen4DcuMtpDrafter
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.shm_bridge import (
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_PENALTY,
    STEP_FLAG_SAMPLING,
    SeqResult,
    ShmBridge,
    StepHeader,
    StepPlanView,
)
from xengine_worker.spec_decode import (
    VerifiedSequence,
    compute_spec_scratch_pool_plan,
    seq_results,
    speculative_scratch_slot,
    verify_batch,
)

QSA_DENSE_MAX_SEQ_LEN = 2051


@dataclass(frozen=True)
class Qwen4DcuModelConfig:
    """Validated architectural constants for Qwen4-35B-A3B (`qwen4_moe`) on BW1000."""

    model_type: str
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
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    split_ngram_parts: int
    eos_token_id: int
    max_position_embeddings: int

    @property
    def use_sigmoid_gate(self) -> bool:
        return self.output_gate_type == "sigmoid"

    @property
    def ple_layer_idx(self) -> int:
        return (self.ple_layer_ids[0] - 1) if self.ple_layer_ids else -1

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen4DcuModelConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc: dict[str, Any] = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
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
        return cls(
            model_type=str(raw.get("model_type") or tc.get("model_type") or "qwen4_moe"),
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=num_layers,
            layer_types=layer_types,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc.get("head_dim", 256)),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")).lower(),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            ple_layer_ids=tuple(int(x) for x in tc.get("ple_layer_ids", [])),
            ple_embed_dim=int(tc.get("ple_embed_dim", tc["hidden_size"])),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            split_ngram_parts=int(tc.get("split_ngram_parts", 128)),
            eos_token_id=eos_id,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )


@dataclass
class _HcWeights:
    hc_norm_w: torch.Tensor  # [8192] bf16
    w_down_inj: torch.Tensor  # [260, 8192] or [256, 8192] bf16
    w_down_inj_t: torch.Tensor  # [8192, 260/256] bf16 (NN layout for large prefill)
    w_up: torch.Tensor  # [8192, 256] bf16
    w_up_t: torch.Tensor  # [256, 8192] bf16 (NN layout for M > 1)
    has_inject: bool


@dataclass
class _PleWeights:
    layer_idx: int
    ngram_shard: torch.Tensor  # [local_rows, 128] bf16 (HBM-resident)
    row_start: int
    row_end: int
    layer_multipliers: torch.Tensor  # [3] int64
    head_vocab_sizes: torch.Tensor  # [16] int64
    head_offsets: torch.Tensor  # [16] int64
    w_ple_kv: torch.Tensor  # [10240, 2048] bf16
    norm_key_w: torch.Tensor  # [8192] bf16
    norm_query_w: torch.Tensor  # [8192] bf16
    norm_conv_w: torch.Tensor  # [8192] bf16
    conv_w: torch.Tensor  # [8192, 4] bf16


@dataclass
class _MoeWeights:
    w_router_shared_gu: torch.Tensor  # [264 + 2*inter_local, 2048] bf16
    w_router_shared_gu_t: torch.Tensor  # [2048, 264 + 2*inter_local] bf16 (NN layout for M >= 64)
    w_shared_down: torch.Tensor  # [2048, inter_local] bf16
    w_experts_gate_up: torch.Tensor  # [256, 2*inter_local, 2048] bf16 (gate first)
    w_experts_down: torch.Tensor  # [256, 2048, inter_local] bf16


@dataclass
class _LinearLayerWeights:
    layer_idx: int
    state_idx: int
    attn_hc: _HcWeights
    mlp_hc: _HcWeights
    w_qkvzba: torch.Tensor
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    gated_norm_w: torch.Tensor
    w_out_proj: torch.Tensor
    moe: _MoeWeights


@dataclass
class _QsaLayerWeights:
    layer_idx: int
    kv_idx: int
    attn_hc: _HcWeights
    mlp_hc: _HcWeights
    w_qkv_idx: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    idx_q_norm_w: torch.Tensor
    idx_k_norm_w: torch.Tensor
    w_o_proj: torch.Tensor
    moe: _MoeWeights


@dataclass
class _LaunchedQwen4DcuStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_speculative: bool = False
    token_ids_np: np.ndarray | None = None
    positions_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    query_start_np: np.ndarray | None = None
    sample_rows_np: np.ndarray | None = None
    restored_seq_indices: frozenset[int] = frozenset()


def _build_half_rope_cos_sin(
    rotary_dim: int,
    max_pos: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / float(half))
    )
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs).contiguous(), torch.sin(freqs).contiguous()


class _SafetensorSliceReader:
    """Lazy safetensors reader supporting sharded and single-file Qwen4 checkpoints."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            raw_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No .safetensors checkpoint found under {model_dir}")
            with safe_open(str(single), framework="pt", device="cpu") as h:
                raw_map = {k: "model.safetensors" for k in h.keys()}
        self.weight_map: dict[str, str] = raw_map
        self.prefix: str = (
            "model.language_model."
            if "model.language_model.embed_tokens.weight" in raw_map
            else "model."
        )
        self._handles: dict[str, Any] = {}

    def get_slice(self, key: str) -> Any:
        shard_name = self.weight_map[key]
        handle = self._handles.get(shard_name)
        if handle is None:
            handle = safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
            self._handles[shard_name] = handle
        return handle.get_slice(key)

    def close(self) -> None:
        self._handles.clear()


class Qwen4DcuStepRunner:
    """Explicit TP=1/2/4/8 BF16 Hygon DCU BW1000 (`gfx936`) runner for Qwen4-35B-A3B."""

    backend_name: str = "dcu"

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
        runtime_config: WorkerRuntimeConfig,
    ) -> None:
        del allreduce_name, allreduce_blocks, allreduce_threads
        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.geometry = bridge.superblock.geometry
        self.world_size = int(self.geometry.world_size)
        self.is_result_rank = self.rank == 0
        self.runtime_config = runtime_config
        self.num_recurrent_checkpoints = max(
            0, int(getattr(runtime_config, "num_recurrent_checkpoints", 0))
        )
        self.spec_method = str(getattr(runtime_config, "spec_method", "none")).strip().lower()
        if self.spec_method not in ("none", "mtp"):
            raise RuntimeError(
                f"Speculative decoding (spec_method={runtime_config.spec_method!r}) is not "
                "supported on Qwen4DcuStepRunner (supported: 'none', 'mtp')"
            )
        self.num_spec_tokens = (
            int(getattr(runtime_config, "num_spec_tokens", 0)) if self.spec_method == "mtp" else 0
        )
        if self.spec_method == "mtp" and not (1 <= self.num_spec_tokens <= 3):
            raise RuntimeError(
                f"Qwen4DcuStepRunner MTP requires num_spec_tokens in 1..=3, got {self.num_spec_tokens}"
            )
        self.max_spec_batch_size = int(getattr(runtime_config, "max_spec_batch_size", 0))
        self.spec_slots_per_seq = self.num_spec_tokens if self.spec_method == "mtp" else 0
        self.dcu_config: DcuRuntimeConfig = runtime_config.dcu
        self.cfg = Qwen4DcuModelConfig.from_model_dir(self.model_dir)
        self._closed = False

        if self.world_size not in (1, 2, 4, 8):
            raise ValueError(f"Qwen4DcuStepRunner requires world_size in (1, 2, 4, 8), got {self.world_size}")
        if int(self.geometry.page_block_tokens) != 16:
            raise ValueError(
                f"Qwen4DcuStepRunner requires page_block_tokens=16, got {self.geometry.page_block_tokens}"
            )
        if (
            self.cfg.hidden_size != 2048
            or self.cfg.hc_count != 4
            or self.cfg.hc_lowrank != 256
            or self.cfg.num_attention_heads != 16
            or self.cfg.num_key_value_heads != 2
            or self.cfg.head_dim != 256
            or self.cfg.num_experts != 256
            or self.cfg.num_experts_per_tok != 8
            or self.cfg.moe_intermediate_size != 512
            or self.cfg.vocab_size % self.world_size != 0
        ):
            raise ValueError(f"Unsupported Qwen4 DCU shape profile: {self.cfg}")

        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)
        self._lib = get_dcu_kernel_library(self.dcu_config.gfx_arch)
        if self._lib is None:
            raise RuntimeError(
                f"Failed to load DTK HIP kernel library for {self.dcu_config.gfx_arch}"
            )

        self.tp_group: dist.ProcessGroup | None = None
        if self.world_size > 1:
            os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl",
                    init_method=f"file://{dist_init_file}",
                    rank=self.rank,
                    world_size=self.world_size,
                    timeout=timedelta(seconds=600),
                )
            self.tp_group = dist.group.WORLD

        self.collectives = HswP2pAllReduce(
            rank=self.rank,
            world_size=self.world_size,
            dcu_config=self.dcu_config,
            tp_group=self.tp_group,
        )

        # Sharded dimensions
        self.n_q_local = self.cfg.num_attention_heads // self.world_size
        self.n_kv_local = max(1, self.cfg.num_key_value_heads // self.world_size)
        self.qkv_idx_cols = self.n_q_local * 512 + self.n_kv_local * 512 + 640
        self.q_attn_cols = self.n_q_local * 256
        self.idx_k_offset = self.n_q_local * 512 + self.n_kv_local * 512 + 512

        self.n_k_local = self.cfg.linear_num_key_heads // self.world_size
        self.n_v_local = self.cfg.linear_num_value_heads // self.world_size
        self.gdn_q_dim_local = self.n_k_local * 128
        self.gdn_v_dim_local = self.n_v_local * 128
        self.gdn_conv_dim_local = self.gdn_q_dim_local * 2 + self.gdn_v_dim_local
        self.gdn_qkvzba_cols = self.gdn_conv_dim_local + self.gdn_v_dim_local + 2 * self.n_v_local

        self.inter_local = self.cfg.moe_intermediate_size // self.world_size
        self.router_shared_cols = 264 + 2 * self.inter_local
        self.vocab_per_rank = self.cfg.vocab_size // self.world_size
        self.vocab_start = self.rank * self.vocab_per_rank
        self.rotary_dim = int(round(self.cfg.head_dim * self.cfg.partial_rotary_factor))

        self.max_seqs = int(self.geometry.max_seqs)
        self.dummy_slot = self.max_seqs
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        self.max_pages_per_seq = int(self.geometry.max_pages_per_seq)
        self.page_block_tokens = 16
        self.num_kv_pages = int(num_kv_pages)
        self.dummy_page = self.num_kv_pages
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            self.cfg.max_position_embeddings,
            self.max_pages_per_seq * self.page_block_tokens,
        )
        self.max_graph_bucket = max(
            (b for b in QWEN4_DECODE_GRAPH_BUCKETS if b <= self.max_seqs and b <= self.max_step_tokens and b <= 128),
            default=0,
        )
        self.max_sample_rows = compute_qwen4_sample_capacity(
            self.max_seqs, self.max_step_tokens, self.num_spec_tokens
        )
        (
            self.spec_scratch_seq_capacity,
            self.verify_buckets,
            self.max_spec_graph_bucket,
        ) = compute_spec_scratch_pool_plan(
            spec_method=self.spec_method,
            max_seqs=self.max_seqs,
            max_graph_bucket=self.max_graph_bucket,
            max_verify_rows=min(self.max_step_tokens, self.max_sample_rows, 128),
            num_spec_tokens=self.num_spec_tokens,
            max_spec_batch_size=self.max_spec_batch_size,
            decode_buckets=QWEN4_DECODE_GRAPH_BUCKETS,
        )
        self.num_cached_recurrent_slots = (
            self.num_recurrent_checkpoints
            + self.spec_scratch_seq_capacity * self.spec_slots_per_seq
        )

        self.cos_gpu, self.sin_gpu = _build_half_rope_cos_sin(
            self.rotary_dim, self.max_model_len + 64, self.cfg.rope_theta, self.device
        )

        self.embed_w: torch.Tensor
        self.final_hc: _HcWeights
        self.lm_head_w: torch.Tensor
        self.lm_head_w_t_contig: torch.Tensor
        self.ple: _PleWeights | None = None
        self.layers: list[_LinearLayerWeights | _QsaLayerWeights] = []
        self._load_all_weights()
        self._allocate_caches_and_workspaces()
        self.mtp_drafter: Qwen4DcuMtpDrafter | None = (
            Qwen4DcuMtpDrafter(self) if self.spec_method == "mtp" else None
        )

        self.start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)

        self._warmup_prefill_kernels()

        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.decode_graph_enabled = bool(self.dcu_config.enable_hip_graph)
        if self.decode_graph_enabled:
            self._capture_decode_graphs()

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.dcu_policy_load_result,
        )

    def _load_hc(self, reader: _SafetensorSliceReader, prefix: str, *, has_inject: bool) -> _HcWeights:
        hc_norm_w = (
            reader.get_slice(f"{prefix}hc_norm.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        w_down = reader.get_slice(f"{prefix}input_mix_weight_down.weight")[:].to(
            device=self.device, dtype=torch.bfloat16
        )
        if has_inject:
            w_inj = reader.get_slice(f"{prefix}block_inject_weight.weight")[:].to(
                device=self.device, dtype=torch.bfloat16
            )
            w_down_inj = torch.cat([w_down, w_inj], dim=0).contiguous()
        else:
            w_down_inj = w_down.contiguous()
        w_up = (
            reader.get_slice(f"{prefix}input_mix_weight_up.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        return _HcWeights(
            hc_norm_w=hc_norm_w,
            w_down_inj=w_down_inj,
            w_down_inj_t=w_down_inj.t().contiguous(),
            w_up=w_up,
            w_up_t=w_up.t().contiguous(),
            has_inject=has_inject,
        )

    def _load_moe(self, reader: _SafetensorSliceReader, mlp_prefix: str) -> _MoeWeights:
        il = self.inter_local
        c0 = self.rank * il
        c1 = (self.rank + 1) * il

        router_w = reader.get_slice(f"{mlp_prefix}gate.weight")[:].to(
            device=self.device, dtype=torch.bfloat16
        )
        sh_gate_w = reader.get_slice(f"{mlp_prefix}shared_expert_gate.weight")[:].to(
            device=self.device, dtype=torch.bfloat16
        )
        sh_gate_pad = torch.zeros((8, 2048), dtype=torch.bfloat16, device=self.device)
        sh_gate_pad[0:1].copy_(sh_gate_w)
        sh_gp = reader.get_slice(f"{mlp_prefix}shared_expert.gate_proj.weight")[c0:c1, :].to(
            device=self.device, dtype=torch.bfloat16
        )
        sh_up = reader.get_slice(f"{mlp_prefix}shared_expert.up_proj.weight")[c0:c1, :].to(
            device=self.device, dtype=torch.bfloat16
        )
        w_router_shared_gu = torch.cat([router_w, sh_gate_pad, sh_gp, sh_up], dim=0).contiguous()
        w_shared_down = (
            reader.get_slice(f"{mlp_prefix}shared_expert.down_proj.weight")[:, c0:c1]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )

        # Store expert weights gate-first: [256, 2*inter_local, 2048] (`[0:il]=gate`, `[il:2*il]=up`).
        gu_key = f"{mlp_prefix}experts.gate_up_proj"
        if gu_key in reader.weight_map:
            gu_sl = reader.get_slice(gu_key)
            eg = gu_sl[:, c0:c1, :].to(device=self.device, dtype=torch.bfloat16)
            eu = gu_sl[:, 512 + c0 : 512 + c1, :].to(device=self.device, dtype=torch.bfloat16)
            w_experts_gate_up = torch.cat([eg, eu], dim=1).contiguous()
            del eg, eu
            w_experts_down = (
                reader.get_slice(f"{mlp_prefix}experts.down_proj")[:, :, c0:c1]
                .to(device=self.device, dtype=torch.bfloat16)
                .contiguous()
            )
        else:
            w_experts_gate_up = torch.empty(
                (256, 2 * il, 2048), dtype=torch.bfloat16, device=self.device
            )
            w_experts_down = torch.empty(
                (256, 2048, il), dtype=torch.bfloat16, device=self.device
            )
            for e_idx in range(256):
                ep = f"{mlp_prefix}experts.{e_idx}."
                w_experts_gate_up[e_idx, :il].copy_(
                    reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :].to(
                        device=self.device, dtype=torch.bfloat16
                    )
                )
                w_experts_gate_up[e_idx, il:].copy_(
                    reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :].to(
                        device=self.device, dtype=torch.bfloat16
                    )
                )
                w_experts_down[e_idx].copy_(
                    reader.get_slice(f"{ep}down_proj.weight")[:, c0:c1].to(
                        device=self.device, dtype=torch.bfloat16
                    )
                )

        return _MoeWeights(
            w_router_shared_gu=w_router_shared_gu,
            w_router_shared_gu_t=w_router_shared_gu.t().contiguous(),
            w_shared_down=w_shared_down,
            w_experts_gate_up=w_experts_gate_up,
            w_experts_down=w_experts_down,
        )

    def _load_ple(self, reader: _SafetensorSliceReader, ple_prefix: str, layer_idx: int) -> _PleWeights:
        total_shards = self.cfg.split_ngram_parts
        if total_shards % self.world_size != 0:
            raise ValueError(
                f"split_ngram_parts={total_shards} not divisible by world_size={self.world_size}"
            )
        per_rank = total_shards // self.world_size
        start_shard = self.rank * per_rank
        end_shard = (self.rank + 1) * per_rank

        row_start = 0
        for s_idx in range(start_shard):
            s_key = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            row_start += int(reader.get_slice(s_key).get_shape()[0])

        shard_rows: list[int] = []
        for s_idx in range(start_shard, end_shard):
            s_key = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            shard_rows.append(int(reader.get_slice(s_key).get_shape()[0]))
        total_local_rows = sum(shard_rows)
        ngram_shard = torch.empty((total_local_rows, 128), dtype=torch.bfloat16, device=self.device)

        scale_key = f"{ple_prefix}ple_embedding.ngram_embedding.weight_scale"
        ple_scale_gpu: torch.Tensor | None = None
        if scale_key in reader.weight_map:
            ple_scale_gpu = (
                reader.get_slice(scale_key)[:]
                .to(device=self.device, dtype=torch.float32)
                .reshape(1)
            )
        cursor = 0
        for off_i, s_idx in enumerate(range(start_shard, end_shard)):
            s_key = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            n_rows = shard_rows[off_i]
            chunk = reader.get_slice(s_key)[:].to(device=self.device)
            if ple_scale_gpu is not None:
                chunk = (chunk.to(dtype=torch.float32) * ple_scale_gpu).to(dtype=torch.bfloat16)
            elif chunk.dtype != torch.bfloat16:
                chunk = chunk.to(dtype=torch.bfloat16)
            ngram_shard[cursor : cursor + n_rows].copy_(chunk)
            cursor += n_rows
        row_end = row_start + total_local_rows

        multipliers = (
            reader.get_slice(f"{ple_prefix}ple_embedding.layer_multipliers")[:]
            .reshape(-1)
            .to(device=self.device, dtype=torch.int64)
            .contiguous()
        )
        vocab_sizes = (
            reader.get_slice(f"{ple_prefix}ple_embedding.ngram_heads_vocab_sizes")[:]
            .reshape(-1)
            .to(device=self.device, dtype=torch.int64)
            .contiguous()
        )
        offsets = (
            reader.get_slice(f"{ple_prefix}ple_embedding.ngram_heads_offsets")[:]
            .reshape(-1)
            .to(device=self.device, dtype=torch.int64)
            .contiguous()
        )
        w_key = reader.get_slice(f"{ple_prefix}key_proj.weight")[:].to(
            device=self.device, dtype=torch.bfloat16
        )
        w_val = reader.get_slice(f"{ple_prefix}value_proj.weight")[:].to(
            device=self.device, dtype=torch.bfloat16
        )
        w_ple_kv = torch.cat([w_key, w_val], dim=0).contiguous()
        del w_key, w_val

        norm_key_w = (
            reader.get_slice(f"{ple_prefix}norm_key.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        norm_query_w = (
            reader.get_slice(f"{ple_prefix}norm_query.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        norm_conv_w = (
            reader.get_slice(f"{ple_prefix}norm_conv.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        conv_w = (
            reader.get_slice(f"{ple_prefix}conv1d.weight")[:]
            .squeeze(1)
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        return _PleWeights(
            layer_idx=layer_idx,
            ngram_shard=ngram_shard,
            row_start=row_start,
            row_end=row_end,
            layer_multipliers=multipliers,
            head_vocab_sizes=vocab_sizes,
            head_offsets=offsets,
            w_ple_kv=w_ple_kv,
            norm_key_w=norm_key_w,
            norm_query_w=norm_query_w,
            norm_conv_w=norm_conv_w,
            conv_w=conv_w,
        )

    def _open_weight_reader(self) -> _SafetensorSliceReader:
        return _SafetensorSliceReader(self.model_dir)

    def _load_qsa_layer(
        self,
        reader: _SafetensorSliceReader,
        lp: str,
        *,
        layer_idx: int,
        kv_idx: int,
    ) -> _QsaLayerWeights:
        r = self.rank
        ws = self.world_size
        attn_hc = self._load_hc(reader, f"{lp}attn_hyper_connection.", has_inject=True)
        mlp_hc = self._load_hc(reader, f"{lp}mlp_hyper_connection.", has_inject=True)
        moe = self._load_moe(reader, f"{lp}mlp.")
        q_rows = self.n_q_local * 512
        qp = reader.get_slice(f"{lp}self_attn.q_proj.weight")[
            r * q_rows : (r + 1) * q_rows, :
        ].to(self.device, dtype=torch.bfloat16)
        if ws == 1:
            kp = reader.get_slice(f"{lp}self_attn.k_proj.weight")[0:512, :].to(
                self.device, dtype=torch.bfloat16
            )
            vp = reader.get_slice(f"{lp}self_attn.v_proj.weight")[0:512, :].to(
                self.device, dtype=torch.bfloat16
            )
        else:
            kv_head = r // max(1, ws // 2)
            kp = reader.get_slice(f"{lp}self_attn.k_proj.weight")[
                kv_head * 256 : (kv_head + 1) * 256, :
            ].to(self.device, dtype=torch.bfloat16)
            vp = reader.get_slice(f"{lp}self_attn.v_proj.weight")[
                kv_head * 256 : (kv_head + 1) * 256, :
            ].to(self.device, dtype=torch.bfloat16)
        idx_qk = reader.get_slice(f"{lp}self_attn.indexer.index_qk_proj.weight")[:].to(
            self.device, dtype=torch.bfloat16
        )
        w_qkv_idx = torch.cat([qp, kp, vp, idx_qk], dim=0).contiguous()
        q_norm_w = (
            reader.get_slice(f"{lp}self_attn.q_norm.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        k_norm_w = (
            reader.get_slice(f"{lp}self_attn.k_norm.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        idx_q_norm_w = (
            reader.get_slice(f"{lp}self_attn.indexer.q_layernorm.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        idx_k_norm_w = (
            reader.get_slice(f"{lp}self_attn.indexer.k_layernorm.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        o_cols = self.n_q_local * 256
        w_o_proj = (
            reader.get_slice(f"{lp}self_attn.o_proj.weight")[:, r * o_cols : (r + 1) * o_cols]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        return _QsaLayerWeights(
            layer_idx=layer_idx,
            kv_idx=kv_idx,
            attn_hc=attn_hc,
            mlp_hc=mlp_hc,
            w_qkv_idx=w_qkv_idx,
            q_norm_w=q_norm_w,
            k_norm_w=k_norm_w,
            idx_q_norm_w=idx_q_norm_w,
            idx_k_norm_w=idx_k_norm_w,
            w_o_proj=w_o_proj,
            moe=moe,
        )

    def _load_all_weights(self) -> None:
        r = self.rank
        reader = _SafetensorSliceReader(self.model_dir)
        pfx = reader.prefix

        self.embed_w = (
            reader.get_slice(f"{pfx}embed_tokens.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        self.final_hc = self._load_hc(reader, f"{pfx}hyper_connection_mixer.", has_inject=False)
        lm_key = "lm_head.weight" if "lm_head.weight" in reader.weight_map else f"{pfx}lm_head.weight"
        self.lm_head_w = (
            reader.get_slice(lm_key)[r * self.vocab_per_rank : (r + 1) * self.vocab_per_rank, :]
            .to(device=self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        # Hardware invariant (BW1000_H DTK rocBLAS): contiguous NN [2048, vocab_per_rank] avoids
        # the 20x NT regression on tall-skinny lm_head at M >= 2 (132.6 us vs 2,660.2 us at M=64).
        self.lm_head_w_t_contig = self.lm_head_w.t().contiguous()

        lin_idx = 0
        kv_idx = 0
        ple_target = self.cfg.ple_layer_idx
        for layer_i in range(self.cfg.num_hidden_layers):
            lp = f"{pfx}layers.{layer_i}."
            if layer_i == ple_target:
                self.ple = self._load_ple(reader, f"{lp}ple.", layer_i)

            attn_hc = self._load_hc(reader, f"{lp}attn_hyper_connection.", has_inject=True)
            mlp_hc = self._load_hc(reader, f"{lp}mlp_hyper_connection.", has_inject=True)
            moe = self._load_moe(reader, f"{lp}mlp.")

            if self.cfg.layer_types[layer_i] == "linear_attention":
                qd = self.gdn_q_dim_local
                vd = self.gdn_v_dim_local
                nv = self.n_v_local
                qkv_sl = reader.get_slice(f"{lp}linear_attn.in_proj_qkv.weight")
                z_sl = reader.get_slice(f"{lp}linear_attn.in_proj_z.weight")
                b_sl = reader.get_slice(f"{lp}linear_attn.in_proj_b.weight")
                a_sl = reader.get_slice(f"{lp}linear_attn.in_proj_a.weight")
                cw_sl = reader.get_slice(f"{lp}linear_attn.conv1d.weight")

                lq = qkv_sl[r * qd : (r + 1) * qd, :].to(self.device, dtype=torch.bfloat16)
                lk = qkv_sl[2048 + r * qd : 2048 + (r + 1) * qd, :].to(
                    self.device, dtype=torch.bfloat16
                )
                lv = qkv_sl[4096 + r * vd : 4096 + (r + 1) * vd, :].to(
                    self.device, dtype=torch.bfloat16
                )
                lz = z_sl[r * vd : (r + 1) * vd, :].to(self.device, dtype=torch.bfloat16)
                lb = b_sl[r * nv : (r + 1) * nv, :].to(self.device, dtype=torch.bfloat16)
                la = a_sl[r * nv : (r + 1) * nv, :].to(self.device, dtype=torch.bfloat16)
                w_qkvzba = torch.cat([lq, lk, lv, lz, lb, la], dim=0).contiguous()

                cq = cw_sl[r * qd : (r + 1) * qd, 0, :].to(self.device, dtype=torch.bfloat16)
                ck = cw_sl[2048 + r * qd : 2048 + (r + 1) * qd, 0, :].to(
                    self.device, dtype=torch.bfloat16
                )
                cv = cw_sl[4096 + r * vd : 4096 + (r + 1) * vd, 0, :].to(
                    self.device, dtype=torch.bfloat16
                )
                conv_w = torch.cat([cq, ck, cv], dim=0).contiguous()
                a_log = (
                    reader.get_slice(f"{lp}linear_attn.A_log")[r * nv : (r + 1) * nv]
                    .to(self.device, dtype=torch.float32)
                    .contiguous()
                )
                dt_bias = (
                    reader.get_slice(f"{lp}linear_attn.dt_bias")[r * nv : (r + 1) * nv]
                    .to(self.device, dtype=torch.float32)
                    .contiguous()
                )
                gated_norm_w = (
                    reader.get_slice(f"{lp}linear_attn.norm.weight")[:]
                    .to(self.device, dtype=torch.bfloat16)
                    .contiguous()
                )
                w_out = (
                    reader.get_slice(f"{lp}linear_attn.out_proj.weight")[:, r * vd : (r + 1) * vd]
                    .to(self.device, dtype=torch.bfloat16)
                    .contiguous()
                )
                self.layers.append(
                    _LinearLayerWeights(
                        layer_idx=layer_i,
                        state_idx=lin_idx,
                        attn_hc=attn_hc,
                        mlp_hc=mlp_hc,
                        w_qkvzba=w_qkvzba,
                        conv_w=conv_w,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        gated_norm_w=gated_norm_w,
                        w_out_proj=w_out,
                        moe=moe,
                    )
                )
                lin_idx += 1
            else:
                self.layers.append(
                    self._load_qsa_layer(reader, lp, layer_idx=layer_i, kv_idx=kv_idx)
                )
                kv_idx += 1

        reader.close()
        self.num_linear_layers = lin_idx
        self.num_qsa_layers = kv_idx
        torch.cuda.synchronize(self.device)

    def _allocate_caches_and_workspaces(self) -> None:
        dev = self.device
        total_slots = self.max_seqs + 1
        mt = self.max_step_tokens
        ms = self.max_seqs
        n_lin = max(1, self.num_linear_layers)
        n_qsa = max(1, self.num_qsa_layers)

        # Persistent recurrent & KV caches (+1 dummy slot / +1 dummy page for padded HIP Graph rows)
        self.conv_states = torch.zeros(
            (n_lin, total_slots, self.gdn_conv_dim_local, 3), dtype=torch.bfloat16, device=dev
        )
        self.ssm_states = torch.zeros(
            (n_lin, total_slots, self.n_v_local, 128, 128), dtype=torch.float32, device=dev
        )
        self.ple_tok_hist = torch.full(
            (total_slots, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )
        self.ple_conv_state = torch.zeros((total_slots, 8192, 9), dtype=torch.bfloat16, device=dev)
        self.idx_k_tails = torch.zeros((n_qsa, total_slots, 3, 128), dtype=torch.bfloat16, device=dev)
        self.k_caches = torch.zeros(
            (n_qsa, self.num_kv_pages + 1, 16, self.n_kv_local, 256), dtype=torch.bfloat16, device=dev
        )
        self.v_caches = torch.zeros(
            (n_qsa, self.num_kv_pages + 1, 16, self.n_kv_local, 256), dtype=torch.bfloat16, device=dev
        )
        self.idx_k_comp_caches = torch.zeros(
            (n_qsa, self.num_kv_pages + 1, 4, 128), dtype=torch.bfloat16, device=dev
        )

        # Unified recurrent checkpoint & speculative rollback pool (APC + MTP)
        if self.num_cached_recurrent_slots > 0:
            n_ckpt = self.num_cached_recurrent_slots
            self.cached_conv_states: torch.Tensor | None = torch.zeros(
                (n_lin, n_ckpt, self.gdn_conv_dim_local, 3), dtype=torch.bfloat16, device=dev
            )
            self.cached_ssm_states: torch.Tensor | None = torch.zeros(
                (n_lin, n_ckpt, self.n_v_local, 128, 128), dtype=torch.float32, device=dev
            )
            self.cached_ple_tok_hist: torch.Tensor | None = torch.full(
                (n_ckpt, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
            )
            self.cached_ple_conv_state: torch.Tensor | None = torch.zeros(
                (n_ckpt, 8192, 9), dtype=torch.bfloat16, device=dev
            )
            self.cached_idx_k_tails: torch.Tensor | None = torch.zeros(
                (n_qsa, n_ckpt, 3, 128), dtype=torch.bfloat16, device=dev
            )
            self.save_slot_ids_cpu: torch.Tensor | None = torch.full(
                (2, mt), -1, dtype=torch.int32, pin_memory=True
            )
            self.save_slot_ids_gpu: torch.Tensor | None = torch.full(
                (mt,), -1, dtype=torch.int32, device=dev
            )
        else:
            self.cached_conv_states = None
            self.cached_ssm_states = None
            self.cached_ple_tok_hist = None
            self.cached_ple_conv_state = None
            self.cached_idx_k_tails = None
            self.save_slot_ids_cpu = None
            self.save_slot_ids_gpu = None

        # Step metadata staging (pinned CPU + persistent GPU)
        self.token_ids_cpu = torch.zeros((mt,), dtype=torch.int64, pin_memory=True)
        self.token_ids_gpu = torch.zeros((mt,), dtype=torch.int64, device=dev)
        self.positions_cpu = torch.zeros((mt,), dtype=torch.int32, pin_memory=True)
        self.positions_gpu = torch.zeros((mt,), dtype=torch.int32, device=dev)
        self.vis_lens_cpu = torch.zeros((mt,), dtype=torch.int32, pin_memory=True)
        self.vis_lens_gpu = torch.zeros((mt,), dtype=torch.int32, device=dev)
        self.req_slots_cpu = torch.full((mt,), self.dummy_slot, dtype=torch.int32, pin_memory=True)
        self.req_slots_gpu = torch.full((mt,), self.dummy_slot, dtype=torch.int32, device=dev)
        self.query_start_loc_cpu = torch.zeros((ms + 1,), dtype=torch.int32, pin_memory=True)
        self.query_start_loc_gpu = torch.zeros((ms + 1,), dtype=torch.int32, device=dev)
        self.page_table_cpu = torch.full(
            (total_slots, self.max_pages_per_seq), self.dummy_page, dtype=torch.int32, pin_memory=True
        )
        self.page_table_gpu = torch.full(
            (total_slots, self.max_pages_per_seq), self.dummy_page, dtype=torch.int32, device=dev
        )
        self.prefill_seq_slots_cpu = torch.zeros((ms,), dtype=torch.int64, pin_memory=True)
        self.prefill_seq_slots_gpu = torch.zeros((ms,), dtype=torch.int64, device=dev)
        self.sample_rows_cpu = torch.zeros((self.max_sample_rows,), dtype=torch.int64, pin_memory=True)
        self.sample_rows_gpu = torch.zeros((self.max_sample_rows,), dtype=torch.int64, device=dev)
        self.slots_cpu = torch.zeros((self.max_sample_rows,), dtype=torch.int64, pin_memory=True)
        self.slots_gpu = torch.zeros((self.max_sample_rows,), dtype=torch.int64, device=dev)
        self.slot_last_tok_gpu = torch.zeros((total_slots,), dtype=torch.int64, device=dev)

        # 4-stream HC + PLE scratch
        self.embed_buf = torch.empty((mt, 2048), dtype=torch.bfloat16, device=dev)
        self.hyper_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)
        self.h_norm_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)
        self.hc_down_inj_buf = torch.empty((mt, 260), dtype=torch.bfloat16, device=dev)
        self.hc_low_buf = torch.empty((mt, 256), dtype=torch.bfloat16, device=dev)
        self.hc_up_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)
        self.hc_inj_buf = torch.empty((mt, 4), dtype=torch.bfloat16, device=dev)
        self.mixed_buf = torch.empty((mt, 2048), dtype=torch.bfloat16, device=dev)
        self.proj_local_buf = torch.empty((mt, 2048), dtype=torch.bfloat16, device=dev)
        self.reduced_buf = torch.empty((mt, 2048), dtype=torch.bfloat16, device=dev)

        self.ple_mix_buf = torch.empty((mt, 2), dtype=torch.int64, device=dev)
        self.ple_kv_buf = torch.empty((mt, 10240), dtype=torch.bfloat16, device=dev)
        self.ple_kn_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)
        self.ple_qn_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)
        self.ple_gv_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)
        self.ple_gvn_buf = torch.empty((mt, 8192), dtype=torch.bfloat16, device=dev)

        # GDN scratch (+ WY chunkwise prefill buffers, distinct k2 buffer per DG-BW1000-BMM-ALIASED-SELF-TRANSPOSE-01)
        self.qkvzba_buf = torch.empty((mt, self.gdn_qkvzba_cols), dtype=torch.bfloat16, device=dev)
        self.qkv_conv_buf = torch.empty((mt, self.gdn_conv_dim_local), dtype=torch.bfloat16, device=dev)
        self.gdn_raw_out_buf = torch.empty((mt, self.gdn_v_dim_local), dtype=torch.float32, device=dev)
        self.lin_normed_buf = torch.empty((mt, self.gdn_v_dim_local), dtype=torch.bfloat16, device=dev)

        max_wy_chunks = max(1, (mt + 63) // 64) * self.n_v_local
        self.wy_q_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_k_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_k2_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_rhs_buf = torch.empty((max_wy_chunks, 64, 256), dtype=torch.bfloat16, device=dev)
        self.wy_q_sc_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_k_sc_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_beta_buf = torch.empty((max_wy_chunks, 64), dtype=torch.float32, device=dev)
        self.wy_gcum_buf = torch.empty((max_wy_chunks, 64), dtype=torch.float32, device=dev)
        self.wy_gdec_buf = torch.empty((max_wy_chunks,), dtype=torch.float32, device=dev)
        self.wy_kk_buf = torch.empty((max_wy_chunks, 64, 64), dtype=torch.bfloat16, device=dev)
        self.wy_qk_buf = torch.empty((max_wy_chunks, 64, 64), dtype=torch.bfloat16, device=dev)
        self.wy_t_buf = torch.empty((max_wy_chunks, 64, 64), dtype=torch.bfloat16, device=dev)
        self.wy_uw_buf = torch.empty((max_wy_chunks, 64, 256), dtype=torch.bfloat16, device=dev)
        self.wy_o_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)

        # QSA scratch
        max_blocks_per_seq = max(1, self.max_pages_per_seq * 4)
        self.qkv_idx_buf = torch.empty((mt, self.qkv_idx_cols), dtype=torch.bfloat16, device=dev)
        self.q_attn_buf = torch.empty((mt, self.q_attn_cols), dtype=torch.bfloat16, device=dev)
        self.gate_attn_buf = torch.empty((mt, self.q_attn_cols), dtype=torch.bfloat16, device=dev)
        self.idx_q_buf = torch.empty((mt, 512), dtype=torch.bfloat16, device=dev)
        self.attn_out_buf = torch.empty((mt, self.q_attn_cols), dtype=torch.bfloat16, device=dev)
        self.k_contig_buf = torch.empty((mt, self.n_kv_local, 256), dtype=torch.bfloat16, device=dev)
        self.v_contig_buf = torch.empty((mt, self.n_kv_local, 256), dtype=torch.bfloat16, device=dev)
        self.qsa_scores_buf = torch.empty((mt, max_blocks_per_seq), dtype=torch.float32, device=dev)
        self.qsa_top512_buf = torch.empty((mt, 512), dtype=torch.int32, device=dev)
        self.qsa_max_splits = 32
        self.qsa_partial_capacity = max(mt * self.qsa_max_splits, 4 * 64)
        self.qsa_partial_m = torch.empty(
            (self.qsa_partial_capacity, self.n_q_local), dtype=torch.float32, device=dev
        )
        self.qsa_partial_l = torch.empty(
            (self.qsa_partial_capacity, self.n_q_local), dtype=torch.float32, device=dev
        )
        self.qsa_partial_o = torch.empty(
            (self.qsa_partial_capacity, self.n_q_local, 256), dtype=torch.float32, device=dev
        )

        # MoE scratch:
        # - M <= 16 (`inter_local % 64 == 0`, else M <= 4): Wave64 uint4 8-lane sub-wave decode GEMV (`moe_decode_bf16`)
        # - 16 < M <= 128 (`inter_local % 64 == 0`): software-pipelined 128B-coalesced gfx936 MMAC ragged MoE (`moe_tiled_bf16`)
        # - M > 128 (prefill): native `torch._grouped_mm` (PyTorch 2.11 / DTK 26.10, zero overflow)
        # - Fallback: 3D strided `torch.bmm` + overflow fallback
        self._has_grouped_mm = hasattr(torch, "_grouped_mm")
        self.router_shared_buf = torch.empty(
            (mt, self.router_shared_cols), dtype=torch.bfloat16, device=dev
        )
        self.topk_ids_buf = torch.empty((mt * 8,), dtype=torch.int32, device=dev)
        self.topk_weights_buf = torch.empty((mt * 8,), dtype=torch.bfloat16, device=dev)
        self.shared_gate_scale_buf = torch.empty((mt,), dtype=torch.float32, device=dev)
        self.shared_inter_buf = torch.empty((mt, self.inter_local), dtype=torch.bfloat16, device=dev)
        self.shared_out_buf = torch.empty((mt, 2048), dtype=torch.bfloat16, device=dev)
        self.moe_inter_buf = torch.empty((mt * 8, self.inter_local), dtype=torch.bfloat16, device=dev)
        self.pair_out_buf = torch.empty((mt * 8, 2048), dtype=torch.bfloat16, device=dev)
        self.moe_out_buf = torch.empty((mt, 2048), dtype=torch.bfloat16, device=dev)
        max_mmac_tiles = 256 + ((max(mt, 128) * 8 + 15) // 16)
        self.moe_sorted_pairs_buf = torch.empty((max_mmac_tiles * 16,), dtype=torch.int32, device=dev)
        self.moe_expert_ids_buf = torch.empty((max_mmac_tiles,), dtype=torch.int32, device=dev)
        self.moe_num_tiles_buf = torch.zeros((1,), dtype=torch.int32, device=dev)

        self.max_bmm_cap = min(256, max(36, ((mt * 8 + 255) // 256) * 2))
        max_bmm_slots = max(256 * self.max_bmm_cap, mt * 8)
        self.bmm_pair_slot_buf = torch.empty((mt * 8,), dtype=torch.int32, device=dev)
        self.moe_expert_offs_buf = torch.empty((256,), dtype=torch.int32, device=dev)
        self.bmm_overflow_pairs_buf = torch.empty((mt * 8,), dtype=torch.int32, device=dev)
        self.bmm_overflow_count_buf = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.bmm_x_pad_flat = torch.empty((max_bmm_slots, 2048), dtype=torch.bfloat16, device=dev)
        self.bmm_gu_pad_flat = torch.empty(
            (max_bmm_slots, 2 * self.inter_local), dtype=torch.bfloat16, device=dev
        )
        self.bmm_inter_pad_flat = torch.empty(
            (max_bmm_slots, self.inter_local), dtype=torch.bfloat16, device=dev
        )
        self.bmm_dn_pad_flat = torch.empty((max_bmm_slots, 2048), dtype=torch.bfloat16, device=dev)

        # Logits + Top-2 argmax + stochastic sampling buffers
        sc = self.max_sample_rows
        self.local_logits_buf = torch.empty(
            (sc, self.vocab_per_rank), dtype=torch.bfloat16, device=dev
        )
        self.top2_s1_v1 = torch.empty((sc, 64), dtype=torch.float32, device=dev)
        self.top2_s1_i1 = torch.empty((sc, 64), dtype=torch.int32, device=dev)
        self.top2_s1_v2 = torch.empty((sc, 64), dtype=torch.float32, device=dev)
        self.top2_s1_i2 = torch.empty((sc, 64), dtype=torch.int32, device=dev)
        self.top2_s1_m = torch.empty((sc, 64), dtype=torch.float32, device=dev)
        self.top2_s1_l = torch.empty((sc, 64), dtype=torch.float32, device=dev)
        self.top2_local_stats_gpu = torch.empty((sc, 6), dtype=torch.uint32, device=dev)

        self.out_tokens_gpu = torch.zeros((sc, 2), dtype=torch.int32, device=dev)
        self.out_logprobs_gpu = torch.zeros((sc, 2), dtype=torch.int32, device=dev)
        self._out_tokens_cpu = [
            torch.zeros((sc, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._out_logprobs_cpu = [
            torch.zeros((sc, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._out_tokens_np = [t.numpy() for t in self._out_tokens_cpu]
        self._out_logprobs_np = [t.numpy() for t in self._out_logprobs_cpu]

        self.samp_temps_cpu = torch.zeros((sc,), dtype=torch.float32, pin_memory=True)
        self.samp_top_p_cpu = torch.ones((sc,), dtype=torch.float32, pin_memory=True)
        self.samp_top_k_cpu = torch.zeros((sc,), dtype=torch.int32, pin_memory=True)
        self.samp_seeds_cpu = torch.zeros((sc,), dtype=torch.int64, pin_memory=True)
        self.samp_temps_gpu = torch.zeros((sc,), dtype=torch.float32, device=dev)
        self.samp_top_p_gpu = torch.ones((sc,), dtype=torch.float32, device=dev)
        self.samp_top_k_gpu = torch.zeros((sc,), dtype=torch.int32, device=dev)
        self.samp_seeds_gpu = torch.zeros((sc,), dtype=torch.int64, device=dev)
        self.samp_slots_cpu = torch.zeros((sc,), dtype=torch.int64, pin_memory=True)
        self.samp_pres_cpu = torch.zeros((sc,), dtype=torch.float32, pin_memory=True)
        self.samp_freq_cpu = torch.zeros((sc,), dtype=torch.float32, pin_memory=True)
        self.samp_reset_cpu = torch.zeros((sc,), dtype=torch.uint8, pin_memory=True)
        self.samp_slots_gpu = torch.zeros((sc,), dtype=torch.int64, device=dev)
        self.samp_pres_gpu = torch.zeros((sc,), dtype=torch.float32, device=dev)
        self.samp_freq_gpu = torch.zeros((sc,), dtype=torch.float32, device=dev)
        self.samp_reset_gpu = torch.zeros((sc,), dtype=torch.uint8, device=dev)

    def _select_qsa_num_splits(self, num_active_rows: int) -> int:
        """Select QSA decode Split-K bounded strictly by `qsa_partial_capacity`."""
        raw_splits = (
            64
            if (num_active_rows <= 2 and self.n_kv_local == 1)
            else (
                32
                if num_active_rows <= 4
                else (16 if num_active_rows <= 8 else (8 if num_active_rows <= 64 else 4))
            )
        )
        max_safe = max(1, self.qsa_partial_capacity // max(1, num_active_rows))
        return min(raw_splits, max_safe)

    def _run_hc_mix(
        self,
        h_norm: torch.Tensor,
        hc: _HcWeights,
        mixed_out: torch.Tensor,
        inj_out: torch.Tensor | None,
        rows: int,
        stream_ptr: ctypes.c_void_p,
    ) -> None:
        assert self._lib is not None
        raw = self._lib.raw
        di_cols = int(hc.w_down_inj.shape[0])
        inj_ptr = ctypes.c_void_p(int(inj_out.data_ptr())) if inj_out is not None else ctypes.c_void_p(0)
        if rows == 1:
            err = int(
                raw.xengine_dcu_qwen4_hc_mix_gemv_m1_bf16(
                    ctypes.c_void_p(int(h_norm.data_ptr())),
                    ctypes.c_void_p(int(hc.w_down_inj.data_ptr())),
                    ctypes.c_void_p(int(hc.w_up.data_ptr())),
                    ctypes.c_void_p(int(self.hc_low_buf.data_ptr())),
                    inj_ptr,
                    ctypes.c_void_p(int(mixed_out.data_ptr())),
                    di_cols,
                    1 if inj_out is not None else 0,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"hc_mix_gemv_m1 failed: hipError_t={err}")
            return
        di_slice = self.hc_down_inj_buf[:rows, :di_cols]
        if rows >= 256:
            torch.mm(h_norm, hc.w_down_inj_t, out=di_slice)
        else:
            dcu_linear_bf16(h_norm, hc.w_down_inj, dcu_config=self.dcu_config, out=di_slice)
        low_slice = self.hc_low_buf[:rows]
        err = int(
            raw.xengine_dcu_qwen4_hc_down_silu_split_bf16(
                ctypes.c_void_p(int(di_slice.data_ptr())),
                ctypes.c_void_p(int(low_slice.data_ptr())),
                inj_ptr,
                int(di_slice.stride(0)),
                rows,
                1 if inj_out is not None else 0,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"hc_down_silu_split failed: hipError_t={err}")
        up_slice = self.hc_up_buf[:rows]
        torch.mm(low_slice, hc.w_up_t, out=up_slice)
        err = int(
            raw.xengine_dcu_qwen4_hc_up_gate_mean_bf16(
                ctypes.c_void_p(int(up_slice.data_ptr())),
                ctypes.c_void_p(int(h_norm.data_ptr())),
                ctypes.c_void_p(int(mixed_out.data_ptr())),
                rows,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"hc_up_gate_mean failed: hipError_t={err}")

    def _restore_recurrent_checkpoints(
        self,
        restore_pairs: list[tuple[int, int]],
        *,
        fresh_slots: list[int] | None = None,
    ) -> None:
        """Restore GDN/Conv/PLE/QSA-tail recurrent states from APC checkpoints into live slots."""
        if restore_pairs:
            if (
                self.cached_conv_states is None
                or self.cached_ssm_states is None
                or self.cached_ple_tok_hist is None
                or self.cached_ple_conv_state is None
                or self.cached_idx_k_tails is None
            ):
                raise RuntimeError("APC checkpoint restore requested without cached recurrent pools")
            for live_slot, ckpt_slot in restore_pairs:
                if not (0 <= live_slot < self.max_seqs):
                    raise RuntimeError(
                        f"[APC-Restore-01] Invalid live_slot={live_slot} (max_seqs={self.max_seqs})"
                    )
                if not (0 <= ckpt_slot < self.num_cached_recurrent_slots):
                    raise RuntimeError(
                        f"[APC-Restore-01] Invalid ckpt_slot={ckpt_slot} "
                        f"(capacity={self.num_cached_recurrent_slots})"
                    )
            if len(restore_pairs) == 1:
                dst_s, src_c = restore_pairs[0]
                self.conv_states[:, dst_s].copy_(self.cached_conv_states[:, src_c])
                self.ssm_states[:, dst_s].copy_(self.cached_ssm_states[:, src_c])
                self.ple_tok_hist[dst_s].copy_(self.cached_ple_tok_hist[src_c])
                self.ple_conv_state[dst_s].copy_(self.cached_ple_conv_state[src_c])
                self.idx_k_tails[:, dst_s].copy_(self.cached_idx_k_tails[:, src_c])
            else:
                src_idx = torch.tensor(
                    [src_c for _, src_c in restore_pairs], dtype=torch.int64, device=self.device
                )
                dst_idx = torch.tensor(
                    [dst_s for dst_s, _ in restore_pairs], dtype=torch.int64, device=self.device
                )
                self.conv_states.index_copy_(
                    1, dst_idx, self.cached_conv_states.index_select(1, src_idx)
                )
                self.ssm_states.index_copy_(
                    1, dst_idx, self.cached_ssm_states.index_select(1, src_idx)
                )
                self.ple_tok_hist.index_copy_(
                    0, dst_idx, self.cached_ple_tok_hist.index_select(0, src_idx)
                )
                self.ple_conv_state.index_copy_(
                    0, dst_idx, self.cached_ple_conv_state.index_select(0, src_idx)
                )
                self.idx_k_tails.index_copy_(
                    1, dst_idx, self.cached_idx_k_tails.index_select(1, src_idx)
                )
        if fresh_slots:
            if len(fresh_slots) == 1:
                self.ssm_states[:, fresh_slots[0]].zero_()
            else:
                fresh_idx = torch.tensor(fresh_slots, dtype=torch.int64, device=self.device)
                self.ssm_states[:, fresh_idx].zero_()

    def _run_ple_layer(
        self,
        hyper: torch.Tensor,
        *,
        rows: int,
        num_seqs: int,
        num_active_rows: int,
        is_decode: bool,
        skip_collectives: bool,
        has_save_slots: bool = False,
        stream_ptr: ctypes.c_void_p,
    ) -> None:
        assert self._lib is not None and self.ple is not None
        raw = self._lib.raw
        ple = self.ple
        i32p = ctypes.POINTER(ctypes.c_int32)
        i64p = ctypes.POINTER(ctypes.c_int64)

        ple_dst = self.reduced_buf[:rows] if (self.world_size == 1 or skip_collectives) else self.proj_local_buf[:rows]
        tok_ptr = ctypes.cast(ctypes.c_void_p(int(self.token_ids_gpu.data_ptr())), i64p)
        pos_ptr = ctypes.cast(ctypes.c_void_p(int(self.positions_gpu.data_ptr())), i32p)
        req_ptr = ctypes.cast(ctypes.c_void_p(int(self.req_slots_gpu.data_ptr())), i32p)
        hist_ptr = ctypes.cast(ctypes.c_void_p(int(self.ple_tok_hist.data_ptr())), i64p)
        mult_ptr = ctypes.cast(ctypes.c_void_p(int(ple.layer_multipliers.data_ptr())), i64p)
        vs_ptr = ctypes.cast(ctypes.c_void_p(int(ple.head_vocab_sizes.data_ptr())), i64p)
        off_ptr = ctypes.cast(ctypes.c_void_p(int(ple.head_offsets.data_ptr())), i64p)
        mix_ptr = ctypes.cast(ctypes.c_void_p(int(self.ple_mix_buf.data_ptr())), i64p)

        if is_decode:
            err = int(
                raw.xengine_dcu_qwen4_ple_ngram_lookup_decode_bf16(
                    tok_ptr,
                    pos_ptr,
                    req_ptr,
                    hist_ptr,
                    mult_ptr,
                    vs_ptr,
                    off_ptr,
                    ctypes.c_void_p(int(ple.ngram_shard.data_ptr())),
                    mix_ptr,
                    ctypes.c_void_p(int(ple_dst.data_ptr())),
                    int(ple.row_start),
                    int(ple.row_end),
                    int(self.cfg.eos_token_id),
                    rows,
                    num_active_rows,
                    stream_ptr,
                )
            )
        else:
            qsl_ptr = ctypes.cast(ctypes.c_void_p(int(self.query_start_loc_gpu.data_ptr())), i32p)
            save_ptr = (
                ctypes.cast(ctypes.c_void_p(int(self.save_slot_ids_gpu.data_ptr())), i32p)
                if (has_save_slots and self.save_slot_ids_gpu is not None)
                else ctypes.cast(ctypes.c_void_p(0), i32p)
            )
            cached_hist_ptr = (
                ctypes.cast(ctypes.c_void_p(int(self.cached_ple_tok_hist.data_ptr())), i64p)
                if (has_save_slots and self.cached_ple_tok_hist is not None)
                else ctypes.cast(ctypes.c_void_p(0), i64p)
            )
            err = int(
                raw.xengine_dcu_qwen4_ple_ngram_lookup_varlen_bf16(
                    tok_ptr,
                    qsl_ptr,
                    pos_ptr,
                    req_ptr,
                    hist_ptr,
                    mult_ptr,
                    vs_ptr,
                    off_ptr,
                    ctypes.c_void_p(int(ple.ngram_shard.data_ptr())),
                    mix_ptr,
                    ctypes.c_void_p(int(ple_dst.data_ptr())),
                    save_ptr,
                    cached_hist_ptr,
                    int(ple.row_start),
                    int(ple.row_end),
                    int(self.cfg.eos_token_id),
                    num_seqs,
                    rows,
                    stream_ptr,
                )
            )
        if err != 0:
            raise RuntimeError(f"ple_ngram_lookup failed: hipError_t={err}")

        if self.world_size > 1 and not skip_collectives:
            ple_embed = self.collectives.all_reduce(ple_dst, out=self.reduced_buf[:rows])
        else:
            ple_embed = ple_dst

        kv = self.ple_kv_buf[:rows]
        dcu_linear_bf16(ple_embed, ple.w_ple_kv, dcu_config=self.dcu_config, out=kv)
        key = kv[:, :8192]
        val = kv[:, 8192:]
        kn = self.ple_kn_buf[:rows]
        qn = self.ple_qn_buf[:rows]
        gv = self.ple_gv_buf[:rows]
        gvn = self.ple_gvn_buf[:rows]

        # key is a strided slice `[rows, 8192]` inside `[rows, 10240]`, so copy to contiguous view.
        key_c = self.hc_up_buf[:rows]
        key_c.copy_(key)

        eps = float(self.cfg.rms_norm_eps)
        err = int(
            raw.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
                ctypes.c_void_p(int(key_c.data_ptr())),
                ctypes.c_void_p(int(ple.norm_key_w.data_ptr())),
                ctypes.c_void_p(int(kn.data_ptr())),
                rows,
                eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"ple norm_key failed: hipError_t={err}")
        err = int(
            raw.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
                ctypes.c_void_p(int(hyper.data_ptr())),
                ctypes.c_void_p(int(ple.norm_query_w.data_ptr())),
                ctypes.c_void_p(int(qn.data_ptr())),
                rows,
                eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"ple norm_query failed: hipError_t={err}")
        err = int(
            raw.xengine_dcu_qwen4_ple_signed_sqrt_gate_bf16(
                ctypes.c_void_p(int(kn.data_ptr())),
                ctypes.c_void_p(int(qn.data_ptr())),
                ctypes.c_void_p(int(val.data_ptr())),
                ctypes.c_void_p(int(gv.data_ptr())),
                int(val.stride(0)),
                rows,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"ple signed_sqrt_gate failed: hipError_t={err}")
        err = int(
            raw.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
                ctypes.c_void_p(int(gv.data_ptr())),
                ctypes.c_void_p(int(ple.norm_conv_w.data_ptr())),
                ctypes.c_void_p(int(gvn.data_ptr())),
                rows,
                eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"ple norm_conv failed: hipError_t={err}")

        if is_decode:
            err = int(
                raw.xengine_dcu_qwen4_ple_dilated_conv1d_decode_bf16(
                    ctypes.c_void_p(int(gvn.data_ptr())),
                    ctypes.c_void_p(int(gv.data_ptr())),
                    ctypes.c_void_p(int(hyper.data_ptr())),
                    ctypes.c_void_p(int(self.ple_conv_state.data_ptr())),
                    ctypes.c_void_p(int(ple.conv_w.data_ptr())),
                    pos_ptr,
                    req_ptr,
                    num_active_rows,
                    stream_ptr,
                )
            )
        else:
            qsl_ptr = ctypes.cast(ctypes.c_void_p(int(self.query_start_loc_gpu.data_ptr())), i32p)
            save_ptr = (
                ctypes.cast(ctypes.c_void_p(int(self.save_slot_ids_gpu.data_ptr())), i32p)
                if (has_save_slots and self.save_slot_ids_gpu is not None)
                else ctypes.cast(ctypes.c_void_p(0), i32p)
            )
            cached_conv_ptr = (
                ctypes.c_void_p(int(self.cached_ple_conv_state.data_ptr()))
                if (has_save_slots and self.cached_ple_conv_state is not None)
                else ctypes.c_void_p(0)
            )
            err = int(
                raw.xengine_dcu_qwen4_ple_dilated_conv1d_varlen_bf16(
                    ctypes.c_void_p(int(gvn.data_ptr())),
                    ctypes.c_void_p(int(gv.data_ptr())),
                    ctypes.c_void_p(int(hyper.data_ptr())),
                    ctypes.c_void_p(int(self.ple_conv_state.data_ptr())),
                    ctypes.c_void_p(int(ple.conv_w.data_ptr())),
                    qsl_ptr,
                    pos_ptr,
                    req_ptr,
                    save_ptr,
                    cached_conv_ptr,
                    num_seqs,
                    stream_ptr,
                )
            )
        if err != 0:
            raise RuntimeError(f"ple dilated_conv1d failed: hipError_t={err}")

    def _run_gdn_prefill_wy(
        self,
        layer: _LinearLayerWeights,
        qkvzba: torch.Tensor,
        ssm_st: torch.Tensor,
        *,
        num_seqs: int,
        seq_len: int,
        all_fresh: bool,
        wy_chunk_saves: dict[int, list[tuple[int, int]]] | None = None,
        stream_ptr: ctypes.c_void_p,
    ) -> None:
        """Chunkwise WY (`C=64`) BF16 Matrix Core GDN prefill (`output_gate_type='sigmoid'`)."""
        assert self._lib is not None
        raw = self._lib.raw
        f32p = ctypes.POINTER(ctypes.c_float)
        n_v = self.n_v_local
        num_chunks = seq_len >> 6
        total_chunks = num_seqs * n_v * num_chunks
        total_rows = num_seqs * seq_len
        stride_qkvzba = int(qkvzba.shape[1])

        q_c = self.wy_q_buf[:total_chunks]
        k_c = self.wy_k_buf[:total_chunks]
        k_c2 = self.wy_k2_buf[:total_chunks]
        rhs_c = self.wy_rhs_buf[:total_chunks]
        q_sc = self.wy_q_sc_buf[:total_chunks]
        k_sc = self.wy_k_sc_buf[:total_chunks]
        beta_c = self.wy_beta_buf[:total_chunks]
        gcum_c = self.wy_gcum_buf[:total_chunks]
        gdec_c = self.wy_gdec_buf[:total_chunks]
        kk_c = self.wy_kk_buf[:total_chunks]
        qk_c = self.wy_qk_buf[:total_chunks]
        t_c = self.wy_t_buf[:total_chunks]
        uw_c = self.wy_uw_buf[:total_chunks]
        o_c = self.wy_o_buf[:total_chunks]

        err = int(
            raw.xengine_dcu_qwen35_gdn_wy_prep_64_bf16(
                ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                ctypes.c_void_p(int(qkvzba.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(layer.a_log.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(layer.dt_bias.data_ptr())), f32p),
                ctypes.c_void_p(int(q_c.data_ptr())),
                ctypes.c_void_p(int(k_c.data_ptr())),
                ctypes.c_void_p(int(rhs_c.data_ptr())),
                ctypes.c_void_p(int(q_sc.data_ptr())),
                ctypes.c_void_p(int(k_sc.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(beta_c.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(gcum_c.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(gdec_c.data_ptr())), f32p),
                stride_qkvzba,
                self.n_k_local,
                n_v,
                num_seqs,
                seq_len,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"gdn_wy_prep_64 failed: hipError_t={err}")

        # Hardware invariant (DG-BW1000-BMM-ALIASED-SELF-TRANSPOSE-01):
        # DTK bmm(k, k^T) with identical data_ptr() silently corrupts output; use distinct k_c2.
        k_c2.copy_(k_c)
        torch.bmm(k_c, k_c2.transpose(1, 2), out=kk_c)
        torch.bmm(q_c, k_c.transpose(1, 2), out=qk_c)

        err = int(
            raw.xengine_dcu_qwen35_wy_inv64_and_mask_bf16(
                ctypes.c_void_p(int(kk_c.data_ptr())),
                ctypes.c_void_p(int(qk_c.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(beta_c.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(gcum_c.data_ptr())), f32p),
                ctypes.c_void_p(int(t_c.data_ptr())),
                total_chunks,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"wy_inv64_and_mask failed: hipError_t={err}")

        torch.bmm(t_c, rhs_c, out=uw_c)

        nh = num_seqs * n_v
        uw_v = uw_c.view(nh, num_chunks, 64, 256)
        q_sc_v = q_sc.view(nh, num_chunks, 64, 128)
        k_sc_v = k_sc.view(nh, num_chunks, 64, 128)
        qk_v = qk_c.view(nh, num_chunks, 64, 64)
        o_v = o_c.view(nh, num_chunks, 64, 128)

        seq_slots_g = self.prefill_seq_slots_gpu[:num_seqs]
        s = torch.empty((nh, 128, 128), dtype=torch.float32, device=self.device)
        s_bf16 = torch.empty((nh, 128, 128), dtype=torch.bfloat16, device=self.device)
        ds_bf16 = torch.empty((nh, 128, 128), dtype=torch.bfloat16, device=self.device)
        u_buf = torch.empty((nh, 64, 128), dtype=torch.bfloat16, device=self.device)
        o_buf = torch.empty((nh, 64, 128), dtype=torch.bfloat16, device=self.device)
        g_dec_2d = gdec_c.view(nh, num_chunks)

        if all_fresh:
            u0 = uw_v[:, 0, :, :128]
            torch.bmm(qk_v[:, 0], u0, out=o_buf)
            o_v[:, 0].copy_(o_buf)
            torch.bmm(u0.transpose(1, 2), k_sc_v[:, 0], out=ds_bf16)
            raw.xengine_dcu_qwen35_wy_state_update_f32_bf16(
                ctypes.cast(ctypes.c_void_p(int(s.data_ptr())), f32p),
                ctypes.c_void_p(int(ds_bf16.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(g_dec_2d.data_ptr())), f32p),
                ctypes.c_void_p(int(s_bf16.data_ptr()) if num_chunks > 1 else 0),
                nh,
                num_chunks,
                1,
                stream_ptr,
            )
            if wy_chunk_saves and 0 in wy_chunk_saves and self.cached_ssm_states is not None:
                s_view = s.view(num_seqs, n_v, 128, 128)
                cached_layer = self.cached_ssm_states[layer.state_idx]
                for seq_idx, ckpt_slot in wy_chunk_saves[0]:
                    cached_layer[ckpt_slot].copy_(s_view[seq_idx])
            start_c = 1
        else:
            s.copy_(ssm_st.index_select(0, seq_slots_g).reshape(nh, 128, 128))
            s_bf16.copy_(s)
            start_c = 0

        for c in range(start_c, num_chunks):
            s_t_bf16 = s_bf16.transpose(1, 2)
            u_buf.copy_(uw_v[:, c, :, :128])
            torch.baddbmm(u_buf, uw_v[:, c, :, 128:], s_t_bf16, beta=1.0, alpha=-1.0, out=u_buf)
            torch.bmm(q_sc_v[:, c], s_t_bf16, out=o_buf)
            o_buf.baddbmm_(qk_v[:, c], u_buf)
            o_v[:, c].copy_(o_buf)
            torch.bmm(u_buf.transpose(1, 2), k_sc_v[:, c], out=ds_bf16)
            g_ptr_c = ctypes.cast(ctypes.c_void_p(int(g_dec_2d.data_ptr()) + c * 4), f32p)
            raw.xengine_dcu_qwen35_wy_state_update_f32_bf16(
                ctypes.cast(ctypes.c_void_p(int(s.data_ptr())), f32p),
                ctypes.c_void_p(int(ds_bf16.data_ptr())),
                g_ptr_c,
                ctypes.c_void_p(int(s_bf16.data_ptr()) if c + 1 < num_chunks else 0),
                nh,
                num_chunks,
                0,
                stream_ptr,
            )
            if wy_chunk_saves and c in wy_chunk_saves and self.cached_ssm_states is not None:
                s_view = s.view(num_seqs, n_v, 128, 128)
                cached_layer = self.cached_ssm_states[layer.state_idx]
                for seq_idx, ckpt_slot in wy_chunk_saves[c]:
                    cached_layer[ckpt_slot].copy_(s_view[seq_idx])

        ssm_st.index_copy_(0, seq_slots_g, s.view(num_seqs, n_v, 128, 128))

        err = int(
            raw.xengine_dcu_qwen35_gated_rmsnorm_wy_bf16(
                ctypes.c_void_p(int(o_c.data_ptr())),
                ctypes.c_void_p(int(qkvzba.data_ptr())),
                ctypes.c_void_p(int(layer.gated_norm_w.data_ptr())),
                ctypes.c_void_p(int(self.lin_normed_buf.data_ptr())),
                stride_qkvzba,
                self.gdn_conv_dim_local,
                n_v,
                seq_len,
                total_rows,
                float(self.cfg.rms_norm_eps),
                1 if self.cfg.use_sigmoid_gate else 0,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"gated_rmsnorm_wy failed: hipError_t={err}")

    def _run_moe_forward(
        self,
        mixed: torch.Tensor,
        moe: _MoeWeights,
        *,
        rows: int,
        num_active_rows: int,
        stream_ptr: ctypes.c_void_p,
    ) -> torch.Tensor:
        assert self._lib is not None
        raw = self._lib.raw
        i32p = ctypes.POINTER(ctypes.c_int32)
        f32p = ctypes.POINTER(ctypes.c_float)

        rs = self.router_shared_buf[:rows]
        if rows >= 64:
            torch.mm(mixed, moe.w_router_shared_gu_t, out=rs)
        else:
            dcu_linear_bf16(mixed, moe.w_router_shared_gu, dcu_config=self.dcu_config, out=rs)
        err = int(
            raw.xengine_dcu_qwen4_router_topk8_shared_act_bf16(
                ctypes.c_void_p(int(rs.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p),
                ctypes.c_void_p(int(self.shared_inter_buf.data_ptr())),
                int(rs.stride(0)),
                self.inter_local,
                rows,
                num_active_rows,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"router_topk8_shared_act failed: hipError_t={err}")

        dcu_linear_bf16(
            self.shared_inter_buf[:rows],
            moe.w_shared_down,
            dcu_config=self.dcu_config,
            out=self.shared_out_buf[:rows],
        )

        moe_decode_max_rows = 16 if (self.inter_local & 63) == 0 else 4
        if rows <= moe_decode_max_rows:
            err = int(
                raw.xengine_dcu_qwen4_moe_decode_bf16(
                    ctypes.c_void_p(int(mixed.data_ptr())),
                    ctypes.c_void_p(int(moe.w_experts_gate_up.data_ptr())),
                    ctypes.c_void_p(int(moe.w_experts_down.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                    ctypes.c_void_p(int(self.shared_out_buf.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p),
                    ctypes.c_void_p(int(self.moe_inter_buf.data_ptr())),
                    ctypes.c_void_p(int(self.moe_out_buf.data_ptr())),
                    self.inter_local,
                    rows,
                    num_active_rows,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_decode failed: hipError_t={err}")
        elif rows <= 128 and (self.inter_local & 63) == 0:
            num_pairs = rows * 8
            max_tiles = num_pairs if num_pairs < 256 else (256 + (num_pairs + 15) // 16)
            err = int(
                raw.xengine_dcu_qwen4_moe_tiled_bf16(
                    ctypes.c_void_p(int(mixed.data_ptr())),
                    ctypes.c_void_p(int(moe.w_experts_gate_up.data_ptr())),
                    ctypes.c_void_p(int(moe.w_experts_down.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                    ctypes.c_void_p(int(self.shared_out_buf.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p),
                    ctypes.cast(ctypes.c_void_p(int(self.moe_sorted_pairs_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.moe_expert_ids_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.moe_num_tiles_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(self.moe_inter_buf.data_ptr())),
                    ctypes.c_void_p(int(self.pair_out_buf.data_ptr())),
                    ctypes.c_void_p(int(self.moe_out_buf.data_ptr())),
                    self.inter_local,
                    rows,
                    num_active_rows,
                    max_tiles,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_mmac failed: hipError_t={err}")
        elif rows > 128 and rows == num_active_rows and self._has_grouped_mm:
            num_pairs = rows * 8
            x_sorted = self.bmm_x_pad_flat[:num_pairs]
            inter_sorted = self.bmm_inter_pad_flat[:num_pairs]
            err = int(
                raw.xengine_dcu_qwen4_moe_grouped_scatter_bf16(
                    ctypes.c_void_p(int(mixed.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_pair_slot_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.moe_expert_offs_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(x_sorted.data_ptr())),
                    rows,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_grouped_scatter failed: hipError_t={err}")
            gu_sorted = torch._grouped_mm(
                x_sorted, moe.w_experts_gate_up.transpose(1, 2), offs=self.moe_expert_offs_buf
            )
            err = int(
                raw.xengine_dcu_qwen4_moe_bmm_swiglu_bf16(
                    ctypes.c_void_p(int(gu_sorted.data_ptr())),
                    ctypes.c_void_p(int(inter_sorted.data_ptr())),
                    num_pairs,
                    self.inter_local,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_grouped_swiglu failed: hipError_t={err}")
            if self.inter_local == 64:
                dn_sorted = self.pair_out_buf[:num_pairs]
                err = int(
                    raw.xengine_dcu_qwen4_moe_grouped_fc2_k64_bf16(
                        ctypes.c_void_p(int(inter_sorted.data_ptr())),
                        ctypes.c_void_p(int(moe.w_experts_down.data_ptr())),
                        ctypes.cast(ctypes.c_void_p(int(self.moe_expert_offs_buf.data_ptr())), i32p),
                        ctypes.c_void_p(int(dn_sorted.data_ptr())),
                        stream_ptr,
                    )
                )
                if err != 0:
                    raise RuntimeError(f"qwen4_moe_grouped_fc2_k64 failed: hipError_t={err}")
            else:
                dn_sorted = torch._grouped_mm(
                    inter_sorted, moe.w_experts_down.transpose(1, 2), offs=self.moe_expert_offs_buf
                )
            err = int(
                raw.xengine_dcu_qwen4_moe_grouped_combine_bf16(
                    ctypes.c_void_p(int(dn_sorted.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_pair_slot_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                    ctypes.c_void_p(int(self.shared_out_buf.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p),
                    ctypes.c_void_p(int(self.moe_out_buf.data_ptr())),
                    rows,
                    num_active_rows,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_grouped_combine failed: hipError_t={err}")
        else:
            if rows <= 32:
                cap = 12
            elif rows <= 64:
                cap = 16
            elif rows <= 128:
                cap = 28
            else:
                cap = min(self.max_bmm_cap, max(36, ((rows * 8 + 255) // 256) * 2))
            total_slots = 256 * cap
            x_pad = self.bmm_x_pad_flat[:total_slots].view(256, cap, 2048)
            gu_pad = self.bmm_gu_pad_flat[:total_slots].view(256, cap, 2 * self.inter_local)
            inter_pad = self.bmm_inter_pad_flat[:total_slots].view(256, cap, self.inter_local)
            dn_pad = self.bmm_dn_pad_flat[:total_slots].view(256, cap, 2048)

            err = int(
                raw.xengine_dcu_qwen4_moe_bmm_prep_bf16(
                    ctypes.c_void_p(int(mixed.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_pair_slot_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_overflow_pairs_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_overflow_count_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(x_pad.data_ptr())),
                    rows,
                    cap,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_bmm_prep failed: hipError_t={err}")

            torch.bmm(x_pad, moe.w_experts_gate_up.transpose(1, 2), out=gu_pad)
            err = int(
                raw.xengine_dcu_qwen4_moe_bmm_swiglu_bf16(
                    ctypes.c_void_p(int(gu_pad.data_ptr())),
                    ctypes.c_void_p(int(inter_pad.data_ptr())),
                    total_slots,
                    self.inter_local,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_bmm_swiglu failed: hipError_t={err}")

            torch.bmm(inter_pad, moe.w_experts_down.transpose(1, 2), out=dn_pad)
            err = int(
                raw.xengine_dcu_qwen4_moe_bmm_finish_bf16(
                    ctypes.c_void_p(int(mixed.data_ptr())),
                    ctypes.c_void_p(int(moe.w_experts_gate_up.data_ptr())),
                    ctypes.c_void_p(int(moe.w_experts_down.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                    ctypes.c_void_p(int(dn_pad.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_pair_slot_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_overflow_pairs_buf.data_ptr())), i32p),
                    ctypes.cast(ctypes.c_void_p(int(self.bmm_overflow_count_buf.data_ptr())), i32p),
                    ctypes.c_void_p(int(self.shared_out_buf.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p),
                    ctypes.c_void_p(int(self.moe_inter_buf.data_ptr())),
                    ctypes.c_void_p(int(self.pair_out_buf.data_ptr())),
                    ctypes.c_void_p(int(self.moe_out_buf.data_ptr())),
                    self.inter_local,
                    rows,
                    num_active_rows,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"qwen4_moe_bmm_finish failed: hipError_t={err}")
        return self.moe_out_buf[:rows]

    def _forward_backbone(
        self,
        *,
        rows: int,
        num_seqs: int,
        num_active_rows: int,
        is_decode: bool,
        skip_collectives: bool = False,
        prefill_uniform_len: int = 0,
        prefill_all_fresh: bool = False,
        has_save_slots: bool = False,
        save_chunk_aligned: bool = False,
        wy_chunk_saves: dict[int, list[tuple[int, int]]] | None = None,
    ) -> torch.Tensor:
        assert self._lib is not None
        raw = self._lib.raw
        stream_ptr = current_hip_stream_ptr(self.device)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f32p = ctypes.POINTER(ctypes.c_float)
        eps = float(self.cfg.rms_norm_eps)
        sig_gate = 1 if self.cfg.use_sigmoid_gate else 0

        tok_ids = self.token_ids_gpu[:rows]
        embed = self.embed_buf[:rows]
        hyper = self.hyper_buf[:rows]
        h_norm = self.h_norm_buf[:rows]
        mixed = self.mixed_buf[:rows]
        inj = self.hc_inj_buf[:rows]
        proj_local = self.proj_local_buf[:rows]
        reduced = self.reduced_buf[:rows]

        torch.index_select(self.embed_w, 0, tok_ids, out=embed)
        err = int(
            raw.xengine_dcu_qwen4_widen_streams_4x_bf16(
                ctypes.c_void_p(int(embed.data_ptr())),
                ctypes.c_void_p(int(hyper.data_ptr())),
                rows,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"widen_streams_4x failed: hipError_t={err}")

        err = int(
            raw.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
                ctypes.c_void_p(int(hyper.data_ptr())),
                ctypes.c_void_p(int(self.layers[0].attn_hc.hc_norm_w.data_ptr())),
                ctypes.c_void_p(int(h_norm.data_ptr())),
                rows,
                eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"grouped_gemma_rmsnorm failed: hipError_t={err}")

        pos_ptr = ctypes.cast(ctypes.c_void_p(int(self.positions_gpu.data_ptr())), i32p)
        vis_ptr = ctypes.cast(ctypes.c_void_p(int(self.vis_lens_gpu.data_ptr())), i32p)
        req_ptr = ctypes.cast(ctypes.c_void_p(int(self.req_slots_gpu.data_ptr())), i32p)
        qsl_ptr = ctypes.cast(ctypes.c_void_p(int(self.query_start_loc_gpu.data_ptr())), i32p)
        pt_ptr = ctypes.cast(ctypes.c_void_p(int(self.page_table_gpu.data_ptr())), i32p)
        cos_ptr = ctypes.cast(ctypes.c_void_p(int(self.cos_gpu.data_ptr())), f32p)
        sin_ptr = ctypes.cast(ctypes.c_void_p(int(self.sin_gpu.data_ptr())), f32p)

        num_layers = len(self.layers)
        ple_layer_idx = self.ple.layer_idx if self.ple is not None else -1
        use_sdpa_prefill = (
            (not is_decode)
            and prefill_all_fresh
            and prefill_uniform_len > 0
            and prefill_uniform_len <= QSA_DENSE_MAX_SEQ_LEN
            and num_seqs * prefill_uniform_len == rows
        )

        for idx, layer in enumerate(self.layers):
            if idx == ple_layer_idx and self.ple is not None:
                self._run_ple_layer(
                    hyper,
                    rows=rows,
                    num_seqs=num_seqs,
                    num_active_rows=num_active_rows,
                    is_decode=is_decode,
                    skip_collectives=skip_collectives,
                    has_save_slots=has_save_slots,
                    stream_ptr=stream_ptr,
                )
                err = int(
                    raw.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
                        ctypes.c_void_p(int(hyper.data_ptr())),
                        ctypes.c_void_p(int(layer.attn_hc.hc_norm_w.data_ptr())),
                        ctypes.c_void_p(int(h_norm.data_ptr())),
                        rows,
                        eps,
                        stream_ptr,
                    )
                )
                if err != 0:
                    raise RuntimeError(f"post-PLE grouped_gemma_rmsnorm failed: hipError_t={err}")

            self._run_hc_mix(h_norm, layer.attn_hc, mixed, inj, rows, stream_ptr)

            attn_dst = reduced if (self.world_size == 1 or skip_collectives) else proj_local
            if isinstance(layer, _LinearLayerWeights):
                qkvzba = dcu_linear_bf16(
                    mixed,
                    layer.w_qkvzba,
                    dcu_config=self.dcu_config,
                    out=self.qkvzba_buf[:rows],
                )
                stride_qkvzba = int(qkvzba.shape[1])
                conv_st = self.conv_states[layer.state_idx]
                ssm_st = self.ssm_states[layer.state_idx]
                if is_decode:
                    err = int(
                        raw.xengine_dcu_qwen35_conv1d_decode_bf16(
                            ctypes.c_void_p(int(qkvzba.data_ptr())),
                            ctypes.c_void_p(int(conv_st.data_ptr())),
                            ctypes.c_void_p(int(layer.conv_w.data_ptr())),
                            pos_ptr,
                            req_ptr,
                            ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                            stride_qkvzba,
                            self.gdn_conv_dim_local,
                            num_active_rows,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"conv1d_decode failed: hipError_t={err}")
                    if num_active_rows * self.n_v_local < 80:
                        err = int(
                            raw.xengine_dcu_qwen35_gdn_decode_splitv_bf16(
                                ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                                ctypes.c_void_p(int(qkvzba.data_ptr())),
                                ctypes.cast(ctypes.c_void_p(int(layer.a_log.data_ptr())), f32p),
                                ctypes.cast(ctypes.c_void_p(int(layer.dt_bias.data_ptr())), f32p),
                                ctypes.c_void_p(int(layer.gated_norm_w.data_ptr())),
                                ctypes.cast(ctypes.c_void_p(int(ssm_st.data_ptr())), f32p),
                                pos_ptr,
                                req_ptr,
                                ctypes.cast(ctypes.c_void_p(int(self.gdn_raw_out_buf.data_ptr())), f32p),
                                ctypes.c_void_p(int(self.lin_normed_buf.data_ptr())),
                                stride_qkvzba,
                                self.n_k_local,
                                self.n_v_local,
                                num_active_rows,
                                eps,
                                sig_gate,
                                stream_ptr,
                            )
                        )
                    else:
                        err = int(
                            raw.xengine_dcu_qwen35_gdn_decode_fused_bf16(
                                ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                                ctypes.c_void_p(int(qkvzba.data_ptr())),
                                ctypes.cast(ctypes.c_void_p(int(layer.a_log.data_ptr())), f32p),
                                ctypes.cast(ctypes.c_void_p(int(layer.dt_bias.data_ptr())), f32p),
                                ctypes.c_void_p(int(layer.gated_norm_w.data_ptr())),
                                ctypes.cast(ctypes.c_void_p(int(ssm_st.data_ptr())), f32p),
                                pos_ptr,
                                req_ptr,
                                ctypes.c_void_p(int(self.lin_normed_buf.data_ptr())),
                                stride_qkvzba,
                                self.n_k_local,
                                self.n_v_local,
                                num_active_rows,
                                eps,
                                sig_gate,
                                stream_ptr,
                            )
                        )
                    if err != 0:
                        raise RuntimeError(f"gdn_decode failed: hipError_t={err}")
                else:
                    save_ptr = (
                        ctypes.cast(ctypes.c_void_p(int(self.save_slot_ids_gpu.data_ptr())), i32p)
                        if (has_save_slots and self.save_slot_ids_gpu is not None)
                        else ctypes.cast(ctypes.c_void_p(0), i32p)
                    )
                    cached_conv_ptr = (
                        ctypes.c_void_p(int(self.cached_conv_states[layer.state_idx].data_ptr()))
                        if (has_save_slots and self.cached_conv_states is not None)
                        else ctypes.c_void_p(0)
                    )
                    err = int(
                        raw.xengine_dcu_qwen35_conv1d_prefill_bf16(
                            ctypes.c_void_p(int(qkvzba.data_ptr())),
                            ctypes.c_void_p(int(conv_st.data_ptr())),
                            ctypes.c_void_p(int(layer.conv_w.data_ptr())),
                            qsl_ptr,
                            pos_ptr,
                            req_ptr,
                            ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                            save_ptr,
                            cached_conv_ptr,
                            stride_qkvzba,
                            self.gdn_conv_dim_local,
                            num_seqs,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"conv1d_prefill failed: hipError_t={err}")
                    use_wy = (
                        prefill_uniform_len >= 64
                        and (prefill_uniform_len & 63) == 0
                        and num_seqs * prefill_uniform_len == num_active_rows
                        and ((not has_save_slots) or save_chunk_aligned)
                    )
                    if use_wy:
                        self._run_gdn_prefill_wy(
                            layer,
                            qkvzba,
                            ssm_st,
                            num_seqs=num_seqs,
                            seq_len=prefill_uniform_len,
                            all_fresh=prefill_all_fresh,
                            wy_chunk_saves=wy_chunk_saves,
                            stream_ptr=stream_ptr,
                        )
                    else:
                        cached_ssm_ptr = (
                            ctypes.cast(
                                ctypes.c_void_p(
                                    int(self.cached_ssm_states[layer.state_idx].data_ptr())
                                ),
                                f32p,
                            )
                            if (has_save_slots and self.cached_ssm_states is not None)
                            else ctypes.cast(ctypes.c_void_p(0), f32p)
                        )
                        err = int(
                            raw.xengine_dcu_qwen35_gdn_prefill_reg_bf16(
                                ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                                ctypes.c_void_p(int(qkvzba.data_ptr())),
                                ctypes.cast(ctypes.c_void_p(int(layer.a_log.data_ptr())), f32p),
                                ctypes.cast(ctypes.c_void_p(int(layer.dt_bias.data_ptr())), f32p),
                                ctypes.c_void_p(int(layer.gated_norm_w.data_ptr())),
                                ctypes.cast(ctypes.c_void_p(int(ssm_st.data_ptr())), f32p),
                                qsl_ptr,
                                pos_ptr,
                                req_ptr,
                                ctypes.cast(ctypes.c_void_p(int(self.gdn_raw_out_buf.data_ptr())), f32p),
                                ctypes.c_void_p(int(self.lin_normed_buf.data_ptr())),
                                save_ptr,
                                cached_ssm_ptr,
                                stride_qkvzba,
                                self.n_k_local,
                                self.n_v_local,
                                num_seqs,
                                num_active_rows,
                                eps,
                                sig_gate,
                                stream_ptr,
                            )
                        )
                        if err != 0:
                            raise RuntimeError(f"gdn_prefill_reg failed: hipError_t={err}")
                dcu_linear_bf16(
                    self.lin_normed_buf[:rows],
                    layer.w_out_proj,
                    dcu_config=self.dcu_config,
                    out=attn_dst,
                )
            else:
                qkv_idx = dcu_linear_bf16(
                    mixed,
                    layer.w_qkv_idx,
                    dcu_config=self.dcu_config,
                    out=self.qkv_idx_buf[:rows],
                )
                k_c = self.k_caches[layer.kv_idx]
                v_c = self.v_caches[layer.kv_idx]
                idx_tail = self.idx_k_tails[layer.kv_idx]
                idx_comp = self.idx_k_comp_caches[layer.kv_idx]
                k_contig_ptr = (
                    ctypes.c_void_p(int(self.k_contig_buf.data_ptr()))
                    if use_sdpa_prefill
                    else ctypes.c_void_p(0)
                )
                v_contig_ptr = (
                    ctypes.c_void_p(int(self.v_contig_buf.data_ptr()))
                    if use_sdpa_prefill
                    else ctypes.c_void_p(0)
                )
                err = int(
                    raw.xengine_dcu_qwen4_qsa_prologue_bf16(
                        ctypes.c_void_p(int(qkv_idx.data_ptr())),
                        pos_ptr,
                        req_ptr,
                        pt_ptr,
                        ctypes.c_void_p(int(layer.q_norm_w.data_ptr())),
                        ctypes.c_void_p(int(layer.k_norm_w.data_ptr())),
                        ctypes.c_void_p(int(layer.idx_q_norm_w.data_ptr())),
                        cos_ptr,
                        sin_ptr,
                        ctypes.c_void_p(int(self.q_attn_buf.data_ptr())),
                        ctypes.c_void_p(int(self.gate_attn_buf.data_ptr())),
                        ctypes.c_void_p(int(self.idx_q_buf.data_ptr())),
                        ctypes.c_void_p(int(k_c.data_ptr())),
                        ctypes.c_void_p(int(v_c.data_ptr())),
                        k_contig_ptr,
                        v_contig_ptr,
                        int(qkv_idx.stride(0)),
                        self.max_pages_per_seq,
                        self.n_q_local,
                        self.n_kv_local,
                        rows,
                        eps,
                        stream_ptr,
                    )
                )
                if err != 0:
                    raise RuntimeError(f"qsa_prologue failed: hipError_t={err}")

                if is_decode:
                    err = int(
                        raw.xengine_dcu_qwen4_qsa_idxk_decode_bf16(
                            ctypes.c_void_p(int(qkv_idx.data_ptr())),
                            pos_ptr,
                            req_ptr,
                            pt_ptr,
                            ctypes.c_void_p(int(layer.idx_k_norm_w.data_ptr())),
                            cos_ptr,
                            sin_ptr,
                            ctypes.c_void_p(int(idx_tail.data_ptr())),
                            ctypes.c_void_p(int(idx_comp.data_ptr())),
                            int(qkv_idx.stride(0)),
                            self.max_pages_per_seq,
                            self.idx_k_offset,
                            num_active_rows,
                            eps,
                            stream_ptr,
                        )
                    )
                else:
                    save_ptr = (
                        ctypes.cast(ctypes.c_void_p(int(self.save_slot_ids_gpu.data_ptr())), i32p)
                        if (has_save_slots and self.save_slot_ids_gpu is not None)
                        else ctypes.cast(ctypes.c_void_p(0), i32p)
                    )
                    cached_tail_ptr = (
                        ctypes.c_void_p(int(self.cached_idx_k_tails[layer.kv_idx].data_ptr()))
                        if (has_save_slots and self.cached_idx_k_tails is not None)
                        else ctypes.c_void_p(0)
                    )
                    err = int(
                        raw.xengine_dcu_qwen4_qsa_idxk_varlen_bf16(
                            ctypes.c_void_p(int(qkv_idx.data_ptr())),
                            qsl_ptr,
                            pos_ptr,
                            req_ptr,
                            pt_ptr,
                            ctypes.c_void_p(int(layer.idx_k_norm_w.data_ptr())),
                            cos_ptr,
                            sin_ptr,
                            ctypes.c_void_p(int(idx_tail.data_ptr())),
                            ctypes.c_void_p(int(idx_comp.data_ptr())),
                            save_ptr,
                            cached_tail_ptr,
                            int(qkv_idx.stride(0)),
                            self.max_pages_per_seq,
                            self.idx_k_offset,
                            num_seqs,
                            eps,
                            stream_ptr,
                        )
                    )
                if err != 0:
                    raise RuntimeError(f"qsa_idxk failed: hipError_t={err}")

                if use_sdpa_prefill:
                    q_4d = (
                        self.q_attn_buf[:rows]
                        .view(num_seqs, prefill_uniform_len, self.n_q_local, 256)
                        .transpose(1, 2)
                    )
                    k_4d = (
                        self.k_contig_buf[:rows]
                        .view(num_seqs, prefill_uniform_len, self.n_kv_local, 256)
                        .transpose(1, 2)
                    )
                    v_4d = (
                        self.v_contig_buf[:rows]
                        .view(num_seqs, prefill_uniform_len, self.n_kv_local, 256)
                        .transpose(1, 2)
                    )
                    sdpa_out = F.scaled_dot_product_attention(
                        q_4d,
                        k_4d,
                        v_4d,
                        is_causal=True,
                        enable_gqa=(self.n_q_local != self.n_kv_local),
                    ).contiguous()
                    err = int(
                        raw.xengine_dcu_qwen35_apply_gate_transpose_bf16(
                            ctypes.c_void_p(int(sdpa_out.data_ptr())),
                            ctypes.c_void_p(int(self.gate_attn_buf.data_ptr())),
                            ctypes.c_void_p(int(self.attn_out_buf.data_ptr())),
                            self.n_q_local,
                            prefill_uniform_len,
                            rows,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"apply_gate_transpose failed: hipError_t={err}")
                else:
                    num_splits = self._select_qsa_num_splits(num_active_rows)
                    err = int(
                        raw.xengine_dcu_qwen4_qsa_decode_sparse_bf16(
                            ctypes.c_void_p(int(self.q_attn_buf.data_ptr())),
                            ctypes.c_void_p(int(self.gate_attn_buf.data_ptr())),
                            ctypes.c_void_p(int(self.idx_q_buf.data_ptr())),
                            ctypes.c_void_p(int(k_c.data_ptr())),
                            ctypes.c_void_p(int(v_c.data_ptr())),
                            ctypes.c_void_p(int(idx_comp.data_ptr())),
                            pt_ptr,
                            pos_ptr,
                            vis_ptr,
                            req_ptr,
                            ctypes.cast(ctypes.c_void_p(int(self.qsa_scores_buf.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.qsa_top512_buf.data_ptr())), i32p),
                            ctypes.cast(ctypes.c_void_p(int(self.qsa_partial_m.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.qsa_partial_l.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.qsa_partial_o.data_ptr())), f32p),
                            ctypes.c_void_p(int(self.attn_out_buf.data_ptr())),
                            self.n_q_local,
                            self.n_kv_local,
                            self.max_pages_per_seq,
                            int(self.qsa_scores_buf.stride(0)),
                            num_active_rows,
                            num_splits,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"qsa_decode_sparse failed: hipError_t={err}")

                dcu_linear_bf16(
                    self.attn_out_buf[:rows],
                    layer.w_o_proj,
                    dcu_config=self.dcu_config,
                    out=attn_dst,
                )

            if self.world_size > 1 and not skip_collectives:
                self.collectives.all_reduce(proj_local, out=reduced)

            err = int(
                raw.xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16(
                    ctypes.c_void_p(int(reduced.data_ptr())),
                    ctypes.c_void_p(int(hyper.data_ptr())),
                    ctypes.c_void_p(int(inj.data_ptr())),
                    ctypes.c_void_p(int(layer.mlp_hc.hc_norm_w.data_ptr())),
                    ctypes.c_void_p(int(h_norm.data_ptr())),
                    rows,
                    eps,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"attn hc_combine_and_grouped_rmsnorm failed: hipError_t={err}")

            self._run_hc_mix(h_norm, layer.mlp_hc, mixed, inj, rows, stream_ptr)
            moe_local = self._run_moe_forward(
                mixed, layer.moe, rows=rows, num_active_rows=num_active_rows, stream_ptr=stream_ptr
            )
            if self.world_size > 1 and not skip_collectives:
                moe_reduced = self.collectives.all_reduce(moe_local, out=reduced)
            else:
                moe_reduced = moe_local

            # Layer `ple_layer_idx - 1` must NOT fuse next `attn_hc.hc_norm` because PLE mutates `hyper` first.
            if idx + 1 == ple_layer_idx:
                err = int(
                    raw.xengine_dcu_qwen4_hc_combine_bf16(
                        ctypes.c_void_p(int(moe_reduced.data_ptr())),
                        ctypes.c_void_p(int(hyper.data_ptr())),
                        ctypes.c_void_p(int(inj.data_ptr())),
                        rows,
                        stream_ptr,
                    )
                )
            else:
                next_norm_w = (
                    self.layers[idx + 1].attn_hc.hc_norm_w
                    if idx + 1 < num_layers
                    else self.final_hc.hc_norm_w
                )
                err = int(
                    raw.xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16(
                        ctypes.c_void_p(int(moe_reduced.data_ptr())),
                        ctypes.c_void_p(int(hyper.data_ptr())),
                        ctypes.c_void_p(int(inj.data_ptr())),
                        ctypes.c_void_p(int(next_norm_w.data_ptr())),
                        ctypes.c_void_p(int(h_norm.data_ptr())),
                        rows,
                        eps,
                        stream_ptr,
                    )
                )
            if err != 0:
                raise RuntimeError(f"mlp hc_combine failed: hipError_t={err}")

        self._run_hc_mix(h_norm, self.final_hc, mixed, None, rows, stream_ptr)
        return mixed

    def _finalize_tp_argmax_rccl(self, local_logits: torch.Tensor, num_sample: int) -> None:
        logits_list = self.collectives.all_gather(local_logits)
        logits_full = torch.cat(logits_list, dim=-1)[:, : self.cfg.vocab_size].to(torch.float32)
        lse = torch.logsumexp(logits_full, dim=-1, keepdim=True)
        top2_vals, top2_ids = torch.topk(logits_full, k=2, dim=-1, largest=True, sorted=True)
        top2_lps = (top2_vals - lse).to(torch.float32)
        self.out_tokens_gpu[:num_sample].copy_(top2_ids.to(torch.int32))
        self.out_logprobs_gpu[:num_sample].copy_(top2_lps.view(torch.int32))

    def _sample_rows_into_argmax(
        self,
        hidden: torch.Tensor,
        sample_rows: torch.Tensor | None,
        num_sample: int,
        *,
        return_local_logits: bool = False,
        skip_argmax: bool = False,
    ) -> torch.Tensor | None:
        assert self._lib is not None
        h_sel = hidden[:num_sample] if sample_rows is None else hidden.index_select(0, sample_rows)
        if num_sample <= self.local_logits_buf.shape[0]:
            out_slice = self.local_logits_buf[:num_sample]
            if num_sample == 1:
                local_logits = dcu_linear_bf16(
                    h_sel,
                    self.lm_head_w,
                    dcu_config=self.dcu_config,
                    out=out_slice,
                )
            else:
                torch.mm(h_sel, self.lm_head_w_t_contig, out=out_slice)
                local_logits = out_slice
        else:
            local_logits = torch.mm(h_sel, self.lm_head_w_t_contig)

        if not skip_argmax:
            i32p = ctypes.POINTER(ctypes.c_int32)
            u32p = ctypes.POINTER(ctypes.c_uint32)
            f32p = ctypes.POINTER(ctypes.c_float)
            stream_ptr = current_hip_stream_ptr(self.device)
            num_splits = 64 if num_sample <= 8 else 16

            if self.world_size == 1:
                if num_sample <= self.max_sample_rows:
                    err = int(
                        self._lib.raw.xengine_dcu_top2_argmax_split_bf16(
                            ctypes.c_void_p(int(local_logits.data_ptr())),
                            ctypes.cast(ctypes.c_void_p(int(self.top2_s1_v1.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.top2_s1_i1.data_ptr())), i32p),
                            ctypes.cast(ctypes.c_void_p(int(self.top2_s1_v2.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.top2_s1_i2.data_ptr())), i32p),
                            ctypes.cast(ctypes.c_void_p(int(self.top2_s1_m.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.top2_s1_l.data_ptr())), f32p),
                            ctypes.cast(ctypes.c_void_p(int(self.out_tokens_gpu.data_ptr())), i32p),
                            ctypes.cast(ctypes.c_void_p(int(self.out_logprobs_gpu.data_ptr())), i32p),
                            num_sample,
                            self.vocab_per_rank,
                            num_splits,
                            stream_ptr,
                        )
                    )
                else:
                    err = int(
                        self._lib.raw.xengine_dcu_top2_argmax_bf16(
                            ctypes.c_void_p(int(local_logits.data_ptr())),
                            ctypes.cast(ctypes.c_void_p(int(self.out_tokens_gpu.data_ptr())), i32p),
                            ctypes.cast(ctypes.c_void_p(int(self.out_logprobs_gpu.data_ptr())), i32p),
                            num_sample,
                            self.vocab_per_rank,
                            stream_ptr,
                        )
                    )
                if err != 0:
                    raise RuntimeError(f"top2_argmax failed: hipError_t={err}")
            elif self.collectives.p2p_available and num_sample <= self.max_sample_rows:
                err = int(
                    self._lib.raw.xengine_dcu_top2_argmax_local_stats_bf16(
                        ctypes.c_void_p(int(local_logits.data_ptr())),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_s1_v1.data_ptr())), f32p),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_s1_i1.data_ptr())), i32p),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_s1_v2.data_ptr())), f32p),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_s1_i2.data_ptr())), i32p),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_s1_m.data_ptr())), f32p),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_s1_l.data_ptr())), f32p),
                        ctypes.cast(ctypes.c_void_p(int(self.top2_local_stats_gpu.data_ptr())), u32p),
                        num_sample,
                        self.vocab_per_rank,
                        self.vocab_start,
                        num_splits,
                        stream_ptr,
                    )
                )
                if err != 0:
                    raise RuntimeError(f"top2_argmax_local_stats failed: hipError_t={err}")
                merged = self.collectives.top2_argmax_merge(
                    self.top2_local_stats_gpu,
                    self.out_tokens_gpu,
                    self.out_logprobs_gpu,
                    num_sample,
                )
                if not merged:
                    self._finalize_tp_argmax_rccl(local_logits, num_sample)
            else:
                self._finalize_tp_argmax_rccl(local_logits, num_sample)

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
        if self.world_size > 1 and self.collectives.tp_group is not None:
            logits_in = local_logits
            ws_in = self.world_size
            tp_grp = self.collectives.tp_group
        elif self.world_size > 1:
            logits_list = self.collectives.all_gather(local_logits)
            logits_in = torch.cat(logits_list, dim=-1)[:, : self.cfg.vocab_size]
            ws_in = 1
            tp_grp = None
        else:
            logits_in = local_logits[:, : self.cfg.vocab_size]
            ws_in = 1
            tp_grp = None

        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=logits_in,
            count=num_sample,
            vocab_size=self.cfg.vocab_size,
            world_size=ws_in,
            tp_group=tp_grp,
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
        for t in (1, 16, 64):
            if t > self.max_step_tokens:
                continue
            self.token_ids_gpu[:t].zero_()
            self.positions_gpu[:t].copy_(torch.arange(t, dtype=torch.int32, device=self.device))
            self.vis_lens_gpu[:t].copy_(torch.arange(1, t + 1, dtype=torch.int32, device=self.device))
            self.req_slots_gpu[:t].fill_(self.dummy_slot)
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = t
            self.page_table_gpu[self.dummy_slot].fill_(self.dummy_page)
            self.prefill_seq_slots_gpu[0] = self.dummy_slot
            h = self._forward_backbone(
                rows=t,
                num_seqs=1,
                num_active_rows=t,
                is_decode=False,
                skip_collectives=True,
                prefill_uniform_len=t if t >= 64 else 0,
                prefill_all_fresh=(t >= 64),
            )
            self._sample_rows_into_argmax(h, None, 1, skip_argmax=True)
        torch.cuda.synchronize(self.device)

    def _capture_decode_graphs(self) -> None:
        if self.world_size > 1 and not self.collectives.p2p_available:
            # RCCL collectives on DTK do not support HIP Graph stream capture.
            return
        buckets = [
            b
            for b in QWEN4_DECODE_GRAPH_BUCKETS
            if b <= self.max_seqs and b <= self.max_step_tokens and b <= 128
        ]
        # Hardware/runtime invariant (DTK 26.10 / PyTorch 2.11 HIP 7.2):
        # Warm up on the dedicated capture stream and share one graph_pool across all
        # buckets so hipBLAS/hipblasLt workspaces are allocated before capture_begin().
        capture_stream = torch.cuda.Stream(device=self.device)
        graph_pool = torch.cuda.graph_pool_handle()
        for b in buckets:
            self.token_ids_gpu[:b].zero_()
            self.positions_gpu[:b].fill_(1)
            self.vis_lens_gpu[:b].fill_(2)
            self.req_slots_gpu[:b].fill_(self.dummy_slot)
            self.page_table_gpu[self.dummy_slot].fill_(self.dummy_page)
            with torch.cuda.stream(capture_stream):
                h = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h, None, b)
            capture_stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                h_g = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h_g, None, b)
            self.decode_graphs[b] = g

        if self.spec_method == "mtp" and self.verify_buckets and self.save_slot_ids_gpu is not None:
            width = self.num_spec_tokens + 1
            for vb in self.verify_buckets:
                v_rows = vb * width
                if v_rows > self.max_step_tokens or v_rows > self.max_sample_rows:
                    continue
                self.token_ids_gpu[:v_rows].zero_()
                pos_arr = torch.arange(width, dtype=torch.int32, device=self.device).repeat(vb)
                self.positions_gpu[:v_rows].copy_(pos_arr)
                self.vis_lens_gpu[:v_rows].copy_(pos_arr + 1)
                self.req_slots_gpu[:v_rows].fill_(self.dummy_slot)
                self.query_start_loc_gpu[: vb + 1].copy_(
                    torch.arange(0, v_rows + 1, width, dtype=torch.int32, device=self.device)
                )
                self.save_slot_ids_gpu[:v_rows].fill_(-1)
                self.page_table_gpu[self.dummy_slot].fill_(self.dummy_page)
                with torch.cuda.stream(capture_stream):
                    h_v = self._forward_backbone(
                        rows=v_rows,
                        num_seqs=vb,
                        num_active_rows=v_rows,
                        is_decode=False,
                        has_save_slots=True,
                        save_chunk_aligned=False,
                    )
                    self._sample_rows_into_argmax(h_v, None, v_rows)
                capture_stream.synchronize()

                vg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(vg, pool=graph_pool, stream=capture_stream):
                    h_vg = self._forward_backbone(
                        rows=v_rows,
                        num_seqs=vb,
                        num_active_rows=v_rows,
                        is_decode=False,
                        has_save_slots=True,
                        save_chunk_aligned=False,
                    )
                    self._sample_rows_into_argmax(h_vg, None, v_rows)
                self.verify_graphs[vb] = vg

        if self.mtp_drafter is not None:
            self.mtp_drafter.capture_graphs(graph_pool, capture_stream)

        capture_stream.synchronize()
        torch.cuda.synchronize(self.device)

    def _speculative_scratch_slot(self, batch_index: int, accepted: int) -> int:
        return speculative_scratch_slot(
            num_recurrent_checkpoints=self.num_recurrent_checkpoints,
            spec_slots_per_seq=self.spec_slots_per_seq,
            spec_scratch_seq_capacity=self.spec_scratch_seq_capacity,
            num_cached_recurrent_slots=self.num_cached_recurrent_slots,
            batch_index=batch_index,
            accepted=accepted,
        )

    def _plan_speculative_rollbacks(
        self, verified: list[VerifiedSequence]
    ) -> list[tuple[VerifiedSequence, int]]:
        """Atomically validate all verified sequences and resolve `(seq, scratch_slot)` pairs."""
        plan: list[tuple[VerifiedSequence, int]] = []
        for sequence in verified:
            if not (0 <= sequence.req_slot < self.max_seqs):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Invalid rollback target req_slot={sequence.req_slot} "
                    f"(expected 0..<{self.max_seqs})"
                )
            num_rows = len(sequence.rows)
            num_drafts = num_rows - 1
            num_accepted = len(sequence.accepted_tokens)
            if num_drafts == 0:
                continue
            if not (1 <= num_rows <= self.spec_slots_per_seq + 1):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Verified seq batch_index={sequence.batch_index} has "
                    f"rows={num_rows} outside 1..={self.spec_slots_per_seq + 1}"
                )
            if not (1 <= num_accepted <= num_rows):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Verified seq batch_index={sequence.batch_index} has "
                    f"accepted={num_accepted} outside 1..={num_rows}"
                )
            if num_accepted == num_rows:
                continue
            slot = self._speculative_scratch_slot(sequence.batch_index, num_accepted)
            plan.append((sequence, slot))
        return plan

    def _rollback_recurrent_states(self, verified: list[VerifiedSequence]) -> None:
        rollback_plan = self._plan_speculative_rollbacks(verified)
        if not rollback_plan:
            return
        restore_pairs = [(seq.req_slot, scratch_slot) for seq, scratch_slot in rollback_plan]
        self._restore_recurrent_checkpoints(restore_pairs)

    def _speculative_results(self, step: _LaunchedQwen4DcuStep) -> list[SeqResult]:
        assert step.token_ids_np is not None
        assert step.positions_np is not None
        assert step.slot_np is not None
        assert step.query_start_np is not None
        assert step.sample_rows_np is not None
        toks_np = self._out_tokens_np[step.parity][: step.num_out, 0]
        lps_np = self._out_logprobs_np[step.parity][: step.num_out, 0]
        verified = verify_batch(
            predictions=toks_np,
            logprob_bits=lps_np,
            token_ids=step.token_ids_np,
            sample_rows=step.sample_rows_np,
            query_start_loc=step.query_start_np,
            req_slot_ids=step.slot_np,
        )
        self._rollback_recurrent_states(verified)
        if verified:
            n_v = len(verified)
            self.slots_cpu[:n_v].numpy()[:] = np.asarray(
                [seq.req_slot for seq in verified], dtype=np.int64
            )
            self.slots_gpu[:n_v].copy_(self.slots_cpu[:n_v], non_blocking=True)
            acc_last = torch.tensor(
                [int(seq.accepted_tokens[-1]) for seq in verified],
                dtype=torch.int64,
                device=self.device,
            )
            self.slot_last_tok_gpu.index_copy_(0, self.slots_gpu[:n_v], acc_last)

        drafts: dict[int, list[int]] = {}
        if self.mtp_drafter is not None:
            drafts = self.mtp_drafter.draft(
                verified,
                token_ids=step.token_ids_np,
                positions=step.positions_np,
                req_slot_ids=step.slot_np,
                query_start_loc=step.query_start_np,
                target_hidden=self.hyper_buf,
                apc_restored_seq_indices=step.restored_seq_indices,
            )
        return seq_results(verified, drafts) if self.is_result_rank else []

    @torch.inference_mode()
    def launch(self, plan: StepPlanView, header: StepHeader) -> _LaunchedQwen4DcuStep | None:
        total_tokens = int(header.num_encoder_tokens)
        num_seqs = int(header.num_seqs)
        num_sample = int(header.num_sample_rows)
        if total_tokens == 0 or num_seqs == 0:
            return None

        parity = int(header.step_id) & 1
        self.start_events[parity].record()

        flags = int(header.flags)
        is_spec_step = int(getattr(header, "is_dspark_verify", 0)) != 0
        if is_spec_step and self.spec_method != "mtp":
            raise RuntimeError(
                "Speculative verification steps require --speculative-method mtp on Qwen4DcuStepRunner"
            )
        is_decode = bool(flags & STEP_FLAG_DECODE_ONLY) and total_tokens == num_seqs
        is_spec_verify = (
            is_spec_step
            and (not is_decode)
            and num_sample == total_tokens
            and total_tokens > num_seqs
        )
        use_dev_tok = bool(flags & STEP_FLAG_DEVICE_TOKENS) and is_decode
        is_sampling = bool(flags & STEP_FLAG_SAMPLING)
        is_penalty = bool(flags & STEP_FLAG_PENALTY)
        is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
        need_stochastic = is_sampling or is_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        seq_lens_np = plan.seq_lens(num_seqs)
        sample_rows_np = plan.sample_row_indices(num_sample)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.max_pages_per_seq]

        bucket = (
            select_qwen4_decode_bucket(num_seqs, min(self.max_seqs, 128))
            if (is_decode and self.decode_graph_enabled)
            else 0
        )
        # Decode HIP Graph eligibility is strictly orthogonal to sampling/logit-mask flags.
        use_decode_graph = (
            bucket > 0 and bucket in self.decode_graphs and num_sample == num_seqs
        )
        verify_width = self.num_spec_tokens + 1 if self.spec_method == "mtp" else 0
        seq_token_lens = q_start_np[1:] - q_start_np[:-1]
        v_bucket = (
            select_qwen4_verify_bucket(num_seqs, self.verify_graphs)
            if (
                is_spec_verify
                and self.decode_graph_enabled
                and verify_width > 1
                and int(seq_token_lens.min()) == verify_width
                and int(seq_token_lens.max()) == verify_width
            )
            else 0
        )
        use_verify_graph = v_bucket > 0 and v_bucket in self.verify_graphs
        copy_rows = (
            bucket
            if use_decode_graph
            else (v_bucket * verify_width if use_verify_graph else total_tokens)
        )

        seq_slots_np = slot_np[q_start_np[:-1]]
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
            if use_verify_graph:
                pad_seqs = v_bucket - num_seqs
                p_c[total_tokens:copy_rows] = np.tile(
                    np.arange(verify_width, dtype=np.int32), pad_seqs
                )
            else:
                p_c[total_tokens:copy_rows] = 0
        self.positions_gpu[:copy_rows].copy_(self.positions_cpu[:copy_rows], non_blocking=True)

        v_c = self.vis_lens_cpu[:copy_rows].numpy()
        if is_decode:
            v_c[:num_seqs] = seq_lens_np
        else:
            v_c[:total_tokens] = pos_np + 1
        if copy_rows > total_tokens:
            if use_verify_graph:
                v_c[total_tokens:copy_rows] = p_c[total_tokens:copy_rows] + 1
            else:
                v_c[total_tokens:copy_rows] = 2
        self.vis_lens_gpu[:copy_rows].copy_(self.vis_lens_cpu[:copy_rows], non_blocking=True)

        rs_c = self.req_slots_cpu[:copy_rows].numpy()
        rs_c[:total_tokens] = slot_np
        if copy_rows > total_tokens:
            rs_c[total_tokens:copy_rows] = self.dummy_slot
        self.req_slots_gpu[:copy_rows].copy_(self.req_slots_cpu[:copy_rows], non_blocking=True)

        pt_c = self.page_table_cpu[:max_slot_end].numpy()
        pt_c[:, :] = pt_np
        self.page_table_gpu[:max_slot_end].copy_(
            self.page_table_cpu[:max_slot_end], non_blocking=True
        )

        prefill_uniform_len = 0
        prefill_all_fresh = False
        has_any_save = False
        save_chunk_aligned = False
        wy_chunk_saves: dict[int, list[tuple[int, int]]] | None = None
        restored_seq_indices: frozenset[int] = frozenset()
        if not is_decode:
            if use_verify_graph:
                qsl_c = self.query_start_loc_cpu[: v_bucket + 1].numpy()
                qsl_c[:] = np.arange(0, copy_rows + 1, verify_width, dtype=np.int32)
                self.query_start_loc_gpu[: v_bucket + 1].copy_(
                    self.query_start_loc_cpu[: v_bucket + 1], non_blocking=True
                )
            else:
                qsl_c = self.query_start_loc_cpu[: num_seqs + 1].numpy()
                qsl_c[:] = q_start_np
                self.query_start_loc_gpu[: num_seqs + 1].copy_(
                    self.query_start_loc_cpu[: num_seqs + 1], non_blocking=True
                )
                self.prefill_seq_slots_cpu[:num_seqs].numpy()[:] = seq_slots_np.astype(np.int64)
                self.prefill_seq_slots_gpu[:num_seqs].copy_(
                    self.prefill_seq_slots_cpu[:num_seqs], non_blocking=True
                )
                if int(seq_token_lens.min()) == int(seq_token_lens.max()) and int(seq_token_lens[0]) > 0:
                    prefill_uniform_len = int(seq_token_lens[0])
                    prefill_all_fresh = bool((pos_np[q_start_np[:-1]] == 0).all())

            if (
                is_spec_verify
                and self.save_slot_ids_cpu is not None
                and self.save_slot_ids_gpu is not None
            ):
                if num_seqs > self.spec_scratch_seq_capacity:
                    raise RuntimeError(
                        f"[Spec-Scratch-01] Verify batch num_seqs={num_seqs} exceeds "
                        f"spec_scratch_seq_capacity={self.spec_scratch_seq_capacity}"
                    )
                save_dest = self.save_slot_ids_cpu[parity, :copy_rows].numpy()
                save_dest.fill(-1)
                for seq_idx in range(num_seqs):
                    begin = int(q_start_np[seq_idx])
                    end = int(q_start_np[seq_idx + 1])
                    seq_rows = end - begin
                    if not (1 <= seq_rows <= self.spec_slots_per_seq + 1):
                        raise RuntimeError(
                            f"[Spec-Scratch-01] Verify seq_idx={seq_idx} rows={seq_rows} "
                            f"outside 1..={self.spec_slots_per_seq + 1}"
                        )
                    for row in range(begin, end - 1):
                        save_dest[row] = self._speculative_scratch_slot(seq_idx, row - begin + 1)
                self.save_slot_ids_gpu[:copy_rows].copy_(
                    self.save_slot_ids_cpu[parity, :copy_rows], non_blocking=True
                )
                has_any_save = True
            elif (
                (not is_spec_verify)
                and self.num_recurrent_checkpoints > 0
                and self.save_slot_ids_cpu is not None
                and self.save_slot_ids_gpu is not None
            ):
                restore_np = plan.compressor_slot_ids(num_seqs)
                restored_seq_indices = frozenset(int(i) for i in np.flatnonzero(restore_np >= 0))
                restore_pairs = [
                    (int(seq_slots_np[i]), int(restore_np[i]))
                    for i in range(num_seqs)
                    if int(restore_np[i]) >= 0
                ]
                fresh_slots: list[int] | None = None
                if not prefill_all_fresh and prefill_uniform_len >= 64 and (prefill_uniform_len & 63) == 0:
                    fresh_slots = [
                        int(seq_slots_np[i])
                        for i in range(num_seqs)
                        if int(pos_np[int(q_start_np[i])]) == 0
                    ]
                if restore_pairs or fresh_slots:
                    self._restore_recurrent_checkpoints(restore_pairs, fresh_slots=fresh_slots)

                save_np = plan.replay_mask(total_tokens).astype(np.int32)
                save_dest = self.save_slot_ids_cpu[parity, :total_tokens].numpy()
                save_dest[:] = np.where(save_np == 0xFF, -1, save_np)
                save_positions = np.flatnonzero(save_dest >= 0)
                has_any_save = bool(save_positions.size > 0)
                if has_any_save:
                    max_ckpt = int(save_dest[save_positions].max())
                    if max_ckpt >= self.num_cached_recurrent_slots:
                        raise RuntimeError(
                            f"[APC-Save-01] Invalid save ckpt_slot={max_ckpt} "
                            f"(capacity={self.num_cached_recurrent_slots})"
                        )
                    self.save_slot_ids_gpu[:total_tokens].copy_(
                        self.save_slot_ids_cpu[parity, :total_tokens], non_blocking=True
                    )
                    seq_of_save = np.searchsorted(q_start_np, save_positions, side="right") - 1
                    rel_of_save = save_positions - q_start_np[seq_of_save]
                    save_chunk_aligned = bool(np.all((rel_of_save + 1) % 64 == 0))
                    if save_chunk_aligned and prefill_uniform_len >= 64 and (prefill_uniform_len & 63) == 0:
                        wy_chunk_saves = {}
                        for idx_i in range(int(save_positions.size)):
                            pos_idx = int(save_positions[idx_i])
                            s_idx = int(seq_of_save[idx_i])
                            rel = int(rel_of_save[idx_i])
                            c_idx = (rel + 1) // 64 - 1
                            ckpt_slot = int(save_dest[pos_idx])
                            if not (0 <= ckpt_slot < self.num_cached_recurrent_slots):
                                raise RuntimeError(
                                    f"[APC-Save-01] Invalid save ckpt_slot={ckpt_slot} "
                                    f"(capacity={self.num_cached_recurrent_slots})"
                                )
                            wy_chunk_saves.setdefault(c_idx, []).append((s_idx, ckpt_slot))

        if use_decode_graph:
            self.decode_graphs[bucket].replay()
            if need_stochastic:
                sample_slots_arr = np.asarray(
                    [int(slot_np[int(r_i)]) for r_i in sample_rows_np], dtype=np.int32
                )
                self._apply_stochastic_sampling(
                    plan=plan,
                    local_logits=self.local_logits_buf[:num_sample],
                    num_sample=num_sample,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=sample_slots_arr,
                )
        elif use_verify_graph:
            self.verify_graphs[v_bucket].replay()
            if need_stochastic:
                sample_slots_arr = np.asarray(
                    [int(slot_np[int(r_i)]) for r_i in sample_rows_np], dtype=np.int32
                )
                self._apply_stochastic_sampling(
                    plan=plan,
                    local_logits=self.local_logits_buf[:num_sample],
                    num_sample=num_sample,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=sample_slots_arr,
                )
        else:
            final_hidden = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                num_active_rows=total_tokens,
                is_decode=is_decode,
                prefill_uniform_len=prefill_uniform_len,
                prefill_all_fresh=prefill_all_fresh,
                has_save_slots=has_any_save,
                save_chunk_aligned=save_chunk_aligned,
                wy_chunk_saves=wy_chunk_saves,
            )
            if num_sample > 0:
                sr_gpu: torch.Tensor | None = None
                if not ((is_decode or is_spec_verify) and num_sample == total_tokens):
                    self.sample_rows_cpu[:num_sample].numpy()[:] = sample_rows_np
                    self.sample_rows_gpu[:num_sample].copy_(
                        self.sample_rows_cpu[:num_sample], non_blocking=True
                    )
                    sr_gpu = self.sample_rows_gpu[:num_sample]
                if need_stochastic:
                    local_logits = self._sample_rows_into_argmax(
                        final_hidden,
                        sr_gpu,
                        num_sample,
                        return_local_logits=True,
                        skip_argmax=True,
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

        sample_slots_out = [int(slot_np[int(r_i)]) for r_i in sample_rows_np]
        if num_sample > 0:
            if not is_spec_verify:
                self.slots_cpu[:num_sample].numpy()[:] = np.asarray(
                    sample_slots_out, dtype=np.int64
                )
                self.slots_gpu[:num_sample].copy_(self.slots_cpu[:num_sample], non_blocking=True)
                self.slot_last_tok_gpu.index_copy_(
                    0,
                    self.slots_gpu[:num_sample],
                    self.out_tokens_gpu[:num_sample, 0].to(torch.int64),
                )
            if self.is_result_rank or is_spec_step:
                self._out_tokens_cpu[parity][:num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self._out_logprobs_cpu[parity][:num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )

        self.end_events[parity].record()
        return _LaunchedQwen4DcuStep(
            parity=parity,
            num_out=num_sample,
            sample_slots_out=sample_slots_out,
            is_speculative=is_spec_step,
            token_ids_np=tok_np.copy() if is_spec_step else None,
            positions_np=pos_np.copy() if is_spec_step else None,
            slot_np=slot_np.copy() if is_spec_step else None,
            query_start_np=q_start_np.copy() if is_spec_step else None,
            sample_rows_np=sample_rows_np.copy() if is_spec_step else None,
            restored_seq_indices=restored_seq_indices,
        )

    @torch.inference_mode()
    def finish(self, step: _LaunchedQwen4DcuStep | None) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        outputs: list[SeqResult] = []
        if step.is_speculative:
            outputs = self._speculative_results(step)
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

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def signal_abort(self) -> None:
        return None

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if abort:
            self.signal_abort()
        self.decode_graphs.clear()
        self.verify_graphs.clear()
        if self.mtp_drafter is not None:
            self.mtp_drafter.close()
            self.mtp_drafter = None
        with contextlib.suppress(Exception):
            self.collectives.close()
        if self.tp_group is not None and dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()

    @staticmethod
    def decode_graph_buckets() -> tuple[int, ...]:
        return QWEN4_DECODE_GRAPH_BUCKETS
