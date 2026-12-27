# Copyright (c) 2026 xengine Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Explicit TP=8 BF16 runner for Qwen/Qwen3.5-35B-A3B in xengine.

Loads per-rank tensor-parallel weight slices directly from safetensors memory maps,
manages fixed-slot GatedDeltaNet recurrent/conv states plus Rust-planned 16-token paged
KV caches for the 10 full-attention layers, and captures full-40-layer CUDA Graphs across
power-of-two decode batch buckets.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import timedelta
import json
import mmap
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.graph_lifecycle import PrivateCudaCaptureStream
from evokernels.sm120.qwen35_ops import (
    fused_add_zero_centered_rmsnorm,
    get_qwen35_cuda_ext,
    linear_attn_decode_step,
    linear_attn_prefill_varlen,
    max_moe_tiles_for_rows,
    paged_gqa_decode_gated,
    paged_gqa_prefill_varlen_gated,
    qwen35_attn_prologue,
    skinny_linear,
    sparse_moe_tp8_forward,
    zero_centered_rmsnorm,
)
from evokernels.sm120.shm_allreduce import (
    ARGMAX_SHM_ABORT_OFFSET,
    HostMappedShmAllReduce,
    get_host_mapped_allreduce_extension,
)
from xengine_worker.p2p_probe import P2pTopologyReport, configure_adaptive_p2p_env
from xengine_worker.sampler import SlotPenaltyState, sample_tp8_logits
from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch
from xengine_worker.shm_bridge import (
    DECODE_GRAPH_BUCKETS,
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_PENALTY,
    STEP_FLAG_SAMPLING,
    SeqResult,
    ShmBridge,
    StepHeader,
    StepPlanView,
    select_decode_bucket,
)


@dataclass(frozen=True)
class Qwen35MoeTextConfig:
    """Validated architectural constants for Qwen3.5-35B-A3B text backbone."""

    vocab_size: int
    hidden_size: int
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
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen35MoeTextConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc: dict[str, Any] = raw.get("text_config", raw)
        rope = tc["rope_parameters"]
        layer_types = tuple(tc["layer_types"])
        cfg = cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            layer_types=layer_types,
            rms_norm_eps=float(tc["rms_norm_eps"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_theta=float(rope["rope_theta"]),
            partial_rotary_factor=float(rope["partial_rotary_factor"]),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
            num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
        )
        if (
            cfg.hidden_size != 2048
            or cfg.num_hidden_layers != 40
            or cfg.num_attention_heads != 16
            or cfg.num_key_value_heads != 2
            or cfg.head_dim != 256
            or cfg.linear_num_key_heads != 16
            or cfg.linear_key_head_dim != 128
            or cfg.linear_num_value_heads != 32
            or cfg.linear_value_head_dim != 128
            or cfg.linear_conv_kernel_dim != 4
            or cfg.num_experts != 256
            or cfg.num_experts_per_tok != 8
            or cfg.moe_intermediate_size != 512
            or cfg.shared_expert_intermediate_size != 512
            or cfg.vocab_size % 8 != 0
        ):
            raise ValueError(f"Unsupported Qwen3.5 MoE TP=8 shape profile: {cfg}")
        return cfg


@dataclass
class LinearAttnLayerWeights:
    input_norm_w: torch.Tensor
    w_qkvzba: torch.Tensor
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    gated_norm_w: torch.Tensor
    w_out_proj: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_router_shared_gu: torch.Tensor
    w_shared_down: torch.Tensor
    w_experts_gate_up: torch.Tensor
    w_experts_down: torch.Tensor
    state_layer_idx: int


@dataclass
class FullAttnLayerWeights:
    input_norm_w: torch.Tensor
    w_qkv: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    w_o_proj: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_router_shared_gu: torch.Tensor
    w_shared_down: torch.Tensor
    w_experts_gate_up: torch.Tensor
    w_experts_down: torch.Tensor
    kv_layer_idx: int


class _Tp8ArgmaxShmChannel:
    """Host-mapped SHM ring for lock-free TP=8 Top-2 `(logit, token_id)` gather."""

    def __init__(
        self,
        *,
        name: str,
        rank: int,
        world_size: int,
        device: torch.device,
        exchange_group: dist.ProcessGroup,
        max_rows_per_step: int,
    ) -> None:
        if max_rows_per_step <= 0:
            raise ValueError("max_rows_per_step must be positive")
        self.name: str = name
        self.rank: int = rank
        self.world_size: int = world_size
        self.device: torch.device = device
        self.max_rows_per_step: int = max_rows_per_step
        unaligned_bytes = 256 + 4 * 8 * (max_rows_per_step * 2) * 8
        self.total_bytes: int = (unaligned_bytes + 4095) & ~4095
        self._closed: bool = False
        self._owns_unlink: bool = False
        self._shm_path: str = f"/dev/shm/{name}"
        self._ar_ext = get_host_mapped_allreduce_extension()
        self._qwen_ext = get_qwen35_cuda_ext()

        if rank == 0:
            fd = os.open(self._shm_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, self.total_bytes)
                self._mapping = mmap.mmap(
                    fd,
                    self.total_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
            finally:
                os.close(fd)
            self._owns_unlink = True
            ctypes.memset(
                ctypes.addressof(ctypes.c_char.from_buffer(self._mapping)),
                0,
                self.total_bytes,
            )
        dist.barrier(group=exchange_group)
        if rank != 0:
            fd = os.open(self._shm_path, os.O_RDWR)
            try:
                self._mapping = mmap.mmap(
                    fd,
                    self.total_bytes,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE,
                )
            finally:
                os.close(fd)
        dist.barrier(group=exchange_group)
        if rank == 0 and self._owns_unlink:
            try:
                os.unlink(self._shm_path)
            except FileNotFoundError:
                pass
            self._owns_unlink = False

        self._host_addr: int = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
        self._dev_addr: int = self._ar_ext.register_mapped_host(
            self._host_addr, self.total_bytes
        )
        self._registered: bool = True
        self.step_counter: torch.Tensor = torch.zeros(1, dtype=torch.int64, device=device)

    def gather_argmax(
        self,
        logits: torch.Tensor,
        *,
        local_top2_vals: torch.Tensor,
        local_top2_ids: torch.Tensor,
        out_tokens: torch.Tensor,
        out_logprob_bits: torch.Tensor,
        vocab_per_rank: int,
    ) -> None:
        rows = logits.shape[0]
        stream_handle = torch.cuda.current_stream(self.device).cuda_stream
        self._qwen_ext.launch_local_top2_bf16(
            logits,
            local_top2_vals,
            local_top2_ids,
            rows,
            stream_handle,
        )
        self._qwen_ext.launch_tp8_argmax_gather_shm(
            local_top2_vals,
            local_top2_ids,
            out_tokens,
            out_logprob_bits,
            self.step_counter,
            self._dev_addr,
            rows,
            self.max_rows_per_step,
            self.rank,
            self.world_size,
            vocab_per_rank,
            stream_handle,
        )

    def reduce_local_argmax(
        self,
        local_vals: torch.Tensor,
        local_ids: torch.Tensor,
        *,
        local_top2_vals: torch.Tensor,
        local_top2_ids: torch.Tensor,
        out_tokens: torch.Tensor,
        out_logprob_bits: torch.Tensor,
        vocab_per_rank: int,
    ) -> None:
        """Merge precomputed per-rank Top-1 `(vals, local_ids)` across TP ranks via SHM.

        Top-1 exact argmax only: slot 1 is explicitly cleared to `(-1, 0)` so callers
        can never observe a synthetic cross-rank runner-up when global Top-1 and Top-2
        reside on the same rank. Never use on paths that emit Top-2 `SeqResult.runner_up_token`.
        """
        rows = int(local_ids.shape[0])
        local_top2_vals[:, 0].copy_(local_vals)
        local_top2_vals[:, 1].fill_(-float("inf"))
        local_top2_ids[:, 0].copy_(local_ids)
        # Ensure `base_tok + local_top2_ids[:, 1] == -1` so `merge_candidate` skips slot 1.
        local_top2_ids[:, 1].fill_(-1 - self.rank * vocab_per_rank)
        stream_handle = torch.cuda.current_stream(self.device).cuda_stream
        self._qwen_ext.launch_tp8_argmax_gather_shm(
            local_top2_vals,
            local_top2_ids,
            out_tokens,
            out_logprob_bits,
            self.step_counter,
            self._dev_addr,
            rows,
            self.max_rows_per_step,
            self.rank,
            self.world_size,
            vocab_per_rank,
            stream_handle,
        )
        out_tokens[:, 1].fill_(-1)
        out_logprob_bits[:, 1].zero_()

    def gather_argmax_from_top2(
        self,
        rows: int,
        *,
        local_top2_vals: torch.Tensor,
        local_top2_ids: torch.Tensor,
        out_tokens: torch.Tensor,
        out_logprob_bits: torch.Tensor,
        vocab_per_rank: int,
    ) -> None:
        stream_handle = torch.cuda.current_stream(self.device).cuda_stream
        self._qwen_ext.launch_tp8_argmax_gather_shm(
            local_top2_vals,
            local_top2_ids,
            out_tokens,
            out_logprob_bits,
            self.step_counter,
            self._dev_addr,
            rows,
            self.max_rows_per_step,
            self.rank,
            self.world_size,
            vocab_per_rank,
            stream_handle,
        )

    def signal_abort(self) -> None:
        mm = getattr(self, "_mapping", None)
        if mm is not None and not mm.closed and len(mm) >= ARGMAX_SHM_ABORT_OFFSET + 8:
            struct.pack_into("<Q", mm, ARGMAX_SHM_ABORT_OFFSET, 1)

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        if abort:
            self.signal_abort()
        torch.cuda.synchronize(self.device)
        if self._registered:
            self._ar_ext.unregister_mapped_host(self._host_addr)
            self._registered = False
        self._mapping.close()
        if self._owns_unlink:
            try:
                os.unlink(self._shm_path)
            except FileNotFoundError:
                pass
        self._closed = True


class _SafetensorShardReader:
    """Lazy safetensors slice reader so each rank only loads its 1/8 shard from mmap."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir: Path = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        raw_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
            "weight_map"
        ]
        self.weight_map: dict[str, str] = raw_map
        self.prefix: str = (
            "model.language_model."
            if "model.language_model.norm.weight" in raw_map
            else "model."
        )
        self._handles: dict[str, Any] = {}

    def get_slice(self, key: str):
        shard_name = self.weight_map[key]
        handle = self._handles.get(shard_name)
        if handle is None:
            handle = safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
            self._handles[shard_name] = handle
        return handle.get_slice(key)

    def close(self) -> None:
        self._handles.clear()


def _build_rope_caches(
    *,
    max_positions: int,
    rotary_dim: int,
    rope_theta: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    positions = torch.arange(max_positions, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    # Match Qwen3_5MoeTextRotaryEmbedding: cast cos/sin to BF16 before rotation.
    return freqs.cos().to(torch.bfloat16).contiguous(), freqs.sin().to(torch.bfloat16).contiguous()


@dataclass
class _LaunchedStep:
    """Host-side bookkeeping for a step enqueued by `Qwen35MoeStepRunner.launch`."""

    parity: int
    num_sample: int
    # Views into the step's SHM plan slot; the master does not rewrite that slot until it has
    # read this step's result.
    sample_rows_np: np.ndarray
    slot_np: np.ndarray
    token_ids_np: np.ndarray
    positions_np: np.ndarray
    query_start_np: np.ndarray
    is_speculative: bool
    restored_seq_indices: frozenset[int] = frozenset()


class Qwen35MoeStepRunner:
    """Explicit GPU step runner for Qwen/Qwen3.5-35B-A3B (`TP=8`, `bfloat16`)."""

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
        runtime_config: Any | None = None,
    ) -> None:
        self.model_dir: Path = model_dir
        self.rank: int = rank
        self.bridge: ShmBridge = bridge
        self.geometry = bridge.superblock.geometry
        self.world_size: int = self.geometry.world_size
        if self.world_size != 8:
            raise ValueError(f"Qwen35MoeStepRunner requires TP=8, got world_size={self.world_size}")
        if self.geometry.page_block_tokens != 16:
            raise ValueError(
                f"Qwen35MoeStepRunner requires page_block_tokens=16, got {self.geometry.page_block_tokens}"
            )

        torch.cuda.set_device(rank)
        self.device: torch.device = torch.device("cuda", rank)
        self.config: Qwen35MoeTextConfig = Qwen35MoeTextConfig.from_model_dir(model_dir)
        self.vocab_per_rank: int = self.config.vocab_size // 8
        self.max_seqs: int = self.geometry.max_seqs
        self.dummy_slot: int = self.max_seqs
        self.max_step_tokens: int = self.geometry.max_step_tokens
        self.max_pages_per_seq: int = self.geometry.max_pages_per_seq
        self.num_kv_pages: int = num_kv_pages
        self.dummy_page: int = num_kv_pages
        from xengine_worker.env_config import WorkerRuntimeConfig

        self.runtime_config: WorkerRuntimeConfig = (
            runtime_config if runtime_config is not None else WorkerRuntimeConfig.from_env()
        )
        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.sm120_policy_load_result,
        )
        self.spec_method: str = self.runtime_config.spec_method
        self.num_spec_tokens: int = self.runtime_config.num_spec_tokens
        if self.spec_method not in {"none", "ngram", "mtp"}:
            raise ValueError(f"Qwen3.5 does not support speculative method {self.spec_method}")
        self.mtp_drafter: Any = None

        self.p2p_report: P2pTopologyReport = configure_adaptive_p2p_env(
            rank=rank,
            world_size=self.world_size,
            device_index=rank,
            dist_init_file=dist_init_file,
        )
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{dist_init_file}",
            rank=rank,
            world_size=self.world_size,
            timeout=timedelta(seconds=300),
        )
        self.exchange_group = dist.group.WORLD
        self.nccl_group: dist.ProcessGroup | None = (
            dist.new_group(backend="nccl") if dist.is_nccl_available() else None
        )
        self.shm_ar_calls: int = 0
        self.nccl_eager_large_calls: int = 0
        self.communicator: HostMappedShmAllReduce = HostMappedShmAllReduce(
            name=allreduce_name,
            rank=rank,
            world_size=self.world_size,
            capacity_elements=self.max_step_tokens * self.config.hidden_size,
            blocks=allreduce_blocks,
            threads=allreduce_threads,
            exchange_group=self.exchange_group,
            enable_pxb_p2p=self.p2p_report.pxb_shm_enabled,
        )
        # Route M <= 1280 at H=2048 when CX8 PXB-SHM hybrid is active (or M <= 960
        # on non-P2P) plus 100% of CUDAGraph captures through `communicator`; route
        # larger eager prefill chunks (e.g. M=2048/4096) to topology-aware NCCL.
        default_ar_rows = 512 if self.communicator.pxb_enabled else 384
        self.shm_max_ar_numel: int = self.runtime_config.effective_shm_max_ar_numel(
            default_ar_rows * 5120
        )
        self.argmax_channel: _Tp8ArgmaxShmChannel = _Tp8ArgmaxShmChannel(
            name=f"{allreduce_name}_argmax",
            rank=rank,
            world_size=self.world_size,
            device=self.device,
            exchange_group=self.exchange_group,
            max_rows_per_step=max(512, self.max_step_tokens, self.max_seqs),
        )

        # Load TP=8 weight slices directly from safetensors mmap
        self.embed_weight: torch.Tensor
        self.final_norm_weight: torch.Tensor
        self.lm_head_weight: torch.Tensor
        self.layers: list[LinearAttnLayerWeights | FullAttnLayerWeights] = []
        self._load_tp8_weights()

        max_pos = max(65536, self.max_pages_per_seq * 16 + 16)
        self.cos_cache, self.sin_cache = _build_rope_caches(
            max_positions=max_pos,
            rotary_dim=64,
            rope_theta=self.config.rope_theta,
            device=self.device,
        )

        # Persistent per-slot state (+1 dummy slot so padded CUDA Graph rows never touch real slots)
        total_slots = self.max_seqs + 1
        self.conv_states: torch.Tensor = torch.zeros(
            (30, total_slots, 1024, 3), dtype=torch.bfloat16, device=self.device
        )
        self.ssm_states: torch.Tensor = torch.zeros(
            (30, total_slots, 4, 128, 128), dtype=torch.float32, device=self.device
        )
        # Optional block-boundary recurrent state checkpoints for Automatic Prefix Caching (APC).
        # Slot IDs `0..255` are conveyed via `compressor_slot_ids` (int32, -1 = none) for restore
        # and `replay_mask` (uint8, 0xFF = none) for per-row snapshot.
        self.num_recurrent_checkpoints: int = (
            self.runtime_config.num_recurrent_checkpoints
        )
        self.num_cached_recurrent_slots: int = self.num_recurrent_checkpoints + (
            self.max_seqs * 8 if self.spec_method != "none" else 0
        )
        self.cached_conv_states: torch.Tensor | None = (
            torch.zeros(
                (30, self.num_cached_recurrent_slots, 1024, 3),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.num_cached_recurrent_slots > 0
            else None
        )
        self.cached_ssm_states: torch.Tensor | None = (
            torch.zeros(
                (30, self.num_cached_recurrent_slots, 4, 128, 128),
                dtype=torch.float32,
                device=self.device,
            )
            if self.num_cached_recurrent_slots > 0
            else None
        )
        # 10 full-attention layers paged KV cache (+1 scratch page for dummy slot)
        self.k_caches: torch.Tensor = torch.zeros(
            (10, self.num_kv_pages + 1, 16, 256), dtype=torch.bfloat16, device=self.device
        )
        self.v_caches: torch.Tensor = torch.zeros(
            (10, self.num_kv_pages + 1, 16, 256), dtype=torch.bfloat16, device=self.device
        )

        # Static execution workspaces sized for max_step_tokens
        mt = self.max_step_tokens
        ms = total_slots
        sc = (
            ms
            if self.spec_method == "none"
            else max(ms, min(mt, self.max_seqs * (self.num_spec_tokens + 1)))
        )
        max_tiles = max_moe_tiles_for_rows(mt)

        self.token_ids_gpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.positions_gpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.req_slot_ids_gpu: torch.Tensor = torch.full(
            (mt,), self.dummy_slot, dtype=torch.int32, device=self.device
        )
        self.seq_lens_gpu: torch.Tensor = torch.zeros(ms, dtype=torch.int32, device=self.device)
        self.query_start_loc_gpu: torch.Tensor = torch.zeros(
            ms + 1, dtype=torch.int32, device=self.device
        )
        self.sample_rows_gpu: torch.Tensor = torch.zeros(sc, dtype=torch.int64, device=self.device)
        self.restore_slot_ids_gpu: torch.Tensor | None = (
            torch.full((ms,), -1, dtype=torch.int32, device=self.device)
            if self.num_cached_recurrent_slots > 0
            else None
        )
        self.save_slot_ids_gpu: torch.Tensor | None = (
            torch.full((mt,), -1, dtype=torch.int32, device=self.device)
            if self.num_cached_recurrent_slots > 0
            else None
        )
        # Decode inputs and the shared page table live in one packed int32 buffer so a decode
        # step uploads them with a single H2D copy:
        # [token_ids | positions | req_slot_ids | seq_lens] (max_graph_bucket each), the
        # device-token mode word (padded to 16 bytes), then the page table.
        self.max_graph_bucket: int = min(self.max_seqs, 128)
        db = self.max_graph_bucket
        self._dec_mode_offset: int = 4 * db
        self._dec_pt_offset: int = 4 * db + 4
        io_numel = self._dec_pt_offset + ms * self.max_pages_per_seq
        self.dec_io_gpu: torch.Tensor = torch.zeros(io_numel, dtype=torch.int32, device=self.device)
        # One host staging copy per step parity: the next step is staged while this step's
        # upload may still be queued behind the step before it.
        self.dec_io_cpu: torch.Tensor = torch.zeros(
            (2, io_numel), dtype=torch.int32, pin_memory=True
        )
        self.dec_token_ids_gpu: torch.Tensor = self.dec_io_gpu[0:db]
        self.dec_positions_gpu: torch.Tensor = self.dec_io_gpu[db : 2 * db]
        self.dec_req_slot_ids_gpu: torch.Tensor = self.dec_io_gpu[2 * db : 3 * db]
        self.dec_seq_lens_gpu: torch.Tensor = self.dec_io_gpu[3 * db : 4 * db]
        self.dec_mode_gpu: torch.Tensor = self.dec_io_gpu[
            self._dec_mode_offset : self._dec_mode_offset + 1
        ]
        self.page_table_gpu: torch.Tensor = self.dec_io_gpu[self._dec_pt_offset :].view(
            ms, self.max_pages_per_seq
        )
        self.dec_req_slot_ids_gpu.fill_(self.dummy_slot)
        self.page_table_gpu.fill_(self.dummy_page)
        self._dec_io_np: np.ndarray = self.dec_io_cpu.numpy()
        # Token sampled for each request slot by the latest decode step (STEP_FLAG_DEVICE_TOKENS).
        self.last_token_gpu: torch.Tensor = torch.zeros(ms, dtype=torch.int32, device=self.device)

        # Pinned H2D / D2H staging buffers
        self.token_ids_cpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.positions_cpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.req_slot_ids_cpu: torch.Tensor = torch.full(
            (mt,), self.dummy_slot, dtype=torch.int32, pin_memory=True
        )
        self.seq_lens_cpu: torch.Tensor = torch.zeros(ms, dtype=torch.int32, pin_memory=True)
        self.query_start_loc_cpu: torch.Tensor = torch.zeros(
            ms + 1, dtype=torch.int32, pin_memory=True
        )
        self.sample_rows_cpu: torch.Tensor = torch.zeros(sc, dtype=torch.int64, pin_memory=True)
        self.page_table_cpu: list[torch.Tensor] = [
            self.dec_io_cpu[p, self._dec_pt_offset :].view(ms, self.max_pages_per_seq)
            for p in range(2)
        ]
        self.dec_io_cpu[:, self._dec_pt_offset :].fill_(self.dummy_page)
        self._page_table_np: list[np.ndarray] = [t.numpy() for t in self.page_table_cpu]
        self._token_ids_np: np.ndarray = self.token_ids_cpu.numpy()
        self._positions_np: np.ndarray = self.positions_cpu.numpy()
        self._req_slot_ids_np: np.ndarray = self.req_slot_ids_cpu.numpy()
        self._seq_lens_np: np.ndarray = self.seq_lens_cpu.numpy()
        self._query_start_loc_np: np.ndarray = self.query_start_loc_cpu.numpy()
        self.restore_slot_ids_cpu: torch.Tensor | None = (
            torch.full((2, ms), -1, dtype=torch.int32, pin_memory=True)
            if self.num_cached_recurrent_slots > 0
            else None
        )
        self.save_slot_ids_cpu: torch.Tensor | None = (
            torch.full((2, mt), -1, dtype=torch.int32, pin_memory=True)
            if self.num_cached_recurrent_slots > 0
            else None
        )
        self._restore_slot_ids_np: list[np.ndarray] | None = (
            [self.restore_slot_ids_cpu[p].numpy() for p in range(2)]
            if self.restore_slot_ids_cpu is not None
            else None
        )
        self._save_slot_ids_np: list[np.ndarray] | None = (
            [self.save_slot_ids_cpu[p].numpy() for p in range(2)]
            if self.save_slot_ids_cpu is not None
            else None
        )
        # Sampled tokens and logprob bits share one buffer so rank 0 needs a single D2H copy.
        # Indexed by step parity first, like `dec_io_cpu`.
        self.out_io_cpu: torch.Tensor = torch.zeros(
            (2, 2, sc, 2), dtype=torch.int32, pin_memory=True
        )
        self.req_slots_sample_cpu: list[int] = [0] * ms

        # Activation & scratch workspaces
        self.hidden_buf: torch.Tensor = torch.empty(
            (mt, 2048), dtype=torch.bfloat16, device=self.device
        )
        self.normed_buf: torch.Tensor = torch.empty(
            (mt, 2048), dtype=torch.bfloat16, device=self.device
        )
        self.qkvzba_buf: torch.Tensor = torch.empty(
            (mt, 1544), dtype=torch.bfloat16, device=self.device
        )
        self.qkv_conv_buf: torch.Tensor = torch.empty(
            (mt, 1024), dtype=torch.bfloat16, device=self.device
        )
        self.lin_raw_out_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.bfloat16, device=self.device
        )
        self.lin_gated_out_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.bfloat16, device=self.device
        )
        self.lin_qk_norm_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.float32, device=self.device
        )
        self.qkv_attn_buf: torch.Tensor = torch.empty(
            (mt, 1536), dtype=torch.bfloat16, device=self.device
        )
        self.q_attn_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.bfloat16, device=self.device
        )
        self.gate_attn_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.bfloat16, device=self.device
        )
        self.attn_out_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.bfloat16, device=self.device
        )
        self.partial_acc_buf: torch.Tensor = torch.empty(
            (ms, 16, 512), dtype=torch.float32, device=self.device
        )
        self.partial_m_buf: torch.Tensor = torch.empty(
            (ms, 16, 2), dtype=torch.float32, device=self.device
        )
        self.partial_l_buf: torch.Tensor = torch.empty(
            (ms, 16, 2), dtype=torch.float32, device=self.device
        )
        self.proj_local_buf: torch.Tensor = torch.empty(
            (mt, 2048), dtype=torch.bfloat16, device=self.device
        )
        self.reduced_buf: torch.Tensor = torch.empty(
            (mt, 2048), dtype=torch.bfloat16, device=self.device
        )

        # MoE scratch
        self.router_shared_buf: torch.Tensor = torch.empty(
            (mt, 392), dtype=torch.bfloat16, device=self.device
        )
        self.topk_ids_buf: torch.Tensor = torch.empty(
            mt * 8, dtype=torch.int32, device=self.device
        )
        self.topk_weights_buf: torch.Tensor = torch.empty(
            mt * 8, dtype=torch.bfloat16, device=self.device
        )
        self.shared_gate_scale_buf: torch.Tensor = torch.empty(
            mt, dtype=torch.float32, device=self.device
        )
        self.shared_inter_buf: torch.Tensor = torch.empty(
            (mt, 64), dtype=torch.bfloat16, device=self.device
        )
        self.shared_out_buf: torch.Tensor = torch.empty(
            (mt, 2048), dtype=torch.bfloat16, device=self.device
        )
        self.sorted_pair_ids_buf: torch.Tensor = torch.empty(
            max_tiles * 16, dtype=torch.int32, device=self.device
        )
        self.expert_ids_per_tile_buf: torch.Tensor = torch.empty(
            max_tiles, dtype=torch.int32, device=self.device
        )
        self.num_valid_tiles_buf: torch.Tensor = torch.zeros(
            1, dtype=torch.int32, device=self.device
        )
        self.moe_inter_buf: torch.Tensor = torch.empty(
            (mt * 8, 64), dtype=torch.bfloat16, device=self.device
        )
        self.pair_out_buf: torch.Tensor = torch.empty(
            (mt * 8, 2048), dtype=torch.bfloat16, device=self.device
        )
        self.moe_out_buf: torch.Tensor = torch.empty(
            (mt, 2048), dtype=torch.bfloat16, device=self.device
        )

        # LM head + sampling buffers
        self.sample_hidden_buf: torch.Tensor = torch.empty(
            (sc, 2048), dtype=torch.bfloat16, device=self.device
        )
        self.logits_local_buf: torch.Tensor = torch.empty(
            (sc, self.vocab_per_rank), dtype=torch.bfloat16, device=self.device
        )
        self.local_max_vals_buf: torch.Tensor = torch.empty(
            (sc, 2), dtype=torch.float32, device=self.device
        )
        self.local_max_ids_buf: torch.Tensor = torch.empty(
            (sc, 2), dtype=torch.int32, device=self.device
        )
        self.out_io_gpu: torch.Tensor = torch.zeros(
            (2, sc, 2), dtype=torch.int32, device=self.device
        )
        self.out_tokens_gpu: torch.Tensor = self.out_io_gpu[0]
        self.out_logprobs_gpu: torch.Tensor = self.out_io_gpu[1]
        self.sample_temp_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.float32, pin_memory=True
        )
        self.sample_top_p_cpu: torch.Tensor = torch.ones(
            (2, ms), dtype=torch.float32, pin_memory=True
        )
        self.sample_top_k_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.int32, pin_memory=True
        )
        self.sample_seed_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.int64, pin_memory=True
        )
        self._sample_temp_np: list[np.ndarray] = [
            self.sample_temp_cpu[0].numpy(),
            self.sample_temp_cpu[1].numpy(),
        ]
        self._sample_top_p_np: list[np.ndarray] = [
            self.sample_top_p_cpu[0].numpy(),
            self.sample_top_p_cpu[1].numpy(),
        ]
        self._sample_top_k_np: list[np.ndarray] = [
            self.sample_top_k_cpu[0].numpy(),
            self.sample_top_k_cpu[1].numpy(),
        ]
        self._sample_seed_np: list[np.ndarray] = [
            self.sample_seed_cpu[0].numpy(),
            self.sample_seed_cpu[1].numpy(),
        ]
        self.sample_temp_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.float32, device=self.device
        )
        self.sample_top_p_gpu: torch.Tensor = torch.ones(
            ms, dtype=torch.float32, device=self.device
        )
        self.sample_top_k_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.int32, device=self.device
        )
        self.sample_seed_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.int64, device=self.device
        )
        self.sample_pres_pen_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.float32, pin_memory=True
        )
        self.sample_freq_pen_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.float32, pin_memory=True
        )
        self.sample_reset_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.uint8, pin_memory=True
        )
        self.sample_slots_cpu: torch.Tensor = torch.zeros(
            (2, ms), dtype=torch.int64, pin_memory=True
        )
        self._sample_pres_pen_np: list[np.ndarray] = [
            self.sample_pres_pen_cpu[0].numpy(),
            self.sample_pres_pen_cpu[1].numpy(),
        ]
        self._sample_freq_pen_np: list[np.ndarray] = [
            self.sample_freq_pen_cpu[0].numpy(),
            self.sample_freq_pen_cpu[1].numpy(),
        ]
        self._sample_reset_np: list[np.ndarray] = [
            self.sample_reset_cpu[0].numpy(),
            self.sample_reset_cpu[1].numpy(),
        ]
        self._sample_slots_np: list[np.ndarray] = [
            self.sample_slots_cpu[0].numpy(),
            self.sample_slots_cpu[1].numpy(),
        ]
        self.sample_pres_pen_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.float32, device=self.device
        )
        self.sample_freq_pen_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.float32, device=self.device
        )
        self.sample_reset_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.uint8, device=self.device
        )
        self.sample_slots_gpu: torch.Tensor = torch.zeros(
            ms, dtype=torch.int64, device=self.device
        )
        self._penalty_state: SlotPenaltyState | None = None

        self.start_events: list[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=True) for _ in range(2)
        ]
        self.end_events: list[torch.cuda.Event] = [
            torch.cuda.Event(enable_timing=True) for _ in range(2)
        ]
        self._capture_stream = PrivateCudaCaptureStream()
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        verify_width = self.num_spec_tokens + 1
        self.verify_qsl_gpu: torch.Tensor = (
            torch.arange(ms + 1, dtype=torch.int32, device=self.device) * verify_width
        )
        max_verify_rows = min(320, self.max_step_tokens, sc)
        self.verify_buckets: list[int] = (
            [
                b
                for b in DECODE_GRAPH_BUCKETS
                if b <= self.max_graph_bucket and b * verify_width <= max_verify_rows
            ]
            if self.spec_method != "none"
            else []
        )
        if self.spec_method == "mtp":
            from xengine_worker.models.qwen35_mtp import Qwen35MtpDrafter

            self.mtp_drafter = Qwen35MtpDrafter(self)
        self._warmup_and_capture_decode_graphs()
        self._register_static_audit_routes()

    def _load_tp8_weights(self) -> None:
        r = self.rank
        reader = _SafetensorShardReader(self.model_dir)
        pfx = reader.prefix

        self.embed_weight = reader.get_slice(f"{pfx}embed_tokens.weight")[:].to(
            device=self.device, dtype=torch.bfloat16, non_blocking=True
        ).contiguous()
        self.final_norm_weight = reader.get_slice(f"{pfx}norm.weight")[:].to(
            device=self.device, dtype=torch.bfloat16, non_blocking=True
        ).contiguous()
        lm_slice = reader.get_slice("lm_head.weight")[
            r * self.vocab_per_rank : (r + 1) * self.vocab_per_rank, :
        ]
        self.lm_head_weight = lm_slice.to(
            device=self.device, dtype=torch.bfloat16, non_blocking=True
        ).contiguous()

        lin_idx = 0
        kv_idx = 0
        for layer_i in range(self.config.num_hidden_layers):
            lp = f"{pfx}layers.{layer_i}."
            in_norm = reader.get_slice(f"{lp}input_layernorm.weight")[:].to(
                device=self.device, dtype=torch.bfloat16, non_blocking=True
            ).contiguous()
            post_norm = reader.get_slice(f"{lp}post_attention_layernorm.weight")[:].to(
                device=self.device, dtype=torch.bfloat16, non_blocking=True
            ).contiguous()

            # MoE weights (common across all 40 layers)
            router_w = reader.get_slice(f"{lp}mlp.gate.weight")[:].to(
                device=self.device, dtype=torch.bfloat16, non_blocking=True
            )
            sh_gate_w = reader.get_slice(f"{lp}mlp.shared_expert_gate.weight")[:].to(
                device=self.device, dtype=torch.bfloat16, non_blocking=True
            )
            sh_gate_pad = torch.zeros((8, 2048), dtype=torch.bfloat16, device=self.device)
            sh_gate_pad[0:1].copy_(sh_gate_w)
            sh_gp = reader.get_slice(f"{lp}mlp.shared_expert.gate_proj.weight")[
                r * 64 : (r + 1) * 64, :
            ].to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            sh_up = reader.get_slice(f"{lp}mlp.shared_expert.up_proj.weight")[
                r * 64 : (r + 1) * 64, :
            ].to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            w_router_shared_gu = torch.cat([router_w, sh_gate_pad, sh_gp, sh_up], dim=0).contiguous()

            w_shared_down = reader.get_slice(f"{lp}mlp.shared_expert.down_proj.weight")[
                :, r * 64 : (r + 1) * 64
            ].to(device=self.device, dtype=torch.bfloat16, non_blocking=True).contiguous()

            gu_sl = reader.get_slice(f"{lp}mlp.experts.gate_up_proj")
            eg = gu_sl[:, r * 64 : (r + 1) * 64, :].to(
                device=self.device, dtype=torch.bfloat16, non_blocking=True
            )
            eu = gu_sl[:, 512 + r * 64 : 512 + (r + 1) * 64, :].to(
                device=self.device, dtype=torch.bfloat16, non_blocking=True
            )
            w_experts_gate_up = torch.cat([eg, eu], dim=1).contiguous()
            del eg, eu

            w_experts_down = reader.get_slice(f"{lp}mlp.experts.down_proj")[
                :, :, r * 64 : (r + 1) * 64
            ].to(device=self.device, dtype=torch.bfloat16, non_blocking=True).contiguous()

            ltype = self.config.layer_types[layer_i]
            if ltype == "linear_attention":
                qkv_sl = reader.get_slice(f"{lp}linear_attn.in_proj_qkv.weight")
                lq = qkv_sl[r * 256 : (r + 1) * 256, :].to(self.device, dtype=torch.bfloat16)
                lk = qkv_sl[2048 + r * 256 : 2048 + (r + 1) * 256, :].to(
                    self.device, dtype=torch.bfloat16
                )
                lv = qkv_sl[4096 + r * 512 : 4096 + (r + 1) * 512, :].to(
                    self.device, dtype=torch.bfloat16
                )
                lz = reader.get_slice(f"{lp}linear_attn.in_proj_z.weight")[
                    r * 512 : (r + 1) * 512, :
                ].to(self.device, dtype=torch.bfloat16)
                lb = reader.get_slice(f"{lp}linear_attn.in_proj_b.weight")[
                    r * 4 : (r + 1) * 4, :
                ].to(self.device, dtype=torch.bfloat16)
                la = reader.get_slice(f"{lp}linear_attn.in_proj_a.weight")[
                    r * 4 : (r + 1) * 4, :
                ].to(self.device, dtype=torch.bfloat16)
                w_qkvzba = torch.cat([lq, lk, lv, lz, lb, la], dim=0).contiguous()

                cw_sl = reader.get_slice(f"{lp}linear_attn.conv1d.weight")
                cq = cw_sl[r * 256 : (r + 1) * 256, 0, :].to(self.device, dtype=torch.bfloat16)
                ck = cw_sl[2048 + r * 256 : 2048 + (r + 1) * 256, 0, :].to(
                    self.device, dtype=torch.bfloat16
                )
                cv = cw_sl[4096 + r * 512 : 4096 + (r + 1) * 512, 0, :].to(
                    self.device, dtype=torch.bfloat16
                )
                conv_w = torch.cat([cq, ck, cv], dim=0).contiguous()

                a_log = reader.get_slice(f"{lp}linear_attn.A_log")[r * 4 : (r + 1) * 4].to(
                    self.device, dtype=torch.float32
                ).contiguous()
                dt_bias = reader.get_slice(f"{lp}linear_attn.dt_bias")[r * 4 : (r + 1) * 4].to(
                    self.device, dtype=torch.bfloat16
                ).contiguous()
                gated_norm_w = reader.get_slice(f"{lp}linear_attn.norm.weight")[:].to(
                    self.device, dtype=torch.float32
                ).contiguous()
                w_out = reader.get_slice(f"{lp}linear_attn.out_proj.weight")[
                    :, r * 512 : (r + 1) * 512
                ].to(self.device, dtype=torch.bfloat16).contiguous()

                self.layers.append(
                    LinearAttnLayerWeights(
                        input_norm_w=in_norm,
                        w_qkvzba=w_qkvzba,
                        conv_w=conv_w,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        gated_norm_w=gated_norm_w,
                        w_out_proj=w_out,
                        post_attn_norm_w=post_norm,
                        w_router_shared_gu=w_router_shared_gu,
                        w_shared_down=w_shared_down,
                        w_experts_gate_up=w_experts_gate_up,
                        w_experts_down=w_experts_down,
                        state_layer_idx=lin_idx,
                    )
                )
                lin_idx += 1
            else:
                kv_head = r // 4
                qp = reader.get_slice(f"{lp}self_attn.q_proj.weight")[
                    r * 1024 : (r + 1) * 1024, :
                ].to(self.device, dtype=torch.bfloat16)
                kp = reader.get_slice(f"{lp}self_attn.k_proj.weight")[
                    kv_head * 256 : (kv_head + 1) * 256, :
                ].to(self.device, dtype=torch.bfloat16)
                vp = reader.get_slice(f"{lp}self_attn.v_proj.weight")[
                    kv_head * 256 : (kv_head + 1) * 256, :
                ].to(self.device, dtype=torch.bfloat16)
                w_qkv = torch.cat([qp, kp, vp], dim=0).contiguous()

                qn = reader.get_slice(f"{lp}self_attn.q_norm.weight")[:].to(
                    self.device, dtype=torch.bfloat16
                ).contiguous()
                kn = reader.get_slice(f"{lp}self_attn.k_norm.weight")[:].to(
                    self.device, dtype=torch.bfloat16
                ).contiguous()
                wo = reader.get_slice(f"{lp}self_attn.o_proj.weight")[
                    :, r * 512 : (r + 1) * 512
                ].to(self.device, dtype=torch.bfloat16).contiguous()

                self.layers.append(
                    FullAttnLayerWeights(
                        input_norm_w=in_norm,
                        w_qkv=w_qkv,
                        q_norm_w=qn,
                        k_norm_w=kn,
                        w_o_proj=wo,
                        post_attn_norm_w=post_norm,
                        w_router_shared_gu=w_router_shared_gu,
                        w_shared_down=w_shared_down,
                        w_experts_gate_up=w_experts_gate_up,
                        w_experts_down=w_experts_down,
                        kv_layer_idx=kv_idx,
                    )
                )
                kv_idx += 1

        reader.close()
        torch.cuda.synchronize(self.device)

    def _run_decode_bucket_forward(self, bucket: int) -> None:
        eps = self.config.rms_norm_eps
        sm_scale = self.config.head_dim**-0.5

        hidden = self.hidden_buf[:bucket]
        normed = self.normed_buf[:bucket]
        proj_local = self.proj_local_buf[:bucket]
        reduced = self.reduced_buf[:bucket]

        ext = get_qwen35_cuda_ext()
        stream_handle = torch.cuda.current_stream(self.device).cuda_stream
        ext.launch_decode_select_tokens(
            self.dec_token_ids_gpu,
            self.last_token_gpu,
            self.dec_req_slot_ids_gpu,
            self.dec_mode_gpu,
            bucket,
            self.max_seqs,
            stream_handle,
        )
        torch.index_select(
            self.embed_weight, 0, self.dec_token_ids_gpu[:bucket], out=hidden
        )
        zero_centered_rmsnorm(
            hidden, self.layers[0].input_norm_w, out=normed, eps=eps
        )

        for idx, lw in enumerate(self.layers):
            if isinstance(lw, LinearAttnLayerWeights):
                qkvzba = self.qkvzba_buf[:bucket]
                skinny_linear(normed, lw.w_qkvzba, out=qkvzba)
                gated = linear_attn_decode_step(
                    qkvzba,
                    self.conv_states[lw.state_layer_idx],
                    lw.conv_w,
                    lw.a_log,
                    lw.dt_bias,
                    self.ssm_states[lw.state_layer_idx],
                    lw.gated_norm_w,
                    self.dec_positions_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    qkv_conv_buf=self.qkv_conv_buf[:bucket],
                    raw_out_buf=self.lin_raw_out_buf[:bucket],
                    gated_out_buf=self.lin_gated_out_buf[:bucket],
                    num_active_rows=bucket,
                    eps=eps,
                    qk_norm_buf=self.lin_qk_norm_buf[:bucket],
                )
                torch.matmul(gated, lw.w_out_proj.t(), out=proj_local)
            else:
                qkv = self.qkv_attn_buf[:bucket]
                q_out = self.q_attn_buf[:bucket]
                gate_out = self.gate_attn_buf[:bucket]
                attn_out = self.attn_out_buf[:bucket]
                skinny_linear(normed, lw.w_qkv, out=qkv)
                qwen35_attn_prologue(
                    qkv,
                    self.dec_positions_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    self.page_table_gpu,
                    lw.q_norm_w,
                    lw.k_norm_w,
                    self.cos_cache,
                    self.sin_cache,
                    q_out=q_out,
                    gate_out=gate_out,
                    k_cache=self.k_caches[lw.kv_layer_idx],
                    v_cache=self.v_caches[lw.kv_layer_idx],
                    eps=eps,
                )
                paged_gqa_decode_gated(
                    q_out,
                    gate_out,
                    self.k_caches[lw.kv_layer_idx],
                    self.v_caches[lw.kv_layer_idx],
                    self.page_table_gpu,
                    self.dec_seq_lens_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    partial_acc=self.partial_acc_buf[:bucket],
                    partial_m=self.partial_m_buf[:bucket],
                    partial_l=self.partial_l_buf[:bucket],
                    out=attn_out,
                    num_active_seqs=bucket,
                    sm_scale=sm_scale,
                )
                torch.matmul(attn_out, lw.w_o_proj.t(), out=proj_local)

            self._all_reduce_add_norm_decode(
                proj_local,
                hidden,
                lw.post_attn_norm_w,
                normed=normed,
                reduced=reduced,
                eps=eps,
            )

            moe_local = sparse_moe_tp8_forward(
                normed,
                lw.w_router_shared_gu,
                lw.w_shared_down,
                lw.w_experts_gate_up,
                lw.w_experts_down,
                router_shared_buf=self.router_shared_buf,
                topk_ids_buf=self.topk_ids_buf,
                topk_weights_buf=self.topk_weights_buf,
                shared_gate_scale_buf=self.shared_gate_scale_buf,
                shared_inter_buf=self.shared_inter_buf,
                shared_out_buf=self.shared_out_buf,
                sorted_pair_ids_buf=self.sorted_pair_ids_buf,
                expert_ids_per_tile_buf=self.expert_ids_per_tile_buf,
                num_valid_tiles_buf=self.num_valid_tiles_buf,
                moe_inter_buf=self.moe_inter_buf,
                pair_out_buf=self.pair_out_buf,
                moe_out_buf=self.moe_out_buf,
                num_active_rows=bucket,
            )
            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < len(self.layers)
                else self.final_norm_weight
            )
            self._all_reduce_add_norm_decode(
                moe_local,
                hidden,
                next_norm_w,
                normed=normed,
                reduced=reduced,
                eps=eps,
            )

        logits = self.logits_local_buf[:bucket]
        torch.matmul(normed, self.lm_head_weight.t(), out=logits)
        self.argmax_channel.gather_argmax(
            logits,
            local_top2_vals=self.local_max_vals_buf[:bucket],
            local_top2_ids=self.local_max_ids_buf[:bucket],
            out_tokens=self.out_tokens_gpu[:bucket],
            out_logprob_bits=self.out_logprobs_gpu[:bucket],
            vocab_per_rank=self.vocab_per_rank,
        )
        ext.launch_decode_publish_tokens(
            self.last_token_gpu,
            self.dec_req_slot_ids_gpu,
            self.out_tokens_gpu,
            bucket,
            self.max_seqs,
            stream_handle,
        )

    def _all_reduce_add_norm_decode(
        self,
        input_: torch.Tensor,
        hidden: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        normed: torch.Tensor,
        reduced: torch.Tensor,
        eps: float,
    ) -> None:
        self.communicator.all_reduce_add_rmsnorm(
            input_,
            hidden,
            norm_w,
            normed_out=normed,
            eps=eps,
            zero_centered=True,
            scratch_out=reduced,
        )

    def _all_reduce_prefill(self, input_: torch.Tensor, *, output: torch.Tensor) -> None:
        if (
            self.nccl_group is not None
            and not torch.cuda.is_current_stream_capturing()
            and input_.numel() > self.shm_max_ar_numel
        ):
            if output.data_ptr() != input_.data_ptr():
                output.copy_(input_)
            dist.all_reduce(output, group=self.nccl_group)
            self.nccl_eager_large_calls += 1
            return
        self.communicator.all_reduce(input_, output=output)
        self.shm_ar_calls += 1

    def _all_reduce_add_norm_prefill(
        self,
        input_: torch.Tensor,
        hidden: torch.Tensor,
        norm_w: torch.Tensor,
        *,
        normed: torch.Tensor,
        reduced: torch.Tensor,
        eps: float,
    ) -> None:
        use_nccl_large = (
            self.nccl_group is not None
            and not torch.cuda.is_current_stream_capturing()
            and input_.numel() > self.shm_max_ar_numel
        )
        if not use_nccl_large and self.communicator.can_fuse_add_rmsnorm(input_):
            self.communicator.all_reduce_add_rmsnorm(
                input_,
                hidden,
                norm_w,
                normed_out=normed,
                eps=eps,
                zero_centered=True,
                scratch_out=reduced,
            )
            self.shm_ar_calls += 1
            return
        self._all_reduce_prefill(input_, output=reduced)
        fused_add_zero_centered_rmsnorm(
            reduced, hidden, norm_w, normed_out=normed, eps=eps
        )

    def _run_prefill_varlen_forward(
        self,
        *,
        total_tokens: int,
        num_seqs: int,
        num_sample_rows: int,
        max_q_len: int,
        qsl_gpu: torch.Tensor | None = None,
        sample_all_rows_direct: bool = False,
    ) -> None:
        eps = self.config.rms_norm_eps
        sm_scale = self.config.head_dim**-0.5

        hidden = self.hidden_buf[:total_tokens]
        normed = self.normed_buf[:total_tokens]
        proj_local = self.proj_local_buf[:total_tokens]
        reduced = self.reduced_buf[:total_tokens]
        qsl = qsl_gpu if qsl_gpu is not None else self.query_start_loc_gpu[: num_seqs + 1]

        torch.index_select(
            self.embed_weight, 0, self.token_ids_gpu[:total_tokens], out=hidden
        )
        zero_centered_rmsnorm(
            hidden, self.layers[0].input_norm_w, out=normed, eps=eps
        )

        for idx, lw in enumerate(self.layers):
            if isinstance(lw, LinearAttnLayerWeights):
                qkvzba = self.qkvzba_buf[:total_tokens]
                skinny_linear(normed, lw.w_qkvzba, out=qkvzba)
                gated = linear_attn_prefill_varlen(
                    qkvzba,
                    self.conv_states[lw.state_layer_idx],
                    lw.conv_w,
                    lw.a_log,
                    lw.dt_bias,
                    self.ssm_states[lw.state_layer_idx],
                    lw.gated_norm_w,
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    qkv_conv_buf=self.qkv_conv_buf[:total_tokens],
                    raw_out_buf=self.lin_raw_out_buf[:total_tokens],
                    gated_out_buf=self.lin_gated_out_buf[:total_tokens],
                    num_seqs=num_seqs,
                    eps=eps,
                    qk_norm_buf=self.lin_qk_norm_buf[:total_tokens],
                    cached_conv_state=(
                        self.cached_conv_states[lw.state_layer_idx]
                        if self.cached_conv_states is not None
                        else None
                    ),
                    cached_ssm_state=(
                        self.cached_ssm_states[lw.state_layer_idx]
                        if self.cached_ssm_states is not None
                        else None
                    ),
                    restore_slot_ids=(
                        self.restore_slot_ids_gpu[:num_seqs]
                        if self.restore_slot_ids_gpu is not None
                        else None
                    ),
                    save_slot_ids=(
                        self.save_slot_ids_gpu[:total_tokens]
                        if self.save_slot_ids_gpu is not None
                        else None
                    ),
                )
                torch.matmul(gated, lw.w_out_proj.t(), out=proj_local)
            else:
                qkv = self.qkv_attn_buf[:total_tokens]
                q_out = self.q_attn_buf[:total_tokens]
                gate_out = self.gate_attn_buf[:total_tokens]
                attn_out = self.attn_out_buf[:total_tokens]
                skinny_linear(normed, lw.w_qkv, out=qkv)
                qwen35_attn_prologue(
                    qkv,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    self.page_table_gpu,
                    lw.q_norm_w,
                    lw.k_norm_w,
                    self.cos_cache,
                    self.sin_cache,
                    q_out=q_out,
                    gate_out=gate_out,
                    k_cache=self.k_caches[lw.kv_layer_idx],
                    v_cache=self.v_caches[lw.kv_layer_idx],
                    eps=eps,
                )
                paged_gqa_prefill_varlen_gated(
                    q_out,
                    gate_out,
                    self.k_caches[lw.kv_layer_idx],
                    self.v_caches[lw.kv_layer_idx],
                    self.page_table_gpu,
                    qsl,
                    self.seq_lens_gpu[:num_seqs],
                    self.req_slot_ids_gpu[:total_tokens],
                    out=attn_out,
                    num_seqs=num_seqs,
                    max_q_len=max_q_len,
                    sm_scale=sm_scale,
                )
                torch.matmul(attn_out, lw.w_o_proj.t(), out=proj_local)

            self._all_reduce_add_norm_prefill(
                proj_local,
                hidden,
                lw.post_attn_norm_w,
                normed=normed,
                reduced=reduced,
                eps=eps,
            )

            moe_local = sparse_moe_tp8_forward(
                normed,
                lw.w_router_shared_gu,
                lw.w_shared_down,
                lw.w_experts_gate_up,
                lw.w_experts_down,
                router_shared_buf=self.router_shared_buf,
                topk_ids_buf=self.topk_ids_buf,
                topk_weights_buf=self.topk_weights_buf,
                shared_gate_scale_buf=self.shared_gate_scale_buf,
                shared_inter_buf=self.shared_inter_buf,
                shared_out_buf=self.shared_out_buf,
                sorted_pair_ids_buf=self.sorted_pair_ids_buf,
                expert_ids_per_tile_buf=self.expert_ids_per_tile_buf,
                num_valid_tiles_buf=self.num_valid_tiles_buf,
                moe_inter_buf=self.moe_inter_buf,
                pair_out_buf=self.pair_out_buf,
                moe_out_buf=self.moe_out_buf,
                num_active_rows=total_tokens,
            )
            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < len(self.layers)
                else self.final_norm_weight
            )
            self._all_reduce_add_norm_prefill(
                moe_local,
                hidden,
                next_norm_w,
                normed=normed,
                reduced=reduced,
                eps=eps,
            )

        if num_sample_rows > 0:
            if sample_all_rows_direct:
                sampled_normed = normed
            else:
                sampled_normed = self.sample_hidden_buf[:num_sample_rows]
                torch.index_select(
                    normed, 0, self.sample_rows_gpu[:num_sample_rows], out=sampled_normed
                )
            logits = self.logits_local_buf[:num_sample_rows]
            torch.matmul(sampled_normed, self.lm_head_weight.t(), out=logits)
            self.argmax_channel.gather_argmax(
                logits,
                local_top2_vals=self.local_max_vals_buf[:num_sample_rows],
                local_top2_ids=self.local_max_ids_buf[:num_sample_rows],
                out_tokens=self.out_tokens_gpu[:num_sample_rows],
                out_logprob_bits=self.out_logprobs_gpu[:num_sample_rows],
                vocab_per_rank=self.vocab_per_rank,
            )

    def _warmup_and_capture_decode_graphs(self) -> None:
        # Warm up all 3 Triton integer-specialization buckets (==1, >1 & %16!=0, %16==0)
        # for prefill before RuntimeLoop activates zero-recompilation enforcement.
        self.page_table_gpu.fill_(self.dummy_page)
        warm_sizes = [1, 5, 16]
        if self.spec_method != "none":
            verify_w = self.num_spec_tokens + 1
            if verify_w not in warm_sizes:
                warm_sizes.append(verify_w)
        for warm_tokens in warm_sizes:
            self.token_ids_gpu[:warm_tokens].zero_()
            self.positions_gpu[:warm_tokens].copy_(
                torch.arange(warm_tokens, dtype=torch.int32, device=self.device)
            )
            self.req_slot_ids_gpu[:warm_tokens].fill_(self.dummy_slot)
            self.seq_lens_gpu[0] = warm_tokens
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = warm_tokens
            self.sample_rows_gpu[0] = warm_tokens - 1
            self._run_prefill_varlen_forward(
                total_tokens=warm_tokens,
                num_seqs=1,
                num_sample_rows=1,
                max_q_len=warm_tokens,
            )
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.exchange_group)

        if self.nccl_group is not None:
            self.reduced_buf[:1].zero_()
            dist.all_reduce(self.reduced_buf[:1], group=self.nccl_group)
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.exchange_group)

        # Ensure `_fused_add_zero_centered_rmsnorm_kernel` is pre-compiled during init
        # even when small prefill warmups use the 1-op `shm_v5` epilogue, so large-M NCCL
        # eager prefills never trigger Triton JIT compilation at runtime (`rows` is the 1D
        # grid launch dimension and `stride_row == 2048` is constant).
        self.reduced_buf[:1].zero_()
        self.hidden_buf[:1].zero_()
        fused_add_zero_centered_rmsnorm(
            self.reduced_buf[:1],
            self.hidden_buf[:1],
            self.final_norm_weight,
            normed_out=self.normed_buf[:1],
            eps=self.config.rms_norm_eps,
        )
        torch.cuda.synchronize(self.device)

        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_graph_bucket]
        if not buckets or buckets[-1] != self.max_graph_bucket:
            buckets.append(self.max_graph_bucket)

        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = self._capture_stream.stream(self.device)
        for b in buckets:
            self.dec_token_ids_gpu[:b].zero_()
            self.dec_positions_gpu[:b].zero_()
            self.dec_req_slot_ids_gpu[:b].fill_(self.dummy_slot)
            self.dec_seq_lens_gpu[:b].zero_()
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_decode_bucket_forward(b)
            capture_stream.synchronize()
            dist.barrier(group=self.exchange_group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_decode_bucket_forward(b)
            capture_stream.synchronize()
            dist.barrier(group=self.exchange_group)
            self.decode_graphs[b] = g

        if self.verify_buckets and not self.runtime_config.disable_verify_graphs:
            width = self.num_spec_tokens + 1
            for b in self.verify_buckets:
                rows = b * width
                self.token_ids_gpu[:rows].zero_()
                self.positions_gpu[:rows].copy_(
                    torch.arange(rows, dtype=torch.int32, device=self.device) % width
                )
                self.req_slot_ids_gpu[:rows].fill_(self.dummy_slot)
                self.seq_lens_gpu[:b].fill_(width)
                if self.restore_slot_ids_gpu is not None:
                    self.restore_slot_ids_gpu[:b].fill_(-1)
                if self.save_slot_ids_gpu is not None:
                    self.save_slot_ids_gpu[:rows].fill_(-1)
                qsl_b = self.verify_qsl_gpu[: b + 1]
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        self._run_prefill_varlen_forward(
                            total_tokens=rows,
                            num_seqs=b,
                            num_sample_rows=rows,
                            max_q_len=width,
                            qsl_gpu=qsl_b,
                            sample_all_rows_direct=True,
                        )
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)

                vg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(vg, pool=graph_pool, stream=capture_stream):
                    self._run_prefill_varlen_forward(
                        total_tokens=rows,
                        num_seqs=b,
                        num_sample_rows=rows,
                        max_q_len=width,
                        qsl_gpu=qsl_b,
                        sample_all_rows_direct=True,
                    )
                capture_stream.synchronize()
                dist.barrier(group=self.exchange_group)
                self.verify_graphs[b] = vg

        if self.mtp_drafter is not None:
            self.mtp_drafter.capture_graphs(graph_pool, capture_stream)

        # Clear dummy state after capture
        self.conv_states.zero_()
        self.ssm_states.zero_()
        if self.cached_conv_states is not None:
            self.cached_conv_states.zero_()
        if self.cached_ssm_states is not None:
            self.cached_ssm_states.zero_()
        for kc in self.k_caches:
            kc.zero_()
        for vc in self.v_caches:
            vc.zero_()
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.exchange_group)

    def _copy_out_io_to_host(self, rows: int, parity: int) -> None:
        # out_io is [tokens(sc,2) | logprob_bits(sc,2)]; one contiguous prefix covers
        # all token rows plus the first `rows` logprob rows.
        n = self.out_tokens_gpu.numel() + 2 * rows
        self.out_io_cpu[parity].view(-1)[:n].copy_(
            self.out_io_gpu.view(-1)[:n], non_blocking=True
        )

    def _apply_stochastic_sampling(
        self,
        plan: StepPlanView,
        count: int,
        parity: int,
        *,
        use_penalty: bool = False,
        use_logit_mask: bool = False,
        sample_slots_np: np.ndarray | None = None,
    ) -> None:
        np.copyto(self._sample_temp_np[parity][:count], plan.temperatures(count))
        np.copyto(self._sample_top_p_np[parity][:count], plan.top_p(count))
        np.copyto(self._sample_top_k_np[parity][:count], plan.top_k(count))
        np.copyto(self._sample_seed_np[parity][:count], plan.rng_seeds(count).view(np.int64))
        self.sample_temp_gpu[:count].copy_(
            self.sample_temp_cpu[parity, :count], non_blocking=True
        )
        self.sample_top_p_gpu[:count].copy_(
            self.sample_top_p_cpu[parity, :count], non_blocking=True
        )
        self.sample_top_k_gpu[:count].copy_(
            self.sample_top_k_cpu[parity, :count], non_blocking=True
        )
        self.sample_seed_gpu[:count].copy_(
            self.sample_seed_cpu[parity, :count], non_blocking=True
        )
        penalty_state: SlotPenaltyState | None = None
        slots_gpu: torch.Tensor | None = None
        reset_gpu: torch.Tensor | None = None
        pres_gpu: torch.Tensor | None = None
        freq_gpu: torch.Tensor | None = None
        if use_penalty and sample_slots_np is not None:
            if self._penalty_state is None:
                self._penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)
            penalty_state = self._penalty_state
            np.copyto(self._sample_pres_pen_np[parity][:count], plan.presence_penalties(count))
            np.copyto(self._sample_freq_pen_np[parity][:count], plan.frequency_penalties(count))
            np.copyto(self._sample_reset_np[parity][:count], plan.penalty_reset_mask(count))
            self._sample_slots_np[parity][:count] = sample_slots_np
            self.sample_pres_pen_gpu[:count].copy_(
                self.sample_pres_pen_cpu[parity, :count], non_blocking=True
            )
            self.sample_freq_pen_gpu[:count].copy_(
                self.sample_freq_pen_cpu[parity, :count], non_blocking=True
            )
            self.sample_reset_gpu[:count].copy_(
                self.sample_reset_cpu[parity, :count], non_blocking=True
            )
            self.sample_slots_gpu[:count].copy_(
                self.sample_slots_cpu[parity, :count], non_blocking=True
            )
            slots_gpu = self.sample_slots_gpu[:count]
            reset_gpu = self.sample_reset_gpu[:count]
            pres_gpu = self.sample_pres_pen_gpu[:count]
            freq_gpu = self.sample_freq_pen_gpu[:count]
        mask_flags_gpu: torch.Tensor | None = None
        mask_bits_gpu: torch.Tensor | None = None
        if use_logit_mask:
            mask_flags_gpu = torch.from_numpy(plan.logit_mask_row_flags(count).copy()).to(
                self.device, non_blocking=True
            )
            mask_bits_gpu = torch.from_numpy(
                plan.logit_mask_bits(count).view(np.int32).copy()
            ).to(self.device, non_blocking=True)
        sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
            self.logits_local_buf[:count],
            temperatures=self.sample_temp_gpu[:count],
            top_p=self.sample_top_p_gpu[:count],
            top_k=self.sample_top_k_gpu[:count],
            rng_seeds=self.sample_seed_gpu[:count],
            tp_group=self.nccl_group,
            world_size=self.world_size,
            vocab_size=self.config.vocab_size,
            penalty_state=penalty_state,
            slots=slots_gpu,
            reset_mask=reset_gpu,
            presence_penalties=pres_gpu,
            frequency_penalties=freq_gpu,
            logit_mask_row_flags=mask_flags_gpu,
            logit_mask_bits=mask_bits_gpu,
            return_top2=True,
        )
        self.out_tokens_gpu[:count, 0].copy_(sampled)
        self.out_tokens_gpu[:count, 1].copy_(ru_toks)
        self.out_logprobs_gpu[:count, 0].copy_(sampled_lps.view(torch.int32))
        self.out_logprobs_gpu[:count, 1].copy_(ru_lps.view(torch.int32))

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def launch(self, plan: StepPlanView, header: StepHeader) -> _LaunchedStep | None:
        """Enqueue one step on the current stream without waiting for the GPU.

        Steps of different parity use separate host staging buffers, so the caller may launch
        the next step before calling `finish` on this one.
        """
        num_seqs = header.num_seqs
        total_tokens = header.num_encoder_tokens
        num_sample = header.num_sample_rows
        if total_tokens == 0 or num_seqs == 0:
            return None
        parity = header.step_id & 1

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        seq_lens_np = plan.seq_lens(num_seqs)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)
        sample_rows_np = plan.sample_row_indices(num_sample)

        is_decode = (header.flags & STEP_FLAG_DECODE_ONLY) != 0
        is_sampling = (header.flags & STEP_FLAG_SAMPLING) != 0
        is_penalty = (header.flags & STEP_FLAG_PENALTY) != 0
        is_logit_mask = (header.flags & STEP_FLAG_LOGIT_MASK) != 0
        restored_seq_indices: frozenset[int] = frozenset()
        pt_end = max_slot_end * self.max_pages_per_seq
        np.copyto(self._page_table_np[parity][:max_slot_end], pt_np)

        self.start_events[parity].record()
        if is_decode:
            bucket = select_decode_bucket(num_seqs, self.max_graph_bucket)
            db = self.max_graph_bucket
            io = self._dec_io_np[parity]
            io[0:num_seqs] = tok_np
            io[db : db + num_seqs] = pos_np
            io[2 * db : 2 * db + num_seqs] = slot_np
            io[3 * db : 3 * db + num_seqs] = seq_lens_np
            if bucket > num_seqs:
                io[num_seqs:bucket] = 0
                io[db + num_seqs : db + bucket] = 0
                io[2 * db + num_seqs : 2 * db + bucket] = self.dummy_slot
                io[3 * db + num_seqs : 3 * db + bucket] = 0
            io[self._dec_mode_offset] = 1 if header.flags & STEP_FLAG_DEVICE_TOKENS else 0
            io_end = self._dec_pt_offset + pt_end
            self.dec_io_gpu[:io_end].copy_(self.dec_io_cpu[parity, :io_end], non_blocking=True)

            self.decode_graphs[bucket].replay()
            if self.exec_auditor.enabled:
                self.exec_auditor.record_graph_step(
                    phase="decode",
                    num_tokens=num_seqs,
                    bucket=bucket,
                    used_graph=True,
                )
                ar_algo = "shm_v5_pxb" if self.communicator.pxb_enabled else "shm_v5"
                self.exec_auditor.record_collective(
                    op_name="all_reduce_decode",
                    algo_configured="shm_v5_pxb",
                    algo_executed=ar_algo,
                    payload_bytes=bucket * self.config.hidden_size * 2,
                    is_fallback=False,
                )
            if is_sampling:
                self._apply_stochastic_sampling(
                    plan,
                    num_seqs,
                    parity,
                    use_penalty=is_penalty,
                    use_logit_mask=is_logit_mask,
                    sample_slots_np=slot_np,
                )
                ext = get_qwen35_cuda_ext()
                stream_handle = torch.cuda.current_stream(self.device).cuda_stream
                ext.launch_decode_publish_tokens(
                    self.last_token_gpu,
                    self.dec_req_slot_ids_gpu,
                    self.out_tokens_gpu,
                    num_seqs,
                    self.max_seqs,
                    stream_handle,
                )
            if self.rank == 0:
                self._copy_out_io_to_host(num_seqs, parity)
        else:
            self.page_table_gpu[:max_slot_end].copy_(
                self.page_table_cpu[parity][:max_slot_end], non_blocking=True
            )
            q_lens = q_start_np[1:] - q_start_np[:-1]
            width = self.num_spec_tokens + 1
            v_bucket = (
                select_decode_bucket(num_seqs, self.verify_buckets[-1])
                if (
                    header.is_dspark_verify != 0
                    and self.verify_graphs
                    and num_seqs <= self.verify_buckets[-1]
                    and num_sample == total_tokens
                    and total_tokens == num_seqs * width
                    and bool(np.all(q_lens == width))
                )
                else 0
            )
            if v_bucket in self.verify_graphs:
                rows = v_bucket * width
                np.copyto(self._token_ids_np[:total_tokens], tok_np)
                np.copyto(self._positions_np[:total_tokens], pos_np)
                np.copyto(self._req_slot_ids_np[:total_tokens], slot_np)
                np.copyto(self._seq_lens_np[:num_seqs], seq_lens_np)
                if rows > total_tokens:
                    self._token_ids_np[total_tokens:rows] = 0
                    self._positions_np[total_tokens:rows] = (
                        np.arange(rows - total_tokens, dtype=np.int32) % width
                    )
                    self._req_slot_ids_np[total_tokens:rows] = self.dummy_slot
                    self._seq_lens_np[num_seqs:v_bucket] = width
                self.token_ids_gpu[:rows].copy_(self.token_ids_cpu[:rows], non_blocking=True)
                self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
                self.req_slot_ids_gpu[:rows].copy_(
                    self.req_slot_ids_cpu[:rows], non_blocking=True
                )
                self.seq_lens_gpu[:v_bucket].copy_(
                    self.seq_lens_cpu[:v_bucket], non_blocking=True
                )
                if (
                    self.num_cached_recurrent_slots > 0
                    and self.restore_slot_ids_cpu is not None
                    and self.save_slot_ids_cpu is not None
                    and self.restore_slot_ids_gpu is not None
                    and self.save_slot_ids_gpu is not None
                    and self._restore_slot_ids_np is not None
                    and self._save_slot_ids_np is not None
                ):
                    self._restore_slot_ids_np[parity][:v_bucket].fill(-1)
                    save_dest = self._save_slot_ids_np[parity][:rows]
                    save_dest.fill(-1)
                    for seq_idx in range(num_seqs):
                        begin = seq_idx * width
                        for rel in range(width - 1):
                            save_dest[begin + rel] = (
                                self.num_recurrent_checkpoints + seq_idx * 8 + rel
                            )
                    self.restore_slot_ids_gpu[:v_bucket].copy_(
                        self.restore_slot_ids_cpu[parity, :v_bucket], non_blocking=True
                    )
                    self.save_slot_ids_gpu[:rows].copy_(
                        self.save_slot_ids_cpu[parity, :rows], non_blocking=True
                    )
                self.verify_graphs[v_bucket].replay()
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="verify",
                        num_tokens=total_tokens,
                        bucket=v_bucket,
                        used_graph=True,
                    )
                    ar_algo = "shm_v5_pxb" if self.communicator.pxb_enabled else "shm_v5"
                    self.exec_auditor.record_collective(
                        op_name="all_reduce_verify",
                        algo_configured="shm_v5_pxb",
                        algo_executed=ar_algo,
                        payload_bytes=rows * self.config.hidden_size * 2,
                        is_fallback=False,
                    )
                # `tp8_argmax_gather_shm_kernel` in `qwen35_ops.py` merges Top-2 on ALL ranks,
                # so every rank copies its own verified tokens without any `dist.broadcast`.
                self._copy_out_io_to_host(num_sample, parity)
            else:
                np.copyto(self._token_ids_np[:total_tokens], tok_np)
                np.copyto(self._positions_np[:total_tokens], pos_np)
                np.copyto(self._req_slot_ids_np[:total_tokens], slot_np)
                np.copyto(self._seq_lens_np[:num_seqs], seq_lens_np)
                np.copyto(self._query_start_loc_np[: num_seqs + 1], q_start_np)
                if num_sample > 0:
                    self.sample_rows_cpu[:num_sample].copy_(
                        torch.from_numpy(sample_rows_np.astype(np.int64))
                    )

                self.token_ids_gpu[:total_tokens].copy_(
                    self.token_ids_cpu[:total_tokens], non_blocking=True
                )
                self.positions_gpu[:total_tokens].copy_(
                    self.positions_cpu[:total_tokens], non_blocking=True
                )
                self.req_slot_ids_gpu[:total_tokens].copy_(
                    self.req_slot_ids_cpu[:total_tokens], non_blocking=True
                )
                self.seq_lens_gpu[:num_seqs].copy_(
                    self.seq_lens_cpu[:num_seqs], non_blocking=True
                )
                self.query_start_loc_gpu[: num_seqs + 1].copy_(
                    self.query_start_loc_cpu[: num_seqs + 1], non_blocking=True
                )
                if num_sample > 0:
                    self.sample_rows_gpu[:num_sample].copy_(
                        self.sample_rows_cpu[:num_sample], non_blocking=True
                    )
                is_spec_verify = (
                    header.is_dspark_verify != 0
                    and num_sample == total_tokens
                    and total_tokens > num_seqs
                )
                if (
                    self.num_cached_recurrent_slots > 0
                    and self.restore_slot_ids_cpu is not None
                    and self.save_slot_ids_cpu is not None
                    and self.restore_slot_ids_gpu is not None
                    and self.save_slot_ids_gpu is not None
                    and self._restore_slot_ids_np is not None
                    and self._save_slot_ids_np is not None
                ):
                    save_dest = self._save_slot_ids_np[parity][:total_tokens]
                    if is_spec_verify:
                        save_dest.fill(-1)
                        self._restore_slot_ids_np[parity][:num_seqs].fill(-1)
                        for seq_idx in range(num_seqs):
                            begin = int(q_start_np[seq_idx])
                            end = int(q_start_np[seq_idx + 1])
                            for row in range(begin, end - 1):
                                save_dest[row] = (
                                    self.num_recurrent_checkpoints + seq_idx * 8 + row - begin
                                )
                    elif self.num_recurrent_checkpoints > 0:
                        restore_np = plan.compressor_slot_ids(num_seqs)
                        np.copyto(self._restore_slot_ids_np[parity][:num_seqs], restore_np)
                        restored_seq_indices = frozenset(
                            int(i) for i in np.flatnonzero(restore_np >= 0)
                        )
                        save_np = plan.replay_mask(total_tokens).astype(np.int32)
                        save_dest[:] = np.where(save_np == 0xFF, -1, save_np)
                    else:
                        self._restore_slot_ids_np[parity][:num_seqs].fill(-1)
                        save_dest.fill(-1)
                    self.restore_slot_ids_gpu[:num_seqs].copy_(
                        self.restore_slot_ids_cpu[parity, :num_seqs], non_blocking=True
                    )
                    self.save_slot_ids_gpu[:total_tokens].copy_(
                        self.save_slot_ids_cpu[parity, :total_tokens], non_blocking=True
                    )

                max_q_len = int(q_lens.max()) if num_seqs > 0 else 1
                if self.exec_auditor.enabled:
                    ph = "verify" if is_spec_verify else "prefill"
                    fb_reason = (
                        f"spec_verify_eager_seqs_{num_seqs}_tokens_{total_tokens}"
                        if is_spec_verify
                        else f"prefill_eager_tokens_{total_tokens}"
                    )
                    self.exec_auditor.record_graph_step(
                        phase=ph,
                        num_tokens=total_tokens,
                        bucket=0,
                        used_graph=False,
                        fallback_reason=fb_reason,
                    )
                    step_numel = total_tokens * self.config.hidden_size
                    used_shm = step_numel <= self.shm_max_ar_numel
                    ar_algo = (
                        ("shm_v5_pxb" if self.communicator.pxb_enabled else "shm_v5")
                        if used_shm
                        else "nccl"
                    )
                    self.exec_auditor.record_collective(
                        op_name="all_reduce_prefill",
                        algo_configured="shm_v5_pxb",
                        algo_executed=ar_algo,
                        payload_bytes=step_numel * 2,
                        is_fallback=False,
                        fallback_reason="payload_exceeds_shm_cap" if ar_algo == "nccl" else "",
                    )
                self._run_prefill_varlen_forward(
                    total_tokens=total_tokens,
                    num_seqs=num_seqs,
                    num_sample_rows=num_sample,
                    max_q_len=max_q_len,
                )
                if is_sampling and num_sample > 0:
                    self._apply_stochastic_sampling(
                        plan,
                        num_sample,
                        parity,
                        use_penalty=is_penalty,
                        use_logit_mask=is_logit_mask,
                        sample_slots_np=slot_np[sample_rows_np],
                    )
                if (self.rank == 0 or header.is_dspark_verify != 0) and num_sample > 0:
                    self._copy_out_io_to_host(num_sample, parity)

        self.end_events[parity].record()
        return _LaunchedStep(
            parity=parity,
            num_sample=num_sample,
            sample_rows_np=sample_rows_np,
            slot_np=slot_np,
            token_ids_np=tok_np,
            positions_np=pos_np,
            query_start_np=q_start_np,
            is_speculative=header.is_dspark_verify != 0,
            restored_seq_indices=restored_seq_indices,
        )

    def _rollback_recurrent_states(self, verified: list[VerifiedSequence]) -> None:
        if self.cached_conv_states is None or self.cached_ssm_states is None:
            raise RuntimeError("speculative verification requires recurrent scratch states")
        for sequence in verified:
            num_drafts = len(sequence.rows) - 1
            num_accepted = len(sequence.accepted_tokens)
            if num_drafts <= 0 or num_accepted > num_drafts:
                continue
            scratch_slot = (
                self.num_recurrent_checkpoints
                + sequence.batch_index * 8
                + num_accepted
                - 1
            )
            self.conv_states[:, sequence.req_slot].copy_(
                self.cached_conv_states[:, scratch_slot]
            )
            self.ssm_states[:, sequence.req_slot].copy_(
                self.cached_ssm_states[:, scratch_slot]
            )

    def _speculative_results(
        self, step: _LaunchedStep
    ) -> list[SeqResult]:
        sampled = self.out_io_cpu[step.parity, :, : step.num_sample].numpy()
        verified = verify_batch(
            predictions=sampled[0, :, 0],
            logprob_bits=sampled[1, :, 0],
            token_ids=step.token_ids_np,
            sample_rows=step.sample_rows_np,
            query_start_loc=step.query_start_np,
            req_slot_ids=step.slot_np,
        )
        self._rollback_recurrent_states(verified)
        drafts: dict[int, list[int]] = {}
        if self.mtp_drafter is not None:
            drafts = self.mtp_drafter.draft(
                verified,
                token_ids=step.token_ids_np,
                positions=step.positions_np,
                req_slot_ids=step.slot_np,
                query_start_loc=step.query_start_np,
                target_hidden=self.normed_buf,
                apc_restored_seq_indices=step.restored_seq_indices,
            )
        return seq_results(verified, drafts) if self.rank == 0 else []

    def finish(self, step: _LaunchedStep | None) -> tuple[list[SeqResult], int]:
        """Wait for a step from `launch` and collect rank 0's sampled tokens."""
        if step is None:
            return [], 1
        parity = step.parity
        num_sample = step.num_sample
        sample_rows_np = step.sample_rows_np
        slot_np = step.slot_np
        self.end_events[parity].synchronize()
        outputs: list[SeqResult] = []
        if step.is_speculative:
            outputs = self._speculative_results(step)
            self.end_events[parity].record()
            self.end_events[parity].synchronize()
        elif self.rank == 0 and num_sample > 0:
            toks_out = self.out_io_cpu[parity, 0, :num_sample].tolist()
            lps_out = self.out_io_cpu[parity, 1, :num_sample].tolist()
            for i in range(num_sample):
                row_idx = int(sample_rows_np[i])
                req_slot = int(slot_np[row_idx])
                outputs.append(
                    SeqResult(
                        req_slot=req_slot,
                        accepted_token=int(toks_out[i][0]),
                        accepted_logprob_bits=int(lps_out[i][0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks_out[i][1]),
                        runner_up_logprob_bits=int(lps_out[i][1]) & 0xFFFF_FFFF,
                    )
                )
        gpu_exec_us = max(
            1, int(self.start_events[parity].elapsed_time(self.end_events[parity]) * 1000.0)
        )
        return outputs, gpu_exec_us

    def signal_abort(self) -> None:
        self.argmax_channel.signal_abort()
        self.communicator.signal_abort()

    def _register_static_audit_routes(self) -> None:
        if not self.exec_auditor.enabled:
            return
        sm120 = self.runtime_config.sm120
        self.exec_auditor.record_route(
            "qwen_fused_gdn",
            "fused_gdn" if sm120.qwen_enable_fused_gdn else "unfused",
            "fused_gdn" if sm120.qwen_enable_fused_gdn else "unfused",
            phase="decode",
            is_fallback=not sm120.qwen_enable_fused_gdn,
            fallback_reason="" if sm120.qwen_enable_fused_gdn else "fused_gdn_disabled",
        )
        self.exec_auditor.record_route(
            "qwen_gdn_decode",
            sm120.qwen_gdn_decode_mode,
            sm120.qwen_gdn_decode_mode if sm120.qwen_enable_fused_gdn else "unfused",
            phase="decode",
            is_fallback=not sm120.qwen_enable_fused_gdn,
            fallback_reason="" if sm120.qwen_enable_fused_gdn else "fused_gdn_disabled",
        )
        self.exec_auditor.set_captured_buckets(sorted(self.decode_graphs.keys()))

    def close(self, *, abort: bool = False) -> None:
        if abort:
            self.signal_abort()
        elif self.exec_auditor.enabled:
            self.exec_auditor.set_captured_buckets(sorted(self.decode_graphs.keys()))
            self.exec_auditor.flush_json()
        self.decode_graphs.clear()
        self.verify_graphs.clear()
        if self.mtp_drafter is not None:
            self.mtp_drafter.close()
            self.mtp_drafter = None
        self._capture_stream.close()
        self.argmax_channel.close(abort=abort)
        self.communicator.close(abort=abort)
        self.nccl_group = None
        if not abort and dist.is_initialized():
            dist.destroy_process_group()
