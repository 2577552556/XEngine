# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=1/2/4/8 BF16 Hygon DCU BW1000 (`gfx936`) runner for Qwen3.5 MoE (`qwen3_5_moe`).

Architecture (`Qwen3_5MoeForConditionalGeneration`, e.g. `Qwen3.5-35B-A3B`):
- 40 hybrid layers: 30 x GatedDeltaNet (`linear_attention`, `conv_k=4`, `head_dim=128`, `silu` gate)
  interleaved with 10 x Full Attention (`full_attention`, gated GQA, QK zero-centered RMSNorm,
  partial NeoX RoPE `rotary_dim=64`, `head_dim=256`).
- 256-expert Top-8 BF16 MoE (`moe_intermediate_size=512`) + sigmoid-gated shared expert (`512`).
- Native Wave64 HIP C++ kernels (`dcu_qwen35_kernels.hip`, `dcu_qwen4_kernels.hip`,
  `dcu_fused_ops_kernels.hip`, `dcu_skinny_gemv_kernels.hip`, `hsw_allreduce_kernels.hip`),
  full-40-layer HIP Graph decode capture including HSW P2P AllReduce and HSW P2P Top-2 Argmax.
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
from xengine_worker.kernels_dcu.dcu_ops import (
    dcu_linear_bf16,
    dcu_rmsnorm,
)
from xengine_worker.kernels_dcu.hip_runtime import (
    current_hip_stream_ptr,
    get_dcu_kernel_library,
)
from xengine_worker.kernels_dcu.hsw_collectives import HswP2pAllReduce
from xengine_worker.models._deepseek_v41_common import stage_and_sample_stochastic_logits
from xengine_worker.sampler import SlotPenaltyState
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
from xengine_worker.spec_decode import VerifiedSequence, seq_results, verify_batch


@dataclass(frozen=True)
class Qwen35MoeDcuConfig:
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
    tie_word_embeddings: bool
    eos_token_id: int
    max_position_embeddings: int

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen35MoeDcuConfig:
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
        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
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
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tc.get("shared_expert_intermediate_size", 512)),
            tie_word_embeddings=bool(
                tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
            ),
            eos_token_id=eos_id,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )


@dataclass
class _MoeWeights:
    w_router_shared_gu: torch.Tensor
    w_router_shared_gu_t: torch.Tensor
    w_shared_down: torch.Tensor
    w_shared_down_t: torch.Tensor
    w_experts_gate_up: torch.Tensor | None
    w_experts_down: torch.Tensor | None
    w_experts_gate_up_i8: torch.Tensor | None = None
    w_experts_gate_up_scale: torch.Tensor | None = None
    w_experts_down_i8: torch.Tensor | None = None
    w_experts_down_scale: torch.Tensor | None = None


@dataclass
class _LinearLayerWeights:
    layer_idx: int
    state_idx: int
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkvzba: torch.Tensor
    w_qkvzba_t: torch.Tensor
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    gated_norm_w: torch.Tensor
    w_out_proj: torch.Tensor
    w_out_proj_t: torch.Tensor
    moe: _MoeWeights


@dataclass
class _FullLayerWeights:
    layer_idx: int
    kv_idx: int
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkv: torch.Tensor
    w_qkv_t: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    w_o_proj: torch.Tensor
    w_o_proj_t: torch.Tensor
    moe: _MoeWeights


@dataclass
class _LaunchedDcuStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_speculative: bool = False
    token_ids_np: np.ndarray | None = None
    positions_np: np.ndarray | None = None
    sample_rows_np: np.ndarray | None = None
    query_start_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    page_table_np: np.ndarray | None = None
    restored_seq_indices: frozenset[int] = frozenset()


def _build_rope_cos_sin(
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
    emb = torch.cat([freqs, freqs], dim=-1).contiguous()
    return torch.cos(emb).contiguous(), torch.sin(emb).contiguous()


class Qwen35MoeDcuStepRunner:
    """Explicit TP=1/2/4/8 BF16 Hygon DCU BW1000 (`gfx936`) runner for Qwen3.5 MoE."""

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
        if self.spec_method not in ("none", "ngram", "mtp"):
            raise RuntimeError(
                f"Speculative decoding (spec_method={runtime_config.spec_method!r}) is not yet "
                "supported on Qwen35MoeDcuStepRunner (supported: 'none', 'ngram', 'mtp')"
            )
        self.mtp_drafter: Any = None
        self.num_spec_tokens = (
            max(1, int(getattr(runtime_config, "num_spec_tokens", 0)))
            if self.spec_method != "none"
            else 0
        )
        self.dcu_config: DcuRuntimeConfig = runtime_config.dcu
        self.cfg = Qwen35MoeDcuConfig.from_model_dir(self.model_dir)
        self._closed = False

        if (
            self.cfg.hidden_size != 2048
            or self.cfg.num_experts != 256
            or self.cfg.num_experts_per_tok != 8
            or self.cfg.num_attention_heads % self.world_size != 0
            or self.cfg.linear_num_key_heads % self.world_size != 0
            or self.cfg.linear_num_value_heads % self.world_size != 0
            or self.cfg.moe_intermediate_size % self.world_size != 0
            or self.cfg.vocab_size % self.world_size != 0
        ):
            raise ValueError(
                f"Qwen3.5 MoE dims not compatible with world_size={self.world_size}: {self.cfg}"
            )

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

        # Sharded dimensions (replicate KV heads when world_size > num_key_value_heads)
        self.n_q_heads_local = self.cfg.num_attention_heads // self.world_size
        if self.world_size <= self.cfg.num_key_value_heads:
            self.n_kv_heads_local = self.cfg.num_key_value_heads // self.world_size
            self.kv_replicated = False
        else:
            if self.world_size % self.cfg.num_key_value_heads != 0:
                raise ValueError(
                    f"world_size={self.world_size} must be divisible by "
                    f"num_key_value_heads={self.cfg.num_key_value_heads}"
                )
            self.n_kv_heads_local = 1
            self.kv_replicated = True
        self.n_q_per_kv = self.n_q_heads_local // self.n_kv_heads_local
        self.qkv_group_dim = self.n_q_per_kv * 512 + 512
        self.q_out_local_dim = self.n_q_heads_local * self.cfg.head_dim

        self.n_k_heads_local = self.cfg.linear_num_key_heads // self.world_size
        self.n_v_heads_local = self.cfg.linear_num_value_heads // self.world_size
        self.gdn_q_dim_global = self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim
        self.gdn_q_dim_local = self.n_k_heads_local * self.cfg.linear_key_head_dim
        self.gdn_v_dim_local = self.n_v_heads_local * self.cfg.linear_value_head_dim
        self.gdn_conv_dim_local = self.gdn_q_dim_local * 2 + self.gdn_v_dim_local

        self.inter_local = self.cfg.moe_intermediate_size // self.world_size
        self.vocab_per_rank = self.cfg.vocab_size // self.world_size
        self.vocab_start = self.rank * self.vocab_per_rank
        self.rotary_dim = int(round(self.cfg.head_dim * self.cfg.partial_rotary_factor))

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
        self.max_sample_rows = (
            max(self.max_seqs * 8, min(self.max_step_tokens, self.max_seqs * 8))
            if self.spec_method != "none"
            else max(self.max_seqs, min(self.max_step_tokens, self.max_seqs * 2))
        )
        self.num_cached_recurrent_slots = self.num_recurrent_checkpoints + (
            self.max_seqs * 8 if self.spec_method != "none" else 0
        )
        self._has_grouped_mm = hasattr(torch, "_grouped_mm")

        self.cos_gpu, self.sin_gpu = _build_rope_cos_sin(
            self.rotary_dim, self.max_model_len + 64, self.cfg.rope_theta, self.device
        )

        self._load_all_weights()
        self._allocate_caches_and_workspaces()

        if self.spec_method == "mtp":
            from xengine_worker.models.qwen35_moe_dcu_mtp import Qwen35MoeDcuMtpDrafter

            self.mtp_drafter = Qwen35MoeDcuMtpDrafter(self)

        self.start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)

        self._warmup_prefill_kernels()

        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.decode_graph_enabled = bool(self.dcu_config.enable_hip_graph)
        if self.decode_graph_enabled:
            self._capture_decode_graphs()
            if self.spec_method != "none":
                self._capture_verify_graphs()
            if self.mtp_drafter is not None:
                self.mtp_drafter.capture_graphs()

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.dcu_policy_load_result,
        )

    def _to_gpu(self, tensor_cpu: torch.Tensor) -> torch.Tensor:
        return tensor_cpu.contiguous().to(self.device, non_blocking=False)

    def _open_weight_reader(self) -> tuple[Any, Any, Any]:
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            files: dict[str, Any] = {}
            for fname in sorted(set(wmap.values())):
                files[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")

            def has_key(name: str) -> bool:
                return (name in wmap) or (
                    name.replace("model.language_model.", "model.", 1) in wmap
                )

            def get_slice(name: str):
                if name in wmap:
                    return files[wmap[name]].get_slice(name)
                alt = name.replace("model.language_model.", "model.", 1)
                if alt in wmap:
                    return files[wmap[alt]].get_slice(alt)
                raise KeyError(f"Weight {name!r} not found in checkpoint")

            def close_reader() -> None:
                files.clear()

            return has_key, get_slice, close_reader

        single = safe_open(
            str(self.model_dir / "model.safetensors"), framework="pt", device="cpu"
        )
        avail = set(single.keys())

        def has_key(name: str) -> bool:
            return (name in avail) or (
                name.replace("model.language_model.", "model.", 1) in avail
            )

        def get_slice(name: str):
            if name in avail:
                return single.get_slice(name)
            alt = name.replace("model.language_model.", "model.", 1)
            if alt in avail:
                return single.get_slice(alt)
            raise KeyError(f"Weight {name!r} not found in checkpoint")

        def close_reader() -> None:
            return None

        return has_key, get_slice, close_reader

    def _load_moe_weights(self, has_key: Any, get_slice: Any, lpfx: str) -> _MoeWeights:
        r = self.rank
        il = self.inter_local
        c0 = r * il
        c1 = (r + 1) * il
        moe_inter_full = self.cfg.moe_intermediate_size

        router_w = self._to_gpu(get_slice(f"{lpfx}.mlp.gate.weight")[:].to(torch.bfloat16))
        sh_gate_w = self._to_gpu(
            get_slice(f"{lpfx}.mlp.shared_expert_gate.weight")[:].to(torch.bfloat16)
        )
        sh_gate_pad = torch.zeros((8, 2048), dtype=torch.bfloat16, device=self.device)
        sh_gate_pad[0:1].copy_(sh_gate_w)
        sh_gp = self._to_gpu(
            get_slice(f"{lpfx}.mlp.shared_expert.gate_proj.weight")[c0:c1, :].to(torch.bfloat16)
        )
        sh_up = self._to_gpu(
            get_slice(f"{lpfx}.mlp.shared_expert.up_proj.weight")[c0:c1, :].to(torch.bfloat16)
        )
        w_rs = torch.cat([router_w, sh_gate_pad, sh_gp, sh_up], dim=0).contiguous()
        w_sd = self._to_gpu(
            get_slice(f"{lpfx}.mlp.shared_expert.down_proj.weight")[:, c0:c1].to(torch.bfloat16)
        )

        gu_key = f"{lpfx}.mlp.experts.gate_up_proj"
        if has_key(gu_key):
            gu_sl = get_slice(gu_key)
            eg = self._to_gpu(gu_sl[:, c0:c1, :].to(torch.bfloat16))
            eu = self._to_gpu(
                gu_sl[:, moe_inter_full + c0 : moe_inter_full + c1, :].to(torch.bfloat16)
            )
            w_egu = torch.cat([eg, eu], dim=1).contiguous()
            del eg, eu
            w_edn = self._to_gpu(
                get_slice(f"{lpfx}.mlp.experts.down_proj")[:, :, c0:c1].to(torch.bfloat16)
            )
        else:
            w_egu = torch.empty((256, 2 * il, 2048), dtype=torch.bfloat16, device=self.device)
            w_edn = torch.empty((256, 2048, il), dtype=torch.bfloat16, device=self.device)
            for e_idx in range(256):
                ep = f"{lpfx}.mlp.experts.{e_idx}"
                w_egu[e_idx, :il].copy_(
                    self._to_gpu(get_slice(f"{ep}.gate_proj.weight")[c0:c1, :].to(torch.bfloat16))
                )
                w_egu[e_idx, il:].copy_(
                    self._to_gpu(get_slice(f"{ep}.up_proj.weight")[c0:c1, :].to(torch.bfloat16))
                )
                w_edn[e_idx].copy_(
                    self._to_gpu(get_slice(f"{ep}.down_proj.weight")[:, c0:c1].to(torch.bfloat16))
                )

        if self.dcu_config.moe_w8a16 and (il & 63) == 0:
            gu_scale = (
                w_egu.float().abs().amax(dim=-1).clamp(min=1e-8) / 127.0
            ).contiguous()
            w_egu_i8 = (
                (w_egu.float() / gu_scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
            ).contiguous()
            dn_scale = (
                w_edn.float().abs().amax(dim=-1).clamp(min=1e-8) / 127.0
            ).contiguous()
            w_edn_i8 = (
                (w_edn.float() / dn_scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
            ).contiguous()
            del w_egu, w_edn
            return _MoeWeights(
                w_router_shared_gu=w_rs,
                w_router_shared_gu_t=w_rs.t().contiguous(),
                w_shared_down=w_sd,
                w_shared_down_t=w_sd.t().contiguous(),
                w_experts_gate_up=None,
                w_experts_down=None,
                w_experts_gate_up_i8=w_egu_i8,
                w_experts_gate_up_scale=gu_scale,
                w_experts_down_i8=w_edn_i8,
                w_experts_down_scale=dn_scale,
            )

        return _MoeWeights(
            w_router_shared_gu=w_rs,
            w_router_shared_gu_t=w_rs.t().contiguous(),
            w_shared_down=w_sd,
            w_shared_down_t=w_sd.t().contiguous(),
            w_experts_gate_up=w_egu,
            w_experts_down=w_edn,
        )

    def _load_full_attn_layer(
        self,
        has_key: Any,
        get_slice: Any,
        lpfx: str,
        *,
        layer_idx: int,
        kv_idx: int,
    ) -> _FullLayerWeights:
        r = self.rank
        in_norm = self._to_gpu(get_slice(f"{lpfx}.input_layernorm.weight")[:].to(torch.bfloat16))
        post_norm = self._to_gpu(
            get_slice(f"{lpfx}.post_attention_layernorm.weight")[:].to(torch.bfloat16)
        )
        moe = self._load_moe_weights(has_key, get_slice, lpfx)
        apfx = f"{lpfx}.self_attn"
        q_s = get_slice(f"{apfx}.q_proj.weight")
        k_s = get_slice(f"{apfx}.k_proj.weight")
        v_s = get_slice(f"{apfx}.v_proj.weight")
        hd = self.cfg.head_dim
        if self.kv_replicated:
            ranks_per_kv = self.world_size // self.cfg.num_key_value_heads
            g_kv = r // ranks_per_kv
            q_rows_local = self.n_q_heads_local * hd * 2
            wq_g = q_s[r * q_rows_local : (r + 1) * q_rows_local]
            wk_g = k_s[g_kv * hd : (g_kv + 1) * hd]
            wv_g = v_s[g_kv * hd : (g_kv + 1) * hd]
            w_qkv = self._to_gpu(torch.cat([wq_g, wk_g, wv_g], dim=0).to(torch.bfloat16))
        else:
            q_group_rows = self.n_q_per_kv * hd * 2
            kv_start = r * self.n_kv_heads_local
            groups: list[torch.Tensor] = []
            for kh in range(self.n_kv_heads_local):
                g_kv = kv_start + kh
                groups.extend(
                    [
                        q_s[g_kv * q_group_rows : (g_kv + 1) * q_group_rows],
                        k_s[g_kv * hd : (g_kv + 1) * hd],
                        v_s[g_kv * hd : (g_kv + 1) * hd],
                    ]
                )
            w_qkv = self._to_gpu(torch.cat(groups, dim=0).to(torch.bfloat16))
        qo_l = self.q_out_local_dim
        w_o_proj = self._to_gpu(
            get_slice(f"{apfx}.o_proj.weight")[:, r * qo_l : (r + 1) * qo_l].to(torch.bfloat16)
        )
        return _FullLayerWeights(
            layer_idx=layer_idx,
            kv_idx=kv_idx,
            input_norm_w=in_norm,
            post_attn_norm_w=post_norm,
            w_qkv=w_qkv,
            w_qkv_t=w_qkv.t().contiguous(),
            q_norm_w=self._to_gpu(get_slice(f"{apfx}.q_norm.weight")[:].to(torch.bfloat16)),
            k_norm_w=self._to_gpu(get_slice(f"{apfx}.k_norm.weight")[:].to(torch.bfloat16)),
            w_o_proj=w_o_proj,
            w_o_proj_t=w_o_proj.t().contiguous(),
            moe=moe,
        )

    def _load_all_weights(self) -> None:
        has_key, get_slice, close_reader = self._open_weight_reader()
        try:
            def load_full(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
                return self._to_gpu(get_slice(name)[:].to(dtype))

            r = self.rank
            self.embed_w = load_full("model.language_model.embed_tokens.weight")
            self.final_norm_w = load_full("model.language_model.norm.weight")

            if has_key("lm_head.weight"):
                lm_slice = get_slice("lm_head.weight")[
                    self.vocab_start : self.vocab_start + self.vocab_per_rank
                ]
                self.lm_head_w = self._to_gpu(lm_slice.to(torch.bfloat16))
            else:
                self.lm_head_w = self.embed_w[
                    self.vocab_start : self.vocab_start + self.vocab_per_rank
                ].contiguous()
            self.lm_head_w_t_contig = self.lm_head_w.t().contiguous()

            self.layers: list[_LinearLayerWeights | _FullLayerWeights] = []
            lin_idx = 0
            kv_idx = 0

            for lidx in range(self.cfg.num_hidden_layers):
                lpfx = f"model.language_model.layers.{lidx}"
                if self.cfg.layer_types[lidx] == "linear_attention":
                    in_norm = load_full(f"{lpfx}.input_layernorm.weight")
                    post_norm = load_full(f"{lpfx}.post_attention_layernorm.weight")
                    moe = self._load_moe_weights(has_key, get_slice, lpfx)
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
                    w_qkvzba = self._to_gpu(
                        torch.cat([wq, wk, wv, wz, wb, wa], dim=0).to(torch.bfloat16)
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
                            w_qkvzba_t=w_qkvzba.t().contiguous(),
                            conv_w=conv_w,
                            a_log=self._to_gpu(
                                get_slice(f"{apfx}.A_log")[r * vh_l : (r + 1) * vh_l].to(
                                    torch.float32
                                )
                            ),
                            dt_bias=self._to_gpu(
                                get_slice(f"{apfx}.dt_bias")[r * vh_l : (r + 1) * vh_l].to(
                                    torch.float32
                                )
                            ),
                            gated_norm_w=load_full(f"{apfx}.norm.weight"),
                            w_out_proj=(
                                w_out_proj := self._to_gpu(
                                    get_slice(f"{apfx}.out_proj.weight")[
                                        :, r * vd_l : (r + 1) * vd_l
                                    ].to(torch.bfloat16)
                                )
                            ),
                            w_out_proj_t=w_out_proj.t().contiguous(),
                            moe=moe,
                        )
                    )
                    lin_idx += 1
                else:
                    self.layers.append(
                        self._load_full_attn_layer(
                            has_key, get_slice, lpfx, layer_idx=lidx, kv_idx=kv_idx
                        )
                    )
                    kv_idx += 1

            self.num_linear_layers = lin_idx
            self.num_full_layers = kv_idx
        finally:
            close_reader()

    def _allocate_caches_and_workspaces(self) -> None:
        dev = self.device
        max_t = self.max_step_tokens
        max_s = self.max_seqs
        h = self.cfg.hidden_size
        self.dummy_slot = max_s
        self.dummy_page = self.num_kv_pages
        num_slots = max_s + 1
        self.num_pages_alloc = self.num_kv_pages + 1

        self.k_cache = torch.zeros(
            (
                self.num_full_layers,
                self.n_kv_heads_local,
                self.num_pages_alloc,
                self.page_block_tokens,
                256,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.v_cache = torch.zeros(
            (
                self.num_full_layers,
                self.n_kv_heads_local,
                self.num_pages_alloc,
                self.page_block_tokens,
                256,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.conv_states = torch.zeros(
            (
                self.num_linear_layers,
                num_slots,
                self.gdn_conv_dim_local,
                self.cfg.linear_conv_kernel_dim - 1,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.ssm_states = torch.zeros(
            (self.num_linear_layers, num_slots, self.n_v_heads_local, 128, 128),
            dtype=torch.float32,
            device=dev,
        )
        self.cached_conv_states: torch.Tensor | None = None
        self.cached_ssm_states: torch.Tensor | None = None
        self.save_slot_ids_cpu: torch.Tensor | None = None
        self.save_slot_ids_gpu: torch.Tensor | None = None
        self._save_slot_ids_np: np.ndarray | None = None
        if self.num_cached_recurrent_slots > 0:
            n_ckpt = self.num_cached_recurrent_slots
            self.cached_conv_states = torch.zeros(
                (
                    self.num_linear_layers,
                    n_ckpt,
                    self.gdn_conv_dim_local,
                    self.cfg.linear_conv_kernel_dim - 1,
                ),
                dtype=torch.bfloat16,
                device=dev,
            )
            self.cached_ssm_states = torch.zeros(
                (self.num_linear_layers, n_ckpt, self.n_v_heads_local, 128, 128),
                dtype=torch.float32,
                device=dev,
            )
            self.save_slot_ids_cpu = torch.full(
                (2, max_t), -1, dtype=torch.int32, pin_memory=True
            )
            self._save_slot_ids_np = self.save_slot_ids_cpu.numpy()
            self.save_slot_ids_gpu = torch.full((max_t,), -1, dtype=torch.int32, device=dev)

        # Backbone workspaces
        self.hidden_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.normed_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.ar_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.sub_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        qkvzba_dim = self.gdn_conv_dim_local + self.gdn_v_dim_local + 2 * self.n_v_heads_local
        self.qkvzba_buf = torch.empty((max_t, qkvzba_dim), dtype=torch.bfloat16, device=dev)
        self.qkv_all_buf = torch.empty(
            (max_t, self.n_kv_heads_local * self.qkv_group_dim), dtype=torch.bfloat16, device=dev
        )
        self.qkv_conv_buf = torch.empty(
            (max_t, self.gdn_conv_dim_local), dtype=torch.bfloat16, device=dev
        )
        self.lin_normed_buf = torch.empty(
            (max_t, self.gdn_v_dim_local), dtype=torch.bfloat16, device=dev
        )
        self.q_buf = torch.empty((max_t, self.n_q_heads_local, 256), dtype=torch.bfloat16, device=dev)
        self.gate_buf = torch.empty(
            (max_t, self.n_q_heads_local, 256), dtype=torch.bfloat16, device=dev
        )
        self.attn_out_buf = torch.empty(
            (max_t, self.q_out_local_dim), dtype=torch.bfloat16, device=dev
        )
        self.gdn_raw_out_buf = torch.empty(
            (max_t, self.n_v_heads_local, 128), dtype=torch.float32, device=dev
        )
        self.k_pf_buf = torch.empty(
            (max_t, self.n_kv_heads_local, 256), dtype=torch.bfloat16, device=dev
        )
        self.v_pf_buf = torch.empty(
            (max_t, self.n_kv_heads_local, 256), dtype=torch.bfloat16, device=dev
        )

        # MoE workspaces
        self.router_shared_buf = torch.empty(
            (max_t, 264 + 2 * self.inter_local), dtype=torch.bfloat16, device=dev
        )
        self.topk_ids_buf = torch.empty((max_t, 8), dtype=torch.int32, device=dev)
        self.topk_weights_buf = torch.empty((max_t, 8), dtype=torch.bfloat16, device=dev)
        self.shared_gate_scale_buf = torch.empty(max_t, dtype=torch.float32, device=dev)
        self.shared_inter_buf = torch.empty(
            (max_t, self.inter_local), dtype=torch.bfloat16, device=dev
        )
        self.shared_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        self.moe_inter_buf = torch.empty(
            (max_t * 8, self.inter_local), dtype=torch.bfloat16, device=dev
        )
        self.pair_out_buf = torch.empty((max_t * 8, h), dtype=torch.bfloat16, device=dev)
        self.moe_out_buf = torch.empty((max_t, h), dtype=torch.bfloat16, device=dev)
        max_tiles_alloc = 256 + (max(128, max_t) * 8 + 15) // 16
        self.moe_sorted_pairs_buf = torch.empty(max_tiles_alloc * 16, dtype=torch.int32, device=dev)
        self.moe_expert_ids_buf = torch.empty(max_tiles_alloc, dtype=torch.int32, device=dev)
        self.moe_num_tiles_buf = torch.zeros(1, dtype=torch.int32, device=dev)
        self.moe_expert_offs_buf = torch.empty(256, dtype=torch.int32, device=dev)
        self.bmm_pair_slot_buf = torch.empty(max_t * 8, dtype=torch.int32, device=dev)
        self.bmm_overflow_pairs_buf = torch.empty(max_t * 8, dtype=torch.int32, device=dev)
        self.bmm_overflow_count_buf = torch.zeros(1, dtype=torch.int32, device=dev)
        self.max_bmm_cap = max(36, ((max_t * 8 + 255) // 256) * 2)
        bmm_cap_slots = max(max_t * 8, 256 * min(self.max_bmm_cap, 128))
        self.bmm_x_pad_flat = torch.empty((bmm_cap_slots, h), dtype=torch.bfloat16, device=dev)
        self.bmm_inter_pad_flat = torch.empty(
            (bmm_cap_slots, self.inter_local), dtype=torch.bfloat16, device=dev
        )
        if not self._has_grouped_mm:
            self.bmm_gu_pad_flat = torch.empty(
                (bmm_cap_slots, 2 * self.inter_local), dtype=torch.bfloat16, device=dev
            )
            self.bmm_dn_pad_flat = torch.empty((bmm_cap_slots, h), dtype=torch.bfloat16, device=dev)

        # WY GDN prefill workspaces
        max_wy_chunks = max(1, (max_t // 64) * self.n_v_heads_local)
        self.wy_q_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_k_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_k2_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_rhs_uw_buf = torch.empty(
            (max_wy_chunks, 64, 256), dtype=torch.bfloat16, device=dev
        )
        self.wy_uw_buf = torch.empty((max_wy_chunks, 64, 256), dtype=torch.bfloat16, device=dev)
        self.wy_q_scaled_buf = torch.empty(
            (max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev
        )
        self.wy_k_scaled_buf = torch.empty(
            (max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev
        )
        self.wy_kk_buf = torch.empty((max_wy_chunks, 64, 64), dtype=torch.bfloat16, device=dev)
        self.wy_qk_buf = torch.empty((max_wy_chunks, 64, 64), dtype=torch.bfloat16, device=dev)
        self.wy_t_buf = torch.empty((max_wy_chunks, 64, 64), dtype=torch.bfloat16, device=dev)
        self.wy_o_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_beta_buf = torch.empty((max_wy_chunks, 64), dtype=torch.float32, device=dev)
        self.wy_gcum_buf = torch.empty((max_wy_chunks, 64), dtype=torch.float32, device=dev)
        self.wy_g_decay_buf = torch.empty((max_wy_chunks,), dtype=torch.float32, device=dev)
        self.prefill_seq_slots_cpu = torch.zeros(max_s, dtype=torch.int64, pin_memory=True)
        self.prefill_seq_slots_gpu = torch.zeros(max_s, dtype=torch.int64, device=dev)

        # GQA Split-K workspaces
        self.gqa_max_splits = 16
        self.gqa_split_m_buf = torch.empty(
            (max_s, self.n_q_heads_local, self.gqa_max_splits), dtype=torch.float32, device=dev
        )
        self.gqa_split_l_buf = torch.empty(
            (max_s, self.n_q_heads_local, self.gqa_max_splits), dtype=torch.float32, device=dev
        )
        self.gqa_split_acc_buf = torch.empty(
            (max_s, self.n_q_heads_local, self.gqa_max_splits, 256),
            dtype=torch.float32,
            device=dev,
        )

        # Top-2 Argmax workspaces
        self.top2_max_splits = 64
        self.top2_s1_v1 = torch.empty(
            (self.max_sample_rows, self.top2_max_splits), dtype=torch.float32, device=dev
        )
        self.top2_s1_i1 = torch.empty(
            (self.max_sample_rows, self.top2_max_splits), dtype=torch.int32, device=dev
        )
        self.top2_s1_v2 = torch.empty(
            (self.max_sample_rows, self.top2_max_splits), dtype=torch.float32, device=dev
        )
        self.top2_s1_i2 = torch.empty(
            (self.max_sample_rows, self.top2_max_splits), dtype=torch.int32, device=dev
        )
        self.top2_s1_m = torch.empty(
            (self.max_sample_rows, self.top2_max_splits), dtype=torch.float32, device=dev
        )
        self.top2_s1_l = torch.empty(
            (self.max_sample_rows, self.top2_max_splits), dtype=torch.float32, device=dev
        )
        self.top2_local_stats_gpu = torch.empty(
            (self.max_sample_rows, 6), dtype=torch.uint32, device=dev
        )

        # Pinned CPU + device step metadata
        self.token_ids_cpu = torch.zeros(max_t, dtype=torch.int64, pin_memory=True)
        self.token_ids_gpu = torch.zeros(max_t, dtype=torch.int64, device=dev)
        self.positions_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.positions_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.req_slots_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.req_slots_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.slot_mapping_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.slot_mapping_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.row_seq_ids_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.row_seq_ids_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
        self.query_start_loc_cpu = torch.zeros(max_s + 1, dtype=torch.int32, pin_memory=True)
        self.query_start_loc_gpu = torch.zeros(max_s + 1, dtype=torch.int32, device=dev)
        self.seq_lens_cpu = torch.zeros(max_s, dtype=torch.int32, pin_memory=True)
        self.seq_lens_gpu = torch.zeros(max_s, dtype=torch.int32, device=dev)
        self.block_table_cpu = torch.zeros(
            (max_s, self.max_pages_per_seq), dtype=torch.int32, pin_memory=True
        )
        self.block_table_gpu = torch.zeros(
            (max_s, self.max_pages_per_seq), dtype=torch.int32, device=dev
        )
        self.sample_rows_cpu = torch.zeros(self.max_sample_rows, dtype=torch.int64, pin_memory=True)
        self.sample_rows_gpu = torch.zeros(self.max_sample_rows, dtype=torch.int64, device=dev)
        self.slots_cpu = torch.zeros(max_s, dtype=torch.int64, pin_memory=True)
        self.slots_gpu = torch.zeros(max_s, dtype=torch.int64, device=dev)
        self.slot_last_tok_gpu = torch.zeros(num_slots, dtype=torch.int64, device=dev)

        self.local_logits_buf = torch.empty(
            (self.max_sample_rows, self.vocab_per_rank), dtype=torch.bfloat16, device=dev
        )
        self.out_tokens_gpu = torch.zeros((self.max_sample_rows, 2), dtype=torch.int32, device=dev)
        self.out_logprobs_gpu = torch.zeros(
            (self.max_sample_rows, 2), dtype=torch.int32, device=dev
        )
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

    def _restore_recurrent_checkpoints(self, restore_pairs: list[tuple[int, int]]) -> None:
        """Restore GDN conv/SSM recurrent states from APC checkpoints into live slots."""
        if not restore_pairs:
            return
        if self.cached_conv_states is None or self.cached_ssm_states is None:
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

    def _rollback_recurrent_states(self, verified: list[VerifiedSequence]) -> None:
        if self.cached_conv_states is None or self.cached_ssm_states is None:
            raise RuntimeError("speculative verification requires recurrent scratch states")
        for sequence in verified:
            num_drafts = len(sequence.rows) - 1
            num_accepted = len(sequence.accepted_tokens)
            if num_drafts <= 0 or num_accepted > num_drafts:
                continue
            scratch_slot = (
                self.num_recurrent_checkpoints + sequence.batch_index * 8 + num_accepted - 1
            )
            self.conv_states[:, sequence.req_slot].copy_(self.cached_conv_states[:, scratch_slot])
            self.ssm_states[:, sequence.req_slot].copy_(self.cached_ssm_states[:, scratch_slot])

    def _all_reduce(self, tensor: torch.Tensor, *, skip_collectives: bool = False) -> torch.Tensor:
        if self.world_size <= 1 or skip_collectives:
            return tensor
        return self.collectives.all_reduce(tensor, out=self.ar_out_buf[: tensor.shape[0]])

    def _run_gdn_prefill_wy(
        self,
        layer: _LinearLayerWeights,
        qkvzba: torch.Tensor,
        ssm_st: torch.Tensor,
        *,
        num_seqs: int,
        seq_len: int,
        all_fresh: bool,
        stream_ptr: ctypes.c_void_p,
    ) -> None:
        assert self._lib is not None
        raw = self._lib.raw
        f32p = ctypes.POINTER(ctypes.c_float)
        n_v = self.n_v_heads_local
        num_chunks = seq_len // 64
        bh = num_seqs * n_v
        total_chunks = bh * num_chunks
        total_rows = num_seqs * seq_len
        stride_qkvzba = int(qkvzba.shape[1])

        q_c = self.wy_q_buf[:total_chunks]
        k_c = self.wy_k_buf[:total_chunks]
        k_c2 = self.wy_k2_buf[:total_chunks]
        rhs_uw = self.wy_rhs_uw_buf[:total_chunks]
        uw_c = self.wy_uw_buf[:total_chunks]
        q_sc = self.wy_q_scaled_buf[:total_chunks]
        k_sc = self.wy_k_scaled_buf[:total_chunks]
        kk_c = self.wy_kk_buf[:total_chunks]
        qk_c = self.wy_qk_buf[:total_chunks]
        t_c = self.wy_t_buf[:total_chunks]
        o_c = self.wy_o_buf[:total_chunks]
        beta_c = self.wy_beta_buf[:total_chunks]
        gcum_c = self.wy_gcum_buf[:total_chunks]
        g_dec_c = self.wy_g_decay_buf[:total_chunks]

        err = int(
            raw.xengine_dcu_qwen35_gdn_wy_prep_64_bf16(
                ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                ctypes.c_void_p(int(qkvzba.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(layer.a_log.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(layer.dt_bias.data_ptr())), f32p),
                ctypes.c_void_p(int(q_c.data_ptr())),
                ctypes.c_void_p(int(k_c.data_ptr())),
                ctypes.c_void_p(int(rhs_uw.data_ptr())),
                ctypes.c_void_p(int(q_sc.data_ptr())),
                ctypes.c_void_p(int(k_sc.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(beta_c.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(gcum_c.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(g_dec_c.data_ptr())), f32p),
                stride_qkvzba,
                self.n_k_heads_local,
                n_v,
                num_seqs,
                seq_len,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"gdn_wy_prep_64 failed: hipError_t={err}")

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

        torch.bmm(t_c, rhs_uw, out=uw_c)

        uw_v = uw_c.view(bh, num_chunks, 64, 256)
        q_sc_v = q_sc.view(bh, num_chunks, 64, 128)
        k_sc_v = k_sc.view(bh, num_chunks, 64, 128)
        qk_v = qk_c.view(bh, num_chunks, 64, 64)
        o_v = o_c.view(bh, num_chunks, 64, 128)

        seq_slots_g = self.prefill_seq_slots_gpu[:num_seqs]
        s = torch.empty((bh, 128, 128), dtype=torch.float32, device=self.device)
        s_bf16 = torch.empty((bh, 128, 128), dtype=torch.bfloat16, device=self.device)
        ds_bf16 = torch.empty((bh, 128, 128), dtype=torch.bfloat16, device=self.device)
        u_buf = torch.empty((bh, 64, 128), dtype=torch.bfloat16, device=self.device)
        o_buf = torch.empty((bh, 64, 128), dtype=torch.bfloat16, device=self.device)
        g_dec_2d = g_dec_c.view(bh, num_chunks)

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
                bh,
                num_chunks,
                1,
                stream_ptr,
            )
            start_c = 1
        else:
            s.copy_(ssm_st.index_select(0, seq_slots_g).reshape(bh, 128, 128))
            s_bf16.copy_(s)
            start_c = 0

        for c in range(start_c, num_chunks):
            s_bf16_t = s_bf16.transpose(1, 2)
            u_buf.copy_(uw_v[:, c, :, :128])
            torch.baddbmm(u_buf, uw_v[:, c, :, 128:], s_bf16_t, beta=1.0, alpha=-1.0, out=u_buf)
            torch.bmm(q_sc_v[:, c], s_bf16_t, out=o_buf)
            o_buf.baddbmm_(qk_v[:, c], u_buf)
            o_v[:, c].copy_(o_buf)
            torch.bmm(u_buf.transpose(1, 2), k_sc_v[:, c], out=ds_bf16)
            g_ptr_c = ctypes.cast(ctypes.c_void_p(int(g_dec_2d.data_ptr()) + c * 4), f32p)
            raw.xengine_dcu_qwen35_wy_state_update_f32_bf16(
                ctypes.cast(ctypes.c_void_p(int(s.data_ptr())), f32p),
                ctypes.c_void_p(int(ds_bf16.data_ptr())),
                g_ptr_c,
                ctypes.c_void_p(int(s_bf16.data_ptr()) if c + 1 < num_chunks else 0),
                bh,
                num_chunks,
                0,
                stream_ptr,
            )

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
                0,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"gated_rmsnorm_wy failed: hipError_t={err}")

    def _run_moe_forward(
        self,
        normed: torch.Tensor,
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
        if 16 <= rows <= 4096:
            torch.mm(normed, moe.w_router_shared_gu_t, out=rs)
        else:
            dcu_linear_bf16(normed, moe.w_router_shared_gu, dcu_config=self.dcu_config, out=rs)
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

        if rows > 8:
            torch.mm(
                self.shared_inter_buf[:rows],
                moe.w_shared_down_t,
                out=self.shared_out_buf[:rows],
            )
        else:
            dcu_linear_bf16(
                self.shared_inter_buf[:rows],
                moe.w_shared_down,
                dcu_config=self.dcu_config,
                out=self.shared_out_buf[:rows],
            )

        if moe.w_experts_gate_up_i8 is not None:
            assert (
                moe.w_experts_gate_up_scale is not None
                and moe.w_experts_down_i8 is not None
                and moe.w_experts_down_scale is not None
            )
            if rows <= 16:
                err = int(
                    raw.xengine_dcu_qwen4_moe_decode_w8a16(
                        ctypes.c_void_p(int(normed.data_ptr())),
                        ctypes.c_void_p(int(moe.w_experts_gate_up_i8.data_ptr())),
                        ctypes.cast(
                            ctypes.c_void_p(int(moe.w_experts_gate_up_scale.data_ptr())), f32p
                        ),
                        ctypes.c_void_p(int(moe.w_experts_down_i8.data_ptr())),
                        ctypes.cast(
                            ctypes.c_void_p(int(moe.w_experts_down_scale.data_ptr())), f32p
                        ),
                        ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                        ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                        ctypes.c_void_p(int(self.shared_out_buf.data_ptr())),
                        ctypes.cast(
                            ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p
                        ),
                        ctypes.c_void_p(int(self.moe_inter_buf.data_ptr())),
                        ctypes.c_void_p(int(self.moe_out_buf.data_ptr())),
                        self.inter_local,
                        rows,
                        num_active_rows,
                        stream_ptr,
                    )
                )
                if err != 0:
                    raise RuntimeError(f"qwen4_moe_decode_w8a16 failed: hipError_t={err}")
            else:
                num_pairs = rows * 8
                max_tiles = num_pairs if num_pairs < 256 else (256 + (num_pairs + 15) // 16)
                err = int(
                    raw.xengine_dcu_qwen4_moe_tiled_w8a16(
                        ctypes.c_void_p(int(normed.data_ptr())),
                        ctypes.c_void_p(int(moe.w_experts_gate_up_i8.data_ptr())),
                        ctypes.cast(
                            ctypes.c_void_p(int(moe.w_experts_gate_up_scale.data_ptr())), f32p
                        ),
                        ctypes.c_void_p(int(moe.w_experts_down_i8.data_ptr())),
                        ctypes.cast(
                            ctypes.c_void_p(int(moe.w_experts_down_scale.data_ptr())), f32p
                        ),
                        ctypes.cast(ctypes.c_void_p(int(self.topk_ids_buf.data_ptr())), i32p),
                        ctypes.c_void_p(int(self.topk_weights_buf.data_ptr())),
                        ctypes.c_void_p(int(self.shared_out_buf.data_ptr())),
                        ctypes.cast(
                            ctypes.c_void_p(int(self.shared_gate_scale_buf.data_ptr())), f32p
                        ),
                        ctypes.cast(
                            ctypes.c_void_p(int(self.moe_sorted_pairs_buf.data_ptr())), i32p
                        ),
                        ctypes.cast(
                            ctypes.c_void_p(int(self.moe_expert_ids_buf.data_ptr())), i32p
                        ),
                        ctypes.cast(
                            ctypes.c_void_p(int(self.moe_num_tiles_buf.data_ptr())), i32p
                        ),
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
                    raise RuntimeError(f"qwen4_moe_tiled_w8a16 failed: hipError_t={err}")
            return self.moe_out_buf[:rows]

        assert moe.w_experts_gate_up is not None and moe.w_experts_down is not None
        moe_decode_max_rows = 16 if (self.inter_local & 63) == 0 else 4
        if rows <= moe_decode_max_rows:
            err = int(
                raw.xengine_dcu_qwen4_moe_decode_bf16(
                    ctypes.c_void_p(int(normed.data_ptr())),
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
                    ctypes.c_void_p(int(normed.data_ptr())),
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
                raise RuntimeError(f"qwen4_moe_tiled failed: hipError_t={err}")
        elif rows > 128 and rows == num_active_rows and self._has_grouped_mm:
            num_pairs = rows * 8
            x_sorted = self.bmm_x_pad_flat[:num_pairs]
            inter_sorted = self.bmm_inter_pad_flat[:num_pairs]
            err = int(
                raw.xengine_dcu_qwen4_moe_grouped_scatter_bf16(
                    ctypes.c_void_p(int(normed.data_ptr())),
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
                        ctypes.cast(
                            ctypes.c_void_p(int(self.moe_expert_offs_buf.data_ptr())), i32p
                        ),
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
            cap = min(self.max_bmm_cap, max(36, ((rows * 8 + 255) // 256) * 2))
            total_slots = 256 * cap
            x_pad = self.bmm_x_pad_flat[:total_slots].view(256, cap, 2048)
            gu_pad = self.bmm_gu_pad_flat[:total_slots].view(256, cap, 2 * self.inter_local)
            inter_pad = self.bmm_inter_pad_flat[:total_slots].view(256, cap, self.inter_local)
            dn_pad = self.bmm_dn_pad_flat[:total_slots].view(256, cap, 2048)
            err = int(
                raw.xengine_dcu_qwen4_moe_bmm_prep_bf16(
                    ctypes.c_void_p(int(normed.data_ptr())),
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
                    ctypes.c_void_p(int(normed.data_ptr())),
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
    ) -> torch.Tensor:
        assert self._lib is not None
        raw = self._lib.raw
        stream_ptr = current_hip_stream_ptr(self.device)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f32p = ctypes.POINTER(ctypes.c_float)

        tok_ids = self.token_ids_gpu[:rows]
        positions = self.positions_gpu[:rows]
        req_slots = self.req_slots_gpu[:rows]
        slot_mapping = self.slot_mapping_gpu[:rows]

        hidden = self.hidden_buf[:rows]
        torch.index_select(self.embed_w, 0, tok_ids, out=hidden)
        normed = self.normed_buf[:rows]

        dcu_rmsnorm(
            hidden,
            self.layers[0].input_norm_w,
            eps=self.cfg.rms_norm_eps,
            out=normed,
            zero_centered=True,
            dcu_config=self.dcu_config,
        )

        pos_ptr = ctypes.cast(ctypes.c_void_p(int(positions.data_ptr())), i32p)
        req_ptr = ctypes.cast(ctypes.c_void_p(int(req_slots.data_ptr())), i32p)
        sm_ptr = ctypes.cast(ctypes.c_void_p(int(slot_mapping.data_ptr())), i32p)
        qsl_ptr = ctypes.cast(ctypes.c_void_p(int(self.query_start_loc_gpu.data_ptr())), i32p)
        bt_ptr = ctypes.cast(ctypes.c_void_p(int(self.block_table_gpu.data_ptr())), i32p)
        rseq_ptr = ctypes.cast(ctypes.c_void_p(int(self.row_seq_ids_gpu.data_ptr())), i32p)
        sl_ptr = ctypes.cast(ctypes.c_void_p(int(self.seq_lens_gpu.data_ptr())), i32p)
        cos_ptr = ctypes.cast(ctypes.c_void_p(int(self.cos_gpu.data_ptr())), f32p)
        sin_ptr = ctypes.cast(ctypes.c_void_p(int(self.sin_gpu.data_ptr())), f32p)

        for idx, layer in enumerate(self.layers):
            if isinstance(layer, _LinearLayerWeights):
                if 64 <= rows <= 1024:
                    qkvzba = self.qkvzba_buf[:rows]
                    torch.mm(normed, layer.w_qkvzba_t, out=qkvzba)
                else:
                    qkvzba = dcu_linear_bf16(
                        normed,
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
                    if num_active_rows * self.n_v_heads_local < 32:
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
                                ctypes.cast(
                                    ctypes.c_void_p(int(self.gdn_raw_out_buf.data_ptr())), f32p
                                ),
                                ctypes.c_void_p(int(self.lin_normed_buf.data_ptr())),
                                stride_qkvzba,
                                self.n_k_heads_local,
                                self.n_v_heads_local,
                                num_active_rows,
                                float(self.cfg.rms_norm_eps),
                                0,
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
                                self.n_k_heads_local,
                                self.n_v_heads_local,
                                num_active_rows,
                                float(self.cfg.rms_norm_eps),
                                0,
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
                    conv_ckpt_ptr = (
                        ctypes.c_void_p(int(self.cached_conv_states[layer.state_idx].data_ptr()))
                        if (has_save_slots and self.cached_conv_states is not None)
                        else ctypes.c_void_p(0)
                    )
                    ssm_ckpt_ptr = (
                        ctypes.cast(
                            ctypes.c_void_p(int(self.cached_ssm_states[layer.state_idx].data_ptr())),
                            f32p,
                        )
                        if (has_save_slots and self.cached_ssm_states is not None)
                        else ctypes.cast(ctypes.c_void_p(0), f32p)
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
                            conv_ckpt_ptr,
                            stride_qkvzba,
                            self.gdn_conv_dim_local,
                            num_seqs,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"conv1d_prefill failed: hipError_t={err}")
                    use_wy_prefill = (
                        not has_save_slots
                        and prefill_uniform_len >= 64
                        and (prefill_uniform_len & 63) == 0
                        and num_seqs * prefill_uniform_len == num_active_rows
                    )
                    if use_wy_prefill:
                        self._run_gdn_prefill_wy(
                            layer,
                            qkvzba,
                            ssm_st,
                            num_seqs=num_seqs,
                            seq_len=prefill_uniform_len,
                            all_fresh=prefill_all_fresh,
                            stream_ptr=stream_ptr,
                        )
                    else:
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
                                ctypes.cast(
                                    ctypes.c_void_p(int(self.gdn_raw_out_buf.data_ptr())), f32p
                                ),
                                ctypes.c_void_p(int(self.lin_normed_buf.data_ptr())),
                                save_ptr,
                                ssm_ckpt_ptr,
                                stride_qkvzba,
                                self.n_k_heads_local,
                                self.n_v_heads_local,
                                num_seqs,
                                num_active_rows,
                                float(self.cfg.rms_norm_eps),
                                0,
                                stream_ptr,
                            )
                        )
                        if err != 0:
                            raise RuntimeError(f"gdn_prefill_reg failed: hipError_t={err}")
                if rows > 8:
                    sub_out = self.sub_out_buf[:rows]
                    torch.mm(self.lin_normed_buf[:rows], layer.w_out_proj_t, out=sub_out)
                else:
                    sub_out = dcu_linear_bf16(
                        self.lin_normed_buf[:rows],
                        layer.w_out_proj,
                        dcu_config=self.dcu_config,
                        out=self.sub_out_buf[:rows],
                    )
            else:
                if rows >= 64:
                    qkv_all = self.qkv_all_buf[:rows]
                    torch.mm(normed, layer.w_qkv_t, out=qkv_all)
                else:
                    qkv_all = dcu_linear_bf16(
                        normed,
                        layer.w_qkv,
                        dcu_config=self.dcu_config,
                        out=self.qkv_all_buf[:rows],
                    )
                k_layer = self.k_cache[layer.kv_idx]
                v_layer = self.v_cache[layer.kv_idx]
                use_sdpa_prefill = (
                    not is_decode
                    and prefill_all_fresh
                    and prefill_uniform_len > 0
                    and num_seqs * prefill_uniform_len == num_active_rows
                )
                k_contig_ptr = (
                    ctypes.c_void_p(int(self.k_pf_buf.data_ptr()))
                    if use_sdpa_prefill
                    else ctypes.c_void_p(0)
                )
                v_contig_ptr = (
                    ctypes.c_void_p(int(self.v_pf_buf.data_ptr()))
                    if use_sdpa_prefill
                    else ctypes.c_void_p(0)
                )
                err = int(
                    raw.xengine_dcu_qwen35_attn_prologue_bf16(
                        ctypes.c_void_p(int(qkv_all.data_ptr())),
                        ctypes.c_void_p(int(layer.q_norm_w.data_ptr())),
                        ctypes.c_void_p(int(layer.k_norm_w.data_ptr())),
                        cos_ptr,
                        sin_ptr,
                        pos_ptr,
                        sm_ptr,
                        ctypes.c_void_p(int(self.q_buf.data_ptr())),
                        ctypes.c_void_p(int(self.gate_buf.data_ptr())),
                        ctypes.c_void_p(int(k_layer.data_ptr())),
                        ctypes.c_void_p(int(v_layer.data_ptr())),
                        k_contig_ptr,
                        v_contig_ptr,
                        self.n_kv_heads_local,
                        self.n_q_per_kv,
                        self.num_pages_alloc,
                        self.page_block_tokens,
                        num_active_rows,
                        float(self.cfg.rms_norm_eps),
                        stream_ptr,
                    )
                )
                if err != 0:
                    raise RuntimeError(f"attn_prologue failed: hipError_t={err}")
                if is_decode:
                    num_splits = 16 if num_active_rows <= 4 else (8 if num_active_rows <= 32 else 4)
                    err = int(
                        raw.xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16(
                            ctypes.c_void_p(int(self.q_buf.data_ptr())),
                            ctypes.c_void_p(int(self.gate_buf.data_ptr())),
                            ctypes.c_void_p(int(k_layer.data_ptr())),
                            ctypes.c_void_p(int(v_layer.data_ptr())),
                            bt_ptr,
                            sl_ptr,
                            ctypes.cast(
                                ctypes.c_void_p(int(self.gqa_split_m_buf.data_ptr())), f32p
                            ),
                            ctypes.cast(
                                ctypes.c_void_p(int(self.gqa_split_l_buf.data_ptr())), f32p
                            ),
                            ctypes.cast(
                                ctypes.c_void_p(int(self.gqa_split_acc_buf.data_ptr())), f32p
                            ),
                            ctypes.c_void_p(int(self.attn_out_buf.data_ptr())),
                            self.n_q_heads_local,
                            self.n_q_per_kv,
                            self.max_pages_per_seq,
                            self.num_pages_alloc,
                            self.page_block_tokens,
                            num_active_rows,
                            num_splits,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"paged_gqa_decode_splitk failed: hipError_t={err}")
                elif use_sdpa_prefill:
                    q_sdpa = (
                        self.q_buf[:num_active_rows]
                        .view(num_seqs, prefill_uniform_len, self.n_q_heads_local, 256)
                        .transpose(1, 2)
                    )
                    k_sdpa = (
                        self.k_pf_buf[:num_active_rows]
                        .view(num_seqs, prefill_uniform_len, self.n_kv_heads_local, 256)
                        .transpose(1, 2)
                    )
                    v_sdpa = (
                        self.v_pf_buf[:num_active_rows]
                        .view(num_seqs, prefill_uniform_len, self.n_kv_heads_local, 256)
                        .transpose(1, 2)
                    )
                    sdpa_out = F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=True, enable_gqa=True
                    ).contiguous()
                    err = int(
                        raw.xengine_dcu_qwen35_apply_gate_transpose_bf16(
                            ctypes.c_void_p(int(sdpa_out.data_ptr())),
                            ctypes.c_void_p(int(self.gate_buf.data_ptr())),
                            ctypes.c_void_p(int(self.attn_out_buf.data_ptr())),
                            self.n_q_heads_local,
                            prefill_uniform_len,
                            num_active_rows,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"apply_gate_transpose failed: hipError_t={err}")
                else:
                    err = int(
                        raw.xengine_dcu_qwen35_paged_gqa_gated_bf16(
                            ctypes.c_void_p(int(self.q_buf.data_ptr())),
                            ctypes.c_void_p(int(self.gate_buf.data_ptr())),
                            ctypes.c_void_p(int(k_layer.data_ptr())),
                            ctypes.c_void_p(int(v_layer.data_ptr())),
                            bt_ptr,
                            rseq_ptr,
                            pos_ptr,
                            ctypes.c_void_p(int(self.attn_out_buf.data_ptr())),
                            self.n_q_heads_local,
                            self.n_q_per_kv,
                            self.max_pages_per_seq,
                            self.num_pages_alloc,
                            self.page_block_tokens,
                            num_active_rows,
                            0,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"paged_gqa_gated failed: hipError_t={err}")
                if rows > 8:
                    sub_out = self.sub_out_buf[:rows]
                    torch.mm(self.attn_out_buf[:rows], layer.w_o_proj_t, out=sub_out)
                else:
                    sub_out = dcu_linear_bf16(
                        self.attn_out_buf[:rows],
                        layer.w_o_proj,
                        dcu_config=self.dcu_config,
                        out=self.sub_out_buf[:rows],
                    )

            use_fused_ar_rms = (
                self.world_size > 1
                and not skip_collectives
                and self.collectives.p2p_available
                and rows >= self.dcu_config.ar_fuse_rmsnorm_min_rows
                and (rows * self.cfg.hidden_size * 2) <= self.dcu_config.ar_oneshot_max_bytes
            )
            if use_fused_ar_rms:
                self.collectives.allreduce_residual_rmsnorm(
                    sub_out,
                    hidden,
                    layer.post_attn_norm_w,
                    normed,
                    eps=self.cfg.rms_norm_eps,
                    zero_centered=True,
                )
            else:
                sub_out = self._all_reduce(sub_out, skip_collectives=skip_collectives)
                dcu_rmsnorm(
                    sub_out,
                    layer.post_attn_norm_w,
                    eps=self.cfg.rms_norm_eps,
                    residual=hidden,
                    out=normed,
                    zero_centered=True,
                    dcu_config=self.dcu_config,
                )

            moe_out = self._run_moe_forward(
                normed,
                layer.moe,
                rows=rows,
                num_active_rows=num_active_rows,
                stream_ptr=stream_ptr,
            )

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < len(self.layers)
                else self.final_norm_w
            )
            if use_fused_ar_rms:
                self.collectives.allreduce_residual_rmsnorm(
                    moe_out,
                    hidden,
                    next_norm_w,
                    normed,
                    eps=self.cfg.rms_norm_eps,
                    zero_centered=True,
                )
            else:
                moe_out = self._all_reduce(moe_out, skip_collectives=skip_collectives)
                dcu_rmsnorm(
                    moe_out,
                    next_norm_w,
                    eps=self.cfg.rms_norm_eps,
                    residual=hidden,
                    out=normed,
                    zero_centered=True,
                    dcu_config=self.dcu_config,
                )

        return normed

    def _finalize_tp_argmax_rccl(self, local_logits: torch.Tensor, num_sample: int) -> None:
        logits_list = self.collectives.all_gather(local_logits)
        full_logits = torch.cat(logits_list, dim=-1)[:, : self.cfg.vocab_size].float()
        top2_vals, top2_ids = torch.topk(full_logits, k=2, dim=-1)
        lse = torch.logsumexp(full_logits, dim=-1, keepdim=True)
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
        if num_sample <= 0:
            return None
        assert self._lib is not None
        h_sel = hidden[:num_sample] if sample_rows is None else hidden.index_select(0, sample_rows)
        if num_sample <= self.local_logits_buf.shape[0]:
            out_slice = self.local_logits_buf[:num_sample]
            if num_sample == 1:
                local_logits = dcu_linear_bf16(
                    h_sel, self.lm_head_w, dcu_config=self.dcu_config, out=out_slice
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
                            ctypes.cast(
                                ctypes.c_void_p(int(self.out_logprobs_gpu.data_ptr())), i32p
                            ),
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
                            ctypes.cast(
                                ctypes.c_void_p(int(self.out_logprobs_gpu.data_ptr())), i32p
                            ),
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
                        ctypes.cast(
                            ctypes.c_void_p(int(self.top2_local_stats_gpu.data_ptr())), u32p
                        ),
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
            self.req_slots_gpu[:t].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:t].fill_(self.dummy_page * self.page_block_tokens)
            self.row_seq_ids_gpu[:t].zero_()
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = t
            self.seq_lens_gpu[0] = t
            self.block_table_gpu[0].fill_(self.dummy_page)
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
            return
        buckets = [
            b
            for b in DECODE_GRAPH_BUCKETS
            if b <= self.max_seqs and b <= self.max_step_tokens and b <= 128
        ]
        for b in buckets:
            self.token_ids_gpu[:b].zero_()
            self.positions_gpu[:b].fill_(1)
            self.req_slots_gpu[:b].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:b].fill_(self.dummy_page * self.page_block_tokens)
            self.seq_lens_gpu[:b].fill_(2)
            self.block_table_gpu[:b].fill_(self.dummy_page)
            h = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
            self._sample_rows_into_argmax(h, None, b)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h_g = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h_g, None, b)
            self.decode_graphs[b] = g
        torch.cuda.synchronize(self.device)

    def _capture_verify_graphs(self) -> None:
        if (self.world_size > 1 and not self.collectives.p2p_available) or (
            self.save_slot_ids_gpu is None
        ):
            return
        max_w = min(self.num_spec_tokens + 1, 8, self.max_step_tokens)
        for width in range(2, max_w + 1):
            self.token_ids_gpu[:width].zero_()
            self.positions_gpu[:width].copy_(
                torch.arange(1, width + 1, dtype=torch.int32, device=self.device)
            )
            self.req_slots_gpu[:width].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:width].fill_(self.dummy_page * self.page_block_tokens)
            self.row_seq_ids_gpu[:width].zero_()
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = width
            self.seq_lens_gpu[0] = width + 1
            self.block_table_gpu[0].fill_(self.dummy_page)
            self.save_slot_ids_gpu[:width].fill_(-1)
            for rel in range(width - 1):
                self.save_slot_ids_gpu[rel] = self.num_recurrent_checkpoints + rel
            h = self._forward_backbone(
                rows=width,
                num_seqs=1,
                num_active_rows=width,
                is_decode=False,
                prefill_uniform_len=width,
                prefill_all_fresh=False,
                has_save_slots=True,
            )
            self._sample_rows_into_argmax(h, None, width)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h_g = self._forward_backbone(
                    rows=width,
                    num_seqs=1,
                    num_active_rows=width,
                    is_decode=False,
                    prefill_uniform_len=width,
                    prefill_all_fresh=False,
                    has_save_slots=True,
                )
                self._sample_rows_into_argmax(h_g, None, width)
            self.verify_graphs[width] = g
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def launch(self, plan: StepPlanView, header: StepHeader) -> _LaunchedDcuStep | None:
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
            select_decode_bucket(num_seqs, min(self.max_seqs, 128))
            if (is_decode and self.decode_graph_enabled)
            else 0
        )
        use_decode_graph = bucket > 0 and bucket in self.decode_graphs
        copy_rows = bucket if use_decode_graph else total_tokens
        copy_seqs = bucket if use_decode_graph else num_seqs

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
            p_c[total_tokens:copy_rows] = 0
        self.positions_gpu[:copy_rows].copy_(self.positions_cpu[:copy_rows], non_blocking=True)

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
        self.block_table_gpu[:copy_seqs].copy_(
            self.block_table_cpu[:copy_seqs], non_blocking=True
        )

        sl_c = self.seq_lens_cpu[:copy_seqs].numpy()
        sl_c[:num_seqs] = seq_lens_np
        if copy_seqs > num_seqs:
            sl_c[num_seqs:copy_seqs] = 2
        self.seq_lens_gpu[:copy_seqs].copy_(self.seq_lens_cpu[:copy_seqs], non_blocking=True)

        prefill_uniform_len = 0
        prefill_all_fresh = False
        has_save_slots = False
        restored_seq_indices: set[int] = set()
        is_spec_step = int(getattr(header, "is_dspark_verify", 0)) != 0
        is_spec_verify = (
            is_spec_step
            and num_sample == total_tokens
            and total_tokens > num_seqs
        )
        use_spec_finish = is_spec_verify or (self.mtp_drafter is not None and is_spec_step)
        if not is_decode:
            qsl_c = self.query_start_loc_cpu[: num_seqs + 1].numpy()
            qsl_c[:] = q_start_np
            self.query_start_loc_gpu[: num_seqs + 1].copy_(
                self.query_start_loc_cpu[: num_seqs + 1], non_blocking=True
            )
            rseq_c = self.row_seq_ids_cpu[:total_tokens].numpy()
            for s_i in range(num_seqs):
                rseq_c[int(q_start_np[s_i]) : int(q_start_np[s_i + 1])] = s_i
            self.row_seq_ids_gpu[:total_tokens].copy_(
                self.row_seq_ids_cpu[:total_tokens], non_blocking=True
            )
            self.prefill_seq_slots_cpu[:num_seqs].numpy()[:] = seq_slots_np.astype(np.int64)
            self.prefill_seq_slots_gpu[:num_seqs].copy_(
                self.prefill_seq_slots_cpu[:num_seqs], non_blocking=True
            )
            any_restored = False
            if (
                self.num_cached_recurrent_slots > 0
                and self.save_slot_ids_cpu is not None
                and self.save_slot_ids_gpu is not None
                and self._save_slot_ids_np is not None
            ):
                save_dest = self._save_slot_ids_np[parity, :total_tokens]
                if is_spec_verify:
                    save_dest.fill(-1)
                    for seq_idx in range(num_seqs):
                        begin = int(q_start_np[seq_idx])
                        end = int(q_start_np[seq_idx + 1])
                        for row in range(begin, end - 1):
                            save_dest[row] = (
                                self.num_recurrent_checkpoints + seq_idx * 8 + row - begin
                            )
                    has_save_slots = True
                elif self.num_recurrent_checkpoints > 0:
                    restore_np = plan.compressor_slot_ids(num_seqs)
                    restore_pairs = [
                        (int(seq_slots_np[s_i]), int(restore_np[s_i]))
                        for s_i in range(num_seqs)
                        if int(restore_np[s_i]) >= 0
                    ]
                    if restore_pairs:
                        self._restore_recurrent_checkpoints(restore_pairs)
                        any_restored = True
                        restored_seq_indices = {
                            s_i for s_i in range(num_seqs) if int(restore_np[s_i]) >= 0
                        }
                    save_np = plan.replay_mask(total_tokens).astype(np.int32)
                    save_dest[:] = np.where(save_np == 0xFF, -1, save_np)
                    has_save_slots = bool((save_dest >= 0).any())
                else:
                    save_dest.fill(-1)
                if has_save_slots:
                    self.save_slot_ids_gpu[:total_tokens].copy_(
                        self.save_slot_ids_cpu[parity, :total_tokens], non_blocking=True
                    )
            seq_token_lens = q_start_np[1:] - q_start_np[:-1]
            if int(seq_token_lens.min()) == int(seq_token_lens.max()) and int(seq_token_lens[0]) > 0:
                prefill_uniform_len = int(seq_token_lens[0])
                prefill_all_fresh = (not any_restored) and bool((pos_np[q_start_np[:-1]] == 0).all())

        use_verify_graph = (
            is_spec_verify
            and num_seqs == 1
            and not need_stochastic
            and total_tokens in self.verify_graphs
        )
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
            self.verify_graphs[total_tokens].replay()
        else:
            final_hidden = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                num_active_rows=total_tokens,
                is_decode=is_decode,
                prefill_uniform_len=prefill_uniform_len,
                prefill_all_fresh=prefill_all_fresh,
                has_save_slots=has_save_slots,
            )
            if num_sample > 0:
                sr_gpu: torch.Tensor | None = None
                if not (is_decode and num_sample == total_tokens):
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
            if self.is_result_rank or use_spec_finish:
                self._out_tokens_cpu[parity][:num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self._out_logprobs_cpu[parity][:num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )

        self.end_events[parity].record()
        return _LaunchedDcuStep(
            parity=parity,
            num_out=num_sample,
            sample_slots_out=sample_slots_out,
            is_speculative=use_spec_finish,
            token_ids_np=tok_np.copy() if use_spec_finish else None,
            positions_np=pos_np.copy() if use_spec_finish else None,
            sample_rows_np=sample_rows_np.copy() if use_spec_finish else None,
            query_start_np=q_start_np.copy() if use_spec_finish else None,
            slot_np=slot_np.copy() if use_spec_finish else None,
            page_table_np=pt_np.copy() if (use_spec_finish and self.mtp_drafter is not None) else None,
            restored_seq_indices=frozenset(restored_seq_indices),
        )

    @torch.inference_mode()
    def finish(self, step: _LaunchedDcuStep | None) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        outputs: list[SeqResult] = []
        if step.is_speculative:
            assert (
                step.token_ids_np is not None
                and step.sample_rows_np is not None
                and step.query_start_np is not None
                and step.slot_np is not None
            )
            toks_np = self._out_tokens_np[p][: step.num_out]
            lps_np = self._out_logprobs_np[p][: step.num_out]
            verified = verify_batch(
                predictions=toks_np[:, 0],
                logprob_bits=lps_np[:, 0],
                token_ids=step.token_ids_np,
                sample_rows=step.sample_rows_np,
                query_start_loc=step.query_start_np,
                req_slot_ids=step.slot_np,
            )
            self._rollback_recurrent_states(verified)
            if verified:
                n_v = len(verified)
                self.slots_cpu[:n_v].numpy()[:] = np.asarray(
                    [v.req_slot for v in verified], dtype=np.int64
                )
                self.slots_gpu[:n_v].copy_(self.slots_cpu[:n_v], non_blocking=True)
                last_toks = torch.tensor(
                    [int(v.accepted_tokens[-1]) for v in verified],
                    dtype=torch.int64,
                    device=self.device,
                )
                self.slot_last_tok_gpu.index_copy_(0, self.slots_gpu[:n_v], last_toks)
            drafts: dict[int, list[int]] = {}
            if self.mtp_drafter is not None:
                assert step.positions_np is not None and step.page_table_np is not None
                drafts = self.mtp_drafter.draft(
                    verified,
                    token_ids=step.token_ids_np,
                    positions=step.positions_np,
                    req_slot_ids=step.slot_np,
                    query_start_loc=step.query_start_np,
                    page_table_np=step.page_table_np,
                    target_hidden=self.normed_buf,
                    apc_restored_seq_indices=step.restored_seq_indices,
                )
            self.end_events[p].record()
            self.end_events[p].synchronize()
            outputs = seq_results(verified, drafts) if self.is_result_rank else []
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
        if self.mtp_drafter is not None:
            with contextlib.suppress(Exception):
                self.mtp_drafter.close()
            self.mtp_drafter = None
        if abort:
            self.signal_abort()
        with contextlib.suppress(Exception):
            self.collectives.close()
        if self.tp_group is not None and dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
