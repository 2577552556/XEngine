# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=1/2/4/8 BF16 Hygon DCU BW1000 (`gfx936`) runner for dense Qwen3.5 (`qwen3_5`).

Architecture (`Qwen3_5ForConditionalGeneration`):
- Hybrid layers: GatedDeltaNet (`linear_attention`, `conv_k=4`, `head_dim=128`, `silu` gate)
  interleaved with Full Attention (`full_attention`, gated GQA, QK zero-centered RMSNorm,
  partial NeoX RoPE `rotary_dim=64`, `head_dim=256`).
- Dense SwiGLU MLP + zero-centered RMSNorm (`1.0 + weight`), supporting `tie_word_embeddings`.
- Native Wave64 HIP C++ kernels (`kernels_dcu/csrc/dcu_qwen35_kernels.hip`,
  `dcu_skinny_gemv_kernels.hip`, `dcu_fused_ops_kernels.hip`, `hsw_allreduce_kernels.hip`),
  full-model HIP Graph decode capture orthogonal to sampling flags, and piecewise HSW P2P / RCCL.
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
    dcu_swiglu,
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


@dataclass(frozen=True)
class Qwen35DenseDcuConfig:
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
    tie_word_embeddings: bool
    eos_token_id: int
    max_position_embeddings: int

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen35DenseDcuConfig:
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
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 16)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            tie_word_embeddings=bool(
                tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
            ),
            eos_token_id=eos_id,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )


@dataclass
class _DenseMlpWeights:
    w_gate_up: torch.Tensor
    w_gate_up_t: torch.Tensor
    w_down: torch.Tensor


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
    mlp: _DenseMlpWeights


@dataclass
class _FullLayerWeights:
    layer_idx: int
    kv_idx: int
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkv: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    w_o_proj: torch.Tensor
    mlp: _DenseMlpWeights


@dataclass
class _LaunchedDcuStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]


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


class Qwen35DenseDcuStepRunner:
    """Explicit TP=1/2/4/8 BF16 Hygon DCU BW1000 (`gfx936`) runner for Qwen3.5 dense models."""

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
        if int(getattr(runtime_config, "num_recurrent_checkpoints", 0)) > 0:
            raise RuntimeError(
                "Automatic Prefix Caching (APC) recurrent state checkpointing is not yet supported "
                "on Qwen35DenseDcuStepRunner; pass --no-enable-prefix-caching"
            )
        if str(getattr(runtime_config, "spec_method", "none")).strip().lower() != "none":
            raise RuntimeError(
                f"Speculative decoding (spec_method={runtime_config.spec_method!r}) is not yet "
                "supported on Qwen35DenseDcuStepRunner"
            )
        self.dcu_config: DcuRuntimeConfig = runtime_config.dcu
        self.cfg = Qwen35DenseDcuConfig.from_model_dir(self.model_dir)
        self._closed = False

        if (
            self.cfg.num_attention_heads % self.world_size != 0
            or self.cfg.num_key_value_heads % self.world_size != 0
            or self.cfg.linear_num_key_heads % self.world_size != 0
            or self.cfg.linear_num_value_heads % self.world_size != 0
            or self.cfg.intermediate_size % self.world_size != 0
            or self.cfg.vocab_size % self.world_size != 0
        ):
            raise ValueError(
                f"Qwen3.5 dims not divisible by world_size={self.world_size}: {self.cfg}"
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
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            self.cfg.max_position_embeddings,
            self.max_pages_per_seq * self.page_block_tokens,
        )
        self.max_sample_rows = max(self.max_seqs, min(self.max_step_tokens, self.max_seqs * 2))

        self.cos_gpu, self.sin_gpu = _build_rope_cos_sin(
            self.rotary_dim, self.max_model_len + 64, self.cfg.rope_theta, self.device
        )

        self._load_all_weights()
        self._allocate_caches_and_workspaces()

        self.start_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        self.penalty_state = SlotPenaltyState(self.max_seqs, device=self.device)

        self._warmup_prefill_kernels()

        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.decode_graph_enabled = bool(self.dcu_config.enable_hip_graph)
        if self.decode_graph_enabled:
            self._capture_decode_graphs()

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.dcu_policy_load_result,
        )

    def _to_gpu(self, tensor_cpu: torch.Tensor) -> torch.Tensor:
        return tensor_cpu.contiguous().to(self.device, non_blocking=False)

    def _load_all_weights(self) -> None:
        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            files: dict[str, Any] = {}
            for fname in sorted(set(wmap.values())):
                files[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")

            def has_key(name: str) -> bool:
                return (name in wmap) or (name.replace("model.language_model.", "model.", 1) in wmap)

            def get_slice(name: str):
                if name in wmap:
                    return files[wmap[name]].get_slice(name)
                alt = name.replace("model.language_model.", "model.", 1)
                if alt in wmap:
                    return files[wmap[alt]].get_slice(alt)
                raise KeyError(f"Weight {name!r} not found in checkpoint")

        else:
            single = safe_open(str(self.model_dir / "model.safetensors"), framework="pt", device="cpu")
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
            # Tied word embeddings share `embed_tokens.weight` directly on device.
            self.lm_head_w = self.embed_w[
                self.vocab_start : self.vocab_start + self.vocab_per_rank
            ].contiguous()

        self.layers: list[_LinearLayerWeights | _FullLayerWeights] = []
        lin_idx = 0
        kv_idx = 0
        inter_l = self.inter_local
        for lidx in range(self.cfg.num_hidden_layers):
            lpfx = f"model.language_model.layers.{lidx}"
            in_norm = load_full(f"{lpfx}.input_layernorm.weight")
            post_norm = load_full(f"{lpfx}.post_attention_layernorm.weight")

            w_gate = get_slice(f"{lpfx}.mlp.gate_proj.weight")[r * inter_l : (r + 1) * inter_l]
            w_up = get_slice(f"{lpfx}.mlp.up_proj.weight")[r * inter_l : (r + 1) * inter_l]
            w_down = get_slice(f"{lpfx}.mlp.down_proj.weight")[:, r * inter_l : (r + 1) * inter_l]
            w_gu = self._to_gpu(torch.cat([w_gate, w_up], dim=0).to(torch.bfloat16))
            mlp = _DenseMlpWeights(
                w_gate_up=w_gu,
                w_gate_up_t=w_gu.t().contiguous(),
                w_down=self._to_gpu(w_down.to(torch.bfloat16)),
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
                w_qkvzba = self._to_gpu(
                    torch.cat([wq, wk, wv, wz, wb, wa], dim=0).to(torch.bfloat16)
                )
                w_qkvzba_t = w_qkvzba.t().contiguous()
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
                        w_qkvzba_t=w_qkvzba_t,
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
                        w_out_proj=self._to_gpu(
                            get_slice(f"{apfx}.out_proj.weight")[:, r * vd_l : (r + 1) * vd_l].to(
                                torch.bfloat16
                            )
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
                w_qkv = self._to_gpu(torch.cat(groups, dim=0).to(torch.bfloat16))
                qo_l = self.q_out_local_dim
                w_o_proj = self._to_gpu(
                    get_slice(f"{apfx}.o_proj.weight")[:, r * qo_l : (r + 1) * qo_l].to(
                        torch.bfloat16
                    )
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

        # Pre-allocated refresh-in-place workspaces for HIP Graph capture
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
        self.mlp_act_buf = torch.empty((max_t, self.inter_local), dtype=torch.bfloat16, device=dev)
        self.gdn_raw_out_buf = torch.empty(
            (max_t, self.n_v_heads_local, 128), dtype=torch.float32, device=dev
        )
        self.k_pf_buf = torch.empty(
            (max_t, self.n_kv_heads_local, 256), dtype=torch.bfloat16, device=dev
        )
        self.v_pf_buf = torch.empty(
            (max_t, self.n_kv_heads_local, 256), dtype=torch.bfloat16, device=dev
        )
        max_wy_chunks = max(1, (max_t // 64) * self.n_v_heads_local)
        self.wy_q_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        self.wy_k_buf = torch.empty((max_wy_chunks, 64, 128), dtype=torch.bfloat16, device=dev)
        # Distinct buffer for self-transpose `k @ k^T`: BW1000 DTK rocBLAS/hipblasLt
        # corrupts output when both operands of `torch.bmm(k, k.transpose(1, 2))` alias.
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
        self._ag_logits_bufs = (
            [
                torch.empty(
                    (self.max_sample_rows, self.vocab_per_rank), dtype=torch.bfloat16, device=dev
                )
                for _ in range(self.world_size)
            ]
            if self.world_size > 1
            else []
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
                if rows > 8:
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
                    if num_active_rows <= 4:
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
                    err = int(
                        raw.xengine_dcu_qwen35_conv1d_prefill_bf16(
                            ctypes.c_void_p(int(qkvzba.data_ptr())),
                            ctypes.c_void_p(int(conv_st.data_ptr())),
                            ctypes.c_void_p(int(layer.conv_w.data_ptr())),
                            qsl_ptr,
                            pos_ptr,
                            req_ptr,
                            ctypes.c_void_p(int(self.qkv_conv_buf.data_ptr())),
                            ctypes.cast(ctypes.c_void_p(0), i32p),
                            ctypes.c_void_p(0),
                            stride_qkvzba,
                            self.gdn_conv_dim_local,
                            num_seqs,
                            stream_ptr,
                        )
                    )
                    if err != 0:
                        raise RuntimeError(f"conv1d_prefill failed: hipError_t={err}")
                    use_wy_prefill = (
                        prefill_uniform_len >= 64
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
                                ctypes.cast(ctypes.c_void_p(0), i32p),
                                ctypes.cast(ctypes.c_void_p(0), f32p),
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
                sub_out = dcu_linear_bf16(
                    self.lin_normed_buf[:rows],
                    layer.w_out_proj,
                    dcu_config=self.dcu_config,
                    out=self.sub_out_buf[:rows],
                )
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
                sub_out = dcu_linear_bf16(
                    self.attn_out_buf[:rows],
                    layer.w_o_proj,
                    dcu_config=self.dcu_config,
                    out=self.sub_out_buf[:rows],
                )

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

            if rows >= 2:
                gate_up = self.mlp_gate_up_buf[:rows]
                torch.mm(normed, layer.mlp.w_gate_up_t, out=gate_up)
            else:
                gate_up = dcu_linear_bf16(
                    normed,
                    layer.mlp.w_gate_up,
                    dcu_config=self.dcu_config,
                    out=self.mlp_gate_up_buf[:rows],
                )
            act = dcu_swiglu(gate_up, out=self.mlp_act_buf[:rows], dcu_config=self.dcu_config)
            mlp_out = dcu_linear_bf16(
                act,
                layer.mlp.w_down,
                dcu_config=self.dcu_config,
                out=self.mlp_out_buf[:rows],
            )
            mlp_out = self._all_reduce(mlp_out, skip_collectives=skip_collectives)

            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < len(self.layers)
                else self.final_norm_w
            )
            dcu_rmsnorm(
                mlp_out,
                next_norm_w,
                eps=self.cfg.rms_norm_eps,
                residual=hidden,
                out=normed,
                zero_centered=True,
                dcu_config=self.dcu_config,
            )

        return normed

    def _finalize_tp_argmax(self, local_logits: torch.Tensor, num_sample: int) -> None:
        out_list = (
            [b[:num_sample] for b in self._ag_logits_bufs]
            if num_sample <= self.max_sample_rows and self._ag_logits_bufs
            else None
        )
        logits_list = self.collectives.all_gather(local_logits, out_list=out_list)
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
        h_sel = hidden[:num_sample] if sample_rows is None else hidden.index_select(0, sample_rows)
        if num_sample <= self.local_logits_buf.shape[0]:
            local_logits = dcu_linear_bf16(
                h_sel,
                self.lm_head_w,
                dcu_config=self.dcu_config,
                out=self.local_logits_buf[:num_sample],
            )
        else:
            local_logits = F.linear(h_sel, self.lm_head_w).contiguous()

        if not skip_argmax:
            if self.world_size == 1 and self._lib is not None:
                i32p = ctypes.POINTER(ctypes.c_int32)
                f32p = ctypes.POINTER(ctypes.c_float)
                if num_sample <= self.max_sample_rows:
                    num_splits = 64 if num_sample <= 8 else 16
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
                            current_hip_stream_ptr(self.device),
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
                            current_hip_stream_ptr(self.device),
                        )
                    )
                if err != 0:
                    raise RuntimeError(f"xengine_dcu_top2_argmax failed: hipError_t={err}")
            else:
                self._finalize_tp_argmax(local_logits, num_sample)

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
            # RCCL collectives on DTK do not support HIP Graph stream capture.
            return
        buckets = [
            b
            for b in DECODE_GRAPH_BUCKETS
            if b <= self.max_seqs and b <= self.max_step_tokens and b <= 128
        ]
        skip_tp_ag = self.world_size > 1
        for b in buckets:
            self.token_ids_gpu[:b].zero_()
            self.positions_gpu[:b].fill_(1)
            self.req_slots_gpu[:b].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:b].fill_(self.dummy_page * self.page_block_tokens)
            self.seq_lens_gpu[:b].fill_(2)
            self.block_table_gpu[:b].fill_(self.dummy_page)
            h = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
            self._sample_rows_into_argmax(h, None, b, skip_argmax=skip_tp_ag)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h_g = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h_g, None, b, skip_argmax=skip_tp_ag)
            self.decode_graphs[b] = g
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
        if int(getattr(header, "is_dspark_verify", 0)) != 0:
            raise RuntimeError(
                "Speculative verification steps are not yet supported on Qwen35DenseDcuStepRunner"
            )
        is_decode = bool(flags & STEP_FLAG_DECODE_ONLY) and total_tokens == num_seqs
        if not is_decode and int(getattr(self.runtime_config, "num_recurrent_checkpoints", 0)) > 0:
            if bool(np.any(plan.compressor_slot_ids(num_seqs) >= 0)) or bool(
                np.any(plan.replay_mask(total_tokens) != 0xFF)
            ):
                raise RuntimeError(
                    "Automatic Prefix Caching (APC) state save/restore is not yet supported on "
                    "Qwen35DenseDcuStepRunner; pass --no-enable-prefix-caching"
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
            seq_token_lens = q_start_np[1:] - q_start_np[:-1]
            if int(seq_token_lens.min()) == int(seq_token_lens.max()) and int(seq_token_lens[0]) > 0:
                prefill_uniform_len = int(seq_token_lens[0])
                prefill_all_fresh = bool((pos_np[q_start_np[:-1]] == 0).all())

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
            elif self.world_size > 1:
                self._finalize_tp_argmax(self.local_logits_buf[:num_sample], num_sample)
        else:
            final_hidden = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                num_active_rows=total_tokens,
                is_decode=is_decode,
                prefill_uniform_len=prefill_uniform_len,
                prefill_all_fresh=prefill_all_fresh,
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
            self.slots_cpu[:num_sample].numpy()[:] = np.asarray(sample_slots_out, dtype=np.int64)
            self.slots_gpu[:num_sample].copy_(self.slots_cpu[:num_sample], non_blocking=True)
            self.slot_last_tok_gpu.index_copy_(
                0,
                self.slots_gpu[:num_sample],
                self.out_tokens_gpu[:num_sample, 0].to(torch.int64),
            )
            if self.is_result_rank:
                self._out_tokens_cpu[parity][:num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self._out_logprobs_cpu[parity][:num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )

        self.end_events[parity].record()
        return _LaunchedDcuStep(
            parity=parity, num_out=num_sample, sample_slots_out=sample_slots_out
        )

    @torch.inference_mode()
    def finish(self, step: _LaunchedDcuStep | None) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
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
        with contextlib.suppress(Exception):
            self.collectives.close()
        if self.tp_group is not None and dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
