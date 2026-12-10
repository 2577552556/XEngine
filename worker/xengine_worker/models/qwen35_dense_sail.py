# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=1/2/4 BF16 SAIL runner for dense Qwen3.5 (`qwen3_5`, e.g. StartLux-Decision-v1.1-27B-AutoThink) on PPU-ZW810E.

Architecture (`Qwen3_5ForConditionalGeneration`):
- Hybrid layers: GatedDeltaNet (`linear_attention`, `output_gate_type="swish"`, `head_dim=128`,
  `conv_k=4`) interleaved with Full Attention (`full_attention`, GQA with `attn_output_gate=True`,
  QK zero-centered RMSNorm, partial RoPE `0.25`, `head_dim=256`).
- Dense SwiGLU MLP (`gate_proj`, `up_proj`, `down_proj`) sharded across TP ranks.
- Zero-centered RMSNorm (`1.0 + weight`) for `input_layernorm`, `post_attention_layernorm`,
  `q_norm`, `k_norm`, and final `norm`.
- Vision tower + 3D mRoPE (`Qwen4VisionTower`, 27-layer ViT) for multimodal image/video inputs.
- CUDA-Graph-safe `PpuIcnCollectives` (`ICNLink` P2P IPC + `PCCL` hybrid) for TP=2/4 and local
  no-op collectives for TP=1.
- Automatic Prefix Caching (APC) for both paged KV cache and GDN recurrent checkpoints.
- Bounded policy knobs via `ZSTEP_SAIL_POLICY_PATH` for Evolith measurement-first optimization.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json
import math
import os
from pathlib import Path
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
from xengine_worker.kernels_sail.qwen35_dense_ops import (
    add_zero_centered_rmsnorm,
    fused_swiglu_bf16,
    qwen35_attn_prologue_multi_kv,
    qwen35_paged_gqa_decode_multi_kv_gated,
)
from xengine_worker.kernels_sail.qwen4_exp_ops import (
    group_zero_centered_rmsnorm,
    qwen4_attn_prologue,
    qwen4_batch_rollback_states,
    qwen4_linear_attn_decode,
    qwen4_linear_attn_prefill_varlen,
    qwen4_local_gumbel_top2,
    qwen4_paged_gqa_decode_gated,
    qwen4_paged_gqa_prefill_varlen_gated,
)
from xengine_worker.models._deepseek_v41_common import stage_and_sample_stochastic_logits
from xengine_worker.models._qwen4_sail_mtp_policy import (
    are_qwen4_save_slots_chunk_aligned,
    resolve_sail_gdn_state_dtype_name,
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


@dataclass(frozen=True)
class Qwen35DenseTextConfig:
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

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen35DenseTextConfig:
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
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 48)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(tc.get("output_gate_type", "swish")).strip().lower(),
            eos_token_id=eos_id,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )
        if (
            cfg.head_dim != 256
            or cfg.linear_key_head_dim != 128
            or cfg.linear_value_head_dim != 128
            or cfg.linear_conv_kernel_dim != 4
            or abs(cfg.partial_rotary_factor - 0.25) > 1e-6
        ):
            raise ValueError(f"Unsupported Qwen3.5 Dense SAIL shape profile: {cfg}")
        return cfg


@dataclass
class _DenseMlpWeights:
    w_gate_up: torch.Tensor  # [2 * inter_local, hidden]
    w_down: torch.Tensor  # [hidden, inter_local]


@dataclass
class _LinearLayerWeights:
    layer_idx: int
    state_idx: int
    input_norm_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    w_qkvzba: torch.Tensor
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
    w_qkv: torch.Tensor  # [n_kv_local * (n_q_per_kv * 512 + 512), hidden]
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    w_o_proj: torch.Tensor  # [hidden, n_q_local * 256]
    mlp: _DenseMlpWeights


@dataclass
class _LaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]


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


def _load_qwen35_policy(runtime_config: WorkerRuntimeConfig) -> dict[str, Any]:
    raw_path = os.environ.get("ZSTEP_SAIL_POLICY_PATH", "").strip()
    if not raw_path:
        return {}
    p = Path(raw_path)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class Qwen35DenseSailStepRunner:
    """Explicit TP=1/2/4 BF16 SAIL runner for dense Qwen3.5 (`qwen3_5`) + Vision on PPU-ZW810E."""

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
                f"Qwen35DenseSailStepRunner supports world_size in (1, 2, 4), got {self.world_size}"
            )

        self.cfg = Qwen35DenseTextConfig.from_model_dir(self.model_dir)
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

        # Device & distributed setup
        torch.cuda.set_device(self.rank)
        self.device = torch.device("cuda", self.rank)
        if self.rank == 0:
            get_sail_ops_extension()
        os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
        os.environ.setdefault("TORCH_NCCL_ENABLE_MONITORING", "0")
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
        os.environ.setdefault("PCCL_SOCKET_IFNAME", "lo")
        self.exchange_group: dist.ProcessGroup | None = None
        if self.world_size > 1:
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

        # Policy knobs (Evolith-tunable via ZSTEP_SAIL_POLICY_PATH)
        self.policy = _load_qwen35_policy(self.runtime_config)
        self.mlp_swiglu_backend: str = str(self.policy.get("mlp_swiglu_backend", "triton_fused"))
        self.rmsnorm_backend: str = str(self.policy.get("rmsnorm_backend", "fused_residual"))
        self.lm_head_dtype_name: str = str(self.policy.get("lm_head_dtype", "bf16")).lower()
        self.gdn_gate_silu: bool = self.cfg.output_gate_type in ("swish", "silu")

        # Sharded dimensions
        self.n_q_heads_local = self.cfg.num_attention_heads // self.world_size
        self.n_kv_heads_local = self.cfg.num_key_value_heads // self.world_size
        self.n_q_per_kv = self.cfg.num_attention_heads // self.cfg.num_key_value_heads
        self.qkv_group_dim = self.n_q_per_kv * 512 + 512  # Q+gate (512/head) + K (256) + V (256)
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

        # SAIL ICN collectives (for TP > 1)
        self.pccl_group = None
        self.icn_comm: PpuIcnCollectives | None = None
        if self.world_size > 1:
            assert self.exchange_group is not None
            pccl_min_b = int(
                self.policy.get("ar_pccl_min_bytes", self.runtime_config.sail_ar_pccl_min_bytes)
            )
            if pccl_min_b < (1 << 30):
                try:
                    self.pccl_group = dist.new_group(backend="nccl", timeout=timedelta(seconds=600))
                except Exception:
                    self.pccl_group = None
            ar_blocks, ar_threads = resolve_sail_allreduce_grid(
                self.runtime_config,
                allreduce_blocks=int(self.policy.get("ar_blocks", allreduce_blocks)),
                allreduce_threads=int(self.policy.get("ar_threads", allreduce_threads)),
            )
            oneshot_max_b = int(
                self.policy.get(
                    "ar_oneshot_max_bytes", self.runtime_config.sail_ar_oneshot_max_bytes
                )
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
                oneshot_max_bytes=oneshot_max_b,
                pccl_min_bytes=pccl_min_b,
                ar_algo="flat",
                max_bf16_ar_elements=max(self.max_step_tokens, 2048) * self.cfg.hidden_size,
                max_f32_ar_elements=max(self.max_step_tokens, 2048) * 16,
                max_bf16_ag_input_elements=self.max_sample_rows * self.vocab_per_rank,
                max_top2_rows=max(self.max_step_tokens, 512),
            )

        # RoPE cos/sin table
        self.cos_gpu, self.sin_gpu = _build_rope_cos_sin(
            self.rotary_dim, self.max_model_len + 64, self.cfg.rope_theta, self.device
        )

        # GDN state dtype & APC recurrent checkpoint config
        policy_gdn_dtype = str(
            self.policy.get("gdn_state_dtype", self.runtime_config.sail_gdn_state_dtype)
        )
        self.ssm_state_dtype_name = resolve_sail_gdn_state_dtype_name(
            policy_gdn_dtype, world_size=self.world_size
        )
        self.ssm_state_dtype = (
            torch.bfloat16 if self.ssm_state_dtype_name == "bf16" else torch.float32
        )
        self.num_recurrent_checkpoints = int(self.runtime_config.num_recurrent_checkpoints)
        self._apc_conv_states: torch.Tensor | None = None
        self._apc_ssm_states: torch.Tensor | None = None
        self._apc_save_slot_ids_cpu: torch.Tensor | None = None
        self._apc_save_slot_ids_gpu: torch.Tensor | None = None
        self._apc_restore_src_cpu: torch.Tensor | None = None
        self._apc_restore_src_gpu: torch.Tensor | None = None
        self._apc_restore_dst_cpu: torch.Tensor | None = None
        self._apc_restore_dst_gpu: torch.Tensor | None = None

        # Load weights & vision tower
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

        # Capture decode CUDA Graphs
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.decode_graph_enabled = os.environ.get("XENGINE_DISABLE_CUDA_GRAPH", "0") != "1"
        if self.decode_graph_enabled:
            self._capture_decode_graphs()

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
            policy_result=self.runtime_config.sail_policy_load_result,
        )

    def _pinned_to_gpu(self, tensor_cpu: torch.Tensor) -> torch.Tensor:
        return tensor_cpu.contiguous().to(self.device, non_blocking=False)

    def _all_reduce(self, tensor: torch.Tensor, *, skip_collectives: bool = False) -> torch.Tensor:
        if self.icn_comm is None or skip_collectives:
            return tensor
        return self.icn_comm.all_reduce_bf16(tensor, output=self.ar_out_buf[: tensor.shape[0]])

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

        def load_full(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return self._pinned_to_gpu(get_slice(name)[:].to(dtype))

        r = self.rank
        self.embed_w = load_full("model.language_model.embed_tokens.weight")
        self.final_norm_w = load_full("model.language_model.norm.weight")

        lm_dtype = torch.float32 if self.lm_head_dtype_name == "fp32" else torch.bfloat16
        self.lm_head_w = self._pinned_to_gpu(
            get_slice("lm_head.weight")[self.vocab_start : self.vocab_start + self.vocab_per_rank].to(
                lm_dtype
            )
        )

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
            mlp = _DenseMlpWeights(
                w_gate_up=self._pinned_to_gpu(torch.cat([w_gate, w_up], dim=0).to(torch.bfloat16)),
                w_down=self._pinned_to_gpu(w_down.to(torch.bfloat16)),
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
                        input_norm_w=in_norm,
                        post_attn_norm_w=post_norm,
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
                w_qkv = self._pinned_to_gpu(torch.cat(groups, dim=0).to(torch.bfloat16))
                qo_l = self.q_out_local_dim
                w_o_proj = self._pinned_to_gpu(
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
        num_pages_alloc = self.num_kv_pages + 1

        # Paged KV cache: [num_full_layers, n_kv_heads_local, num_pages, page_size, 256]
        self.k_cache = torch.zeros(
            (self.num_full_layers, self.n_kv_heads_local, num_pages_alloc, self.page_block_tokens, 256),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.v_cache = torch.zeros(
            (self.num_full_layers, self.n_kv_heads_local, num_pages_alloc, self.page_block_tokens, 256),
            dtype=torch.bfloat16,
            device=dev,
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

        # Optional APC recurrent checkpoint pool
        if self.num_recurrent_checkpoints > 0:
            n_ckpt = self.num_recurrent_checkpoints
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

        # Scratch workspaces (refresh-in-place for CUDA Graphs & zero-alloc GEMMs)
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
        self.gqa_group_out_buf = torch.empty((max_t, self.n_q_per_kv * 256), dtype=torch.bfloat16, device=dev)
        self.attn_out_buf = torch.empty((max_t, self.q_out_local_dim), dtype=torch.bfloat16, device=dev)
        self.gqa_partial_out = torch.empty((max_t, self.n_q_heads_local, 8, 256), dtype=torch.float32, device=dev)
        self.gqa_partial_lse = torch.empty((max_t, self.n_q_heads_local, 8), dtype=torch.float32, device=dev)
        self.mlp_act_buf = torch.empty((max_t, self.inter_local), dtype=torch.bfloat16, device=dev)
        max_gdn_chunk_slots = (max_t + 63) // 64 + max_s + 1
        n_vh = self.n_v_heads_local
        self.gdn_wy_ws: dict[str, torch.Tensor] = {
            "q_norm": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "k_norm": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "g_cum": torch.empty((max_t, n_vh), dtype=torch.float32, device=dev),
            "w": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "u": torch.empty((max_t, n_vh, 128), dtype=torch.bfloat16, device=dev),
            "a_ws": torch.empty(
                (max_gdn_chunk_slots * n_vh, 64, 64), dtype=torch.float32, device=dev
            ),
        }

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
        self.row_seq_ids_cpu = torch.zeros(max_t, dtype=torch.int32, pin_memory=True)
        self.row_seq_ids_gpu = torch.zeros(max_t, dtype=torch.int32, device=dev)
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
        self.local_logits_buf = torch.empty(
            (self.max_sample_rows, self.vocab_per_rank), dtype=torch.bfloat16, device=dev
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
        self.full_logits_ag_buf = torch.empty(
            (min(sr_cap, 64), self.world_size * self.vocab_per_rank),
            dtype=torch.bfloat16,
            device=dev,
        )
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

    def _forward_backbone(
        self,
        *,
        rows: int,
        num_seqs: int,
        num_active_rows: int,
        is_decode: bool,
        max_seq_len: int = 0,
        mm_embeds_override: torch.Tensor | None = None,
        mm_cos_row: torch.Tensor | None = None,
        mm_sin_row: torch.Tensor | None = None,
        save_slot_ids_gpu: torch.Tensor | None = None,
        save_chunk_aligned: bool = False,
        skip_collectives: bool = False,
    ) -> torch.Tensor:
        tok_ids = self.token_ids_gpu[:rows]
        positions = self.positions_gpu[:rows]
        rope_positions = self.rope_positions_gpu[:rows]
        req_slots = self.req_slots_gpu[:rows]
        slot_mapping = self.slot_mapping_gpu[:rows]

        hidden = self.hidden_buf[:rows]
        if mm_embeds_override is not None:
            hidden.copy_(mm_embeds_override)
        else:
            torch.index_select(self.embed_w, 0, tok_ids, out=hidden)

        normed = self.normed_buf[:rows]
        q_g_dim = self.n_q_per_kv * 256
        use_fused_norm = self.rmsnorm_backend == "fused_residual"

        # Initial input RMSNorm for layer 0
        group_zero_centered_rmsnorm(
            hidden, self.layers[0].input_norm_w, group_size=self.cfg.hidden_size, eps=self.cfg.rms_norm_eps, out=normed
        )

        for idx, layer in enumerate(self.layers):
            if isinstance(layer, _LinearLayerWeights):
                qkvzba = torch.mm(normed, layer.w_qkvzba.T, out=self.qkvzba_buf[:rows])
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
                        gate_silu=self.gdn_gate_silu,
                    )
                else:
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
                        gate_silu=self.gdn_gate_silu,
                    )
                sub_out = torch.mm(attn_normed, layer.w_out_proj.T, out=self.sub_out_buf[:rows])
            else:
                qkv_all = torch.mm(normed, layer.w_qkv.T, out=self.qkv_all_buf[:rows]).view(
                    rows, self.n_kv_heads_local, self.qkv_group_dim
                )
                use_row_cs = (not is_decode) and (mm_cos_row is not None and mm_sin_row is not None)
                eff_cos = mm_cos_row if use_row_cs else self.cos_gpu
                eff_sin = mm_sin_row if use_row_cs else self.sin_gpu
                assert eff_cos is not None and eff_sin is not None
                prologue_pos = self._row_idx_i32_gpu[:rows] if use_row_cs else rope_positions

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
                        page_size=self.page_block_tokens,
                    )
                else:
                    for kv_h in range(self.n_kv_heads_local):
                        q_g = q_all[:, kv_h * self.n_q_per_kv : (kv_h + 1) * self.n_q_per_kv, :].contiguous()
                        gate_g = gate_all[:, kv_h * self.n_q_per_kv : (kv_h + 1) * self.n_q_per_kv, :].contiguous()
                        g_out = qwen4_paged_gqa_prefill_varlen_gated(
                            q_g,
                            gate_g,
                            self.k_cache[layer.kv_idx, kv_h],
                            self.v_cache[layer.kv_idx, kv_h],
                            self.block_table_gpu[:num_seqs],
                            self.row_seq_ids_gpu[:rows],
                            positions,
                            out_buf=self.gqa_group_out_buf,
                            partial_out_buf=self.gqa_partial_out[:, : self.n_q_per_kv],
                            partial_lse_buf=self.gqa_partial_lse[:, : self.n_q_per_kv],
                            page_size=self.page_block_tokens,
                            query_start_loc=self.query_start_loc_gpu,
                            num_seqs=num_seqs,
                            max_seq_len=max_seq_len,
                            n_q_heads=self.n_q_per_kv,
                        )
                        self.attn_out_buf[:rows, kv_h * q_g_dim : (kv_h + 1) * q_g_dim].copy_(g_out)
                sub_out = torch.mm(self.attn_out_buf[:rows], layer.w_o_proj.T, out=self.sub_out_buf[:rows])

            sub_out = self._all_reduce(sub_out, skip_collectives=skip_collectives)

            # Residual add + post_attention_layernorm
            if use_fused_norm:
                add_zero_centered_rmsnorm(
                    hidden, sub_out, layer.post_attn_norm_w, eps=self.cfg.rms_norm_eps, out=normed
                )
            else:
                hidden.add_(sub_out)
                group_zero_centered_rmsnorm(
                    hidden, layer.post_attn_norm_w, group_size=self.cfg.hidden_size, eps=self.cfg.rms_norm_eps, out=normed
                )

            # Dense SwiGLU MLP (zero-alloc preallocated GEMM buffers)
            gate_up = torch.mm(normed, layer.mlp.w_gate_up.T, out=self.mlp_gate_up_buf[:rows])
            act = fused_swiglu_bf16(gate_up, out=self.mlp_act_buf, backend=self.mlp_swiglu_backend)
            mlp_out = torch.mm(act, layer.mlp.w_down.T, out=self.mlp_out_buf[:rows])
            mlp_out = self._all_reduce(mlp_out, skip_collectives=skip_collectives)

            # Residual add + next layer input_layernorm (or final_norm)
            next_norm_w = (
                self.layers[idx + 1].input_norm_w
                if idx + 1 < len(self.layers)
                else self.final_norm_w
            )
            if use_fused_norm:
                add_zero_centered_rmsnorm(
                    hidden, mlp_out, next_norm_w, eps=self.cfg.rms_norm_eps, out=normed
                )
            else:
                hidden.add_(mlp_out)
                group_zero_centered_rmsnorm(
                    hidden, next_norm_w, group_size=self.cfg.hidden_size, eps=self.cfg.rms_norm_eps, out=normed
                )

        return normed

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
        if self.lm_head_w.dtype == torch.float32:
            local_logits = F.linear(h_sel.float(), self.lm_head_w).to(torch.bfloat16).contiguous()
        elif num_sample <= self.local_logits_buf.shape[0]:
            local_logits = torch.mm(h_sel, self.lm_head_w.T, out=self.local_logits_buf[:num_sample])
        else:
            local_logits = F.linear(h_sel, self.lm_head_w).contiguous()

        if not skip_argmax:
            if self.icn_comm is not None:
                self.icn_comm.gather_top2_from_logits(
                    local_logits,
                    local_top2_vals_buf=self.local_top2_vals_buf[:num_sample],
                    local_top2_ids_buf=self.local_top2_ids_buf[:num_sample],
                    out_tokens=self.out_tokens_gpu[:num_sample],
                    out_logprob_bits=self.out_logprobs_gpu[:num_sample],
                    vocab_per_rank=self.vocab_per_rank,
                )
            else:
                # TP=1 local exact top-2 + log-softmax logprobs
                logits_f32 = local_logits.float()
                top2_vals, top2_ids = torch.topk(logits_f32, k=2, dim=-1)
                lse = torch.logsumexp(logits_f32, dim=-1, keepdim=True)
                top2_lps = (top2_vals - lse).to(torch.float32)
                self.out_tokens_gpu[:num_sample].copy_(top2_ids.to(torch.int32))
                self.out_logprobs_gpu[:num_sample].copy_(top2_lps.view(torch.int32))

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
        if (
            self.icn_comm is not None
            and not use_penalty
            and not use_logit_mask
            and num_sample > 0
            and num_sample <= self.icn_comm.max_top2_rows
            and num_sample <= self.samp_temps_cpu.shape[0]
        ):
            tk_np = plan.top_k(num_sample)
            tp_np = plan.top_p(num_sample)
            if bool((tk_np <= 0).all()) and bool((tp_np >= 1.0).all()):
                np.copyto(self.samp_temps_cpu.numpy()[:num_sample], plan.temperatures(num_sample))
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
                    vocab_offset=self.vocab_start,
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

        if self.icn_comm is not None:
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
            logits_full = full_ag[:, : self.cfg.vocab_size]
        else:
            logits_full = local_logits[:, : self.cfg.vocab_size]

        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=logits_full,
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

    def _warmup_prefill_kernels(self) -> None:
        for t in (1, 16, 64):
            if t > self.max_step_tokens:
                continue
            self.token_ids_gpu[:t].zero_()
            self.positions_gpu[:t].copy_(torch.arange(t, dtype=torch.int32, device=self.device))
            self.rope_positions_gpu[:t].copy_(self.positions_gpu[:t])
            self.req_slots_gpu[:t].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:t].fill_(self.dummy_page * self.page_block_tokens)
            self.row_seq_ids_gpu[:t].zero_()
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = t
            self.seq_lens_gpu[0] = t
            self.block_table_gpu[0].fill_(self.dummy_page)
            h = self._forward_backbone(
                rows=t,
                num_seqs=1,
                num_active_rows=t,
                is_decode=False,
                max_seq_len=t,
                skip_collectives=True,
            )
            self._sample_rows_into_argmax(h, None, 1, skip_argmax=True)
        torch.cuda.synchronize(self.device)

    def _capture_decode_graphs(self) -> None:
        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_seqs and b <= self.max_step_tokens]
        for b in buckets:
            self.token_ids_gpu[:b].zero_()
            self.positions_gpu[:b].fill_(1)
            self.rope_positions_gpu[:b].fill_(1)
            self.req_slots_gpu[:b].fill_(self.dummy_slot)
            self.slot_mapping_gpu[:b].fill_(self.dummy_page * self.page_block_tokens)
            self.seq_lens_gpu[:b].fill_(2)
            self.block_table_gpu[:b].fill_(self.dummy_page)
            # Warmup run
            h = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
            self._sample_rows_into_argmax(h, None, b)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                h_g = self._forward_backbone(rows=b, num_seqs=b, num_active_rows=b, is_decode=True)
                self._sample_rows_into_argmax(h_g, None, b)
            self.decode_graphs[b] = g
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
                "received StepOpcode::EncodeMultimodal on a text-only Qwen35DenseSailStepRunner"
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

        # APC recurrent checkpoint restore on prefill
        apc_save_ids_np: np.ndarray | None = None
        if self.num_recurrent_checkpoints > 0 and not is_decode:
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
                qwen4_batch_rollback_states(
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

        bucket = (
            select_decode_bucket(num_seqs, min(self.max_seqs, 128))
            if (is_decode and self.decode_graph_enabled)
            else 0
        )
        use_graph = bucket > 0 and bucket in self.decode_graphs
        copy_rows = bucket if use_graph else total_tokens
        copy_seqs = bucket if use_graph else num_seqs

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

        # Compute slot_mapping & block_table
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
            rseq_c = self.row_seq_ids_cpu[:total_tokens].numpy()
            for s_i in range(num_seqs):
                rseq_c[int(q_start_np[s_i]) : int(q_start_np[s_i + 1])] = s_i
            self.row_seq_ids_gpu[:total_tokens].copy_(
                self.row_seq_ids_cpu[:total_tokens], non_blocking=True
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
        if use_graph:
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
        else:
            save_gpu: torch.Tensor | None = None
            save_aligned = False
            if apc_save_ids_np is not None and self._apc_save_slot_ids_cpu is not None and self._apc_save_slot_ids_gpu is not None:
                self._apc_save_slot_ids_cpu[:total_tokens].numpy()[:] = apc_save_ids_np
                self._apc_save_slot_ids_gpu[:total_tokens].copy_(
                    self._apc_save_slot_ids_cpu[:total_tokens], non_blocking=True
                )
                save_gpu = self._apc_save_slot_ids_gpu[:total_tokens]
                save_aligned = are_qwen4_save_slots_chunk_aligned(q_start_np, apc_save_ids_np)

            max_seq_len = int(np.max(np.diff(q_start_np))) if not is_decode else 1
            final_hidden = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                num_active_rows=total_tokens,
                is_decode=is_decode,
                max_seq_len=max_seq_len,
                mm_embeds_override=mm_embeds_override,
                mm_cos_row=mm_cos_row,
                mm_sin_row=mm_sin_row,
                save_slot_ids_gpu=save_gpu,
                save_chunk_aligned=save_aligned,
            )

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

        # Update device-resident last token for pipelined decode
        sample_slots_out = [int(slot_np[int(r_i)]) for r_i in sample_rows_np]
        if num_sample > 0:
            self.slots_cpu[:num_sample].numpy()[:] = np.asarray(sample_slots_out, dtype=np.int64)
            self.slots_gpu[:num_sample].copy_(self.slots_cpu[:num_sample], non_blocking=True)
            self.slot_last_tok_gpu.index_copy_(
                0, self.slots_gpu[:num_sample], self.out_tokens_gpu[:num_sample, 0].to(torch.int64)
            )
            if self.is_result_rank:
                self._out_tokens_cpu[parity][:num_sample].copy_(
                    self.out_tokens_gpu[:num_sample], non_blocking=True
                )
                self._out_logprobs_cpu[parity][:num_sample].copy_(
                    self.out_logprobs_gpu[:num_sample], non_blocking=True
                )

        self.end_events[parity].record()
        return _LaunchedStep(parity=parity, num_out=num_sample, sample_slots_out=sample_slots_out)

    @torch.inference_mode()
    def finish(self, step: _LaunchedStep | None) -> tuple[list[SeqResult], int]:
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
        if self.icn_comm is not None:
            self.icn_comm.signal_abort()

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if abort:
            self.signal_abort()
        if self.icn_comm is not None:
            self.icn_comm.close()
        if self.exchange_group is not None and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
