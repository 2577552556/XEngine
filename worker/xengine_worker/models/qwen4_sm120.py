# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit TP=1/2/4/8 BF16 SM120 runner for Qwen/Qwen4-35B-A3B (`qwen4_moe`) in xengine.

Architecture (`Qwen4MoeForConditionalGeneration` text backbone, `TP in {1,2,4,8}`, `sm_120`):
- 40 layers: 10 x (3 x GatedDeltaNet with `output_gate_type="sigmoid"` + 1 x Qwen Sparse
  Attention (`QSA`, Block-4 compressed-K indexer, Top-512 block budget)), each with 256-expert
  Top-8 BF16 MoE + sigmoid-gated shared expert
- 4-stream Hyper-Connections (`hc_count=4`, `hc_lowrank=256`, `hc_hidden=8192`) with mandatory
  post-combine BF16 rounding before the next `GroupedGemmaRMSNorm`, plus final
  `hyper_connection_mixer` (`[T, 8192] -> [T, 2048]`, no `model.norm`)
- Layer-1 Per-Layer Embedding (`PLE`, `ple_layer_ids=[2]`): 16 SplitMix64 n-gram heads across
  128 pre-sharded embedding tables (`128 / TP` shards/rank; auto-offloaded to zero-copy UVA
  pinned host DRAM at `TP=1` so full BF16 weights fit inside one 84 GiB RTX 6000D), signed-sqrt
  sigmoid gating, and 9-frame dilated (`k=4, d=3`) depthwise causal conv1d
- Full-40-layer CUDA Graphs across decode buckets and speculative verify buckets (`W = k + 1`),
  preserving pre-mixer `hyper_buf [T, 8192]` for `Qwen4MtpDrafter`
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from xengine_worker.exec_audit import ExecutionPathAuditor
from evokernels.sm120.qwen35_ops import (
    get_qwen35_cuda_ext,
    allocate_b12x_nvfp4_workspaces,
    build_b12x_nvfp4_weight_views,
    linear_attn_decode_step,
    linear_attn_decode_step_grouped,
    linear_attn_decode_step_vk6,
    linear_attn_prefill_varlen,
    linear_attn_prefill_varlen_grouped,
    linear_attn_prefill_varlen_vk6,
    linear_attn_spec_verify,
    linear_attn_spec_verify_grouped,
    linear_attn_tree_commit,
    max_moe_tiles_for_rows,
    max_moe_tiles_for_rows_512,
    skinny_linear,
    sparse_moe_bf16_512_tp8_forward,
    sparse_moe_nvfp4_tp8_forward,
    sparse_moe_tp8_forward,
)
from evokernels.sm120.certified_lm_head import CertifiedArgmaxHead
from evokernels.sm120.qwen4_ops import (
    qwen4_projection,
    gather_gdn_group_outputs,
    grouped_zero_centered_rmsnorm,
    hc_combine,
    hc_combine_and_grouped_rmsnorm,
    hc_mix_from_normed,
    paged_qsa_decode_gated,
    paged_qsa_prefill_varlen_gated,
    ple_gate_and_conv_decode,
    ple_gate_and_conv_varlen,
    ple_ngram_lookup_decode,
    ple_ngram_lookup_varlen,
    qwen4_qsa_prologue_decode,
    qwen4_qsa_prologue_varlen,
    widen_streams_4x,
)
from evokernels.sm120.shm_allreduce import HostMappedShmAllReduce
from xengine_worker.models._qwen4_common import has_nvfp4_experts
from xengine_worker.models._qwen4_mxfp8 import decode_mxfp8, unpack_nvfp4_embedding
from xengine_worker.models.qwen35_moe import (
    _LaunchedStep,
    _Tp8ArgmaxShmChannel,
    _build_rope_caches,
)
from xengine_worker.multimodal import (
    Qwen4VisionConfig,
    Qwen4VisionTower,
    SlotMultimodalState,
    load_staged_manifest,
    merge_qwen4_multimodal_prefill,
)
from xengine_worker.p2p_probe import P2pTopologyReport, configure_adaptive_p2p_env
from xengine_worker.sampler import SlotPenaltyState, sample_tp8_logits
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
from xengine_worker.spec_decode import (
    VerifiedSequence,
    compute_spec_scratch_pool_plan,
    seq_results,
    speculative_scratch_slot,
    verify_batch,
)


def _advise_hugepage(tensor: torch.Tensor) -> None:
    """Best-effort `madvise(MADV_HUGEPAGE)` on a pinned CPU tensor (Linux) to cut IOMMU TLB misses."""
    if sys.platform != "linux" or tensor.is_cuda or tensor.numel() == 0:
        return
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        addr = int(tensor.data_ptr())
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        page_sz = 4096
        aligned_addr = addr & ~(page_sz - 1)
        aligned_len = nbytes + (addr - aligned_addr)
        libc.madvise(ctypes.c_void_p(aligned_addr), ctypes.c_size_t(aligned_len), ctypes.c_int(14))
    except OSError:
        return


@dataclass(frozen=True)
class Qwen4MoeTextConfig:
    """Validated architectural constants for Qwen4-35B-A3B (`qwen4_moe`) text backbone."""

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
    ngram_size: int
    heads_per_ngram: int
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
    def from_model_dir(cls, model_dir: Path) -> Qwen4MoeTextConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc: dict[str, Any] = raw.get("text_config", raw)
        rope = tc.get("rope_parameters", {})
        eos_raw = tc.get("eos_token_id", 248044)
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        layer_types = tuple(tc["layer_types"])
        cfg = cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_hidden_layers=int(tc["num_hidden_layers"]),
            layer_types=layer_types,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_key_value_heads=int(tc["num_key_value_heads"]),
            head_dim=int(tc["head_dim"]),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(tc["linear_conv_kernel_dim"]),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")).lower(),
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
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
        )
        is_qwen4_35b = (
            cfg.hidden_size == 2048
            and cfg.hc_lowrank == 256
            and cfg.num_attention_heads == 16
            and cfg.linear_num_value_heads == 32
            and cfg.num_experts == 256
            and cfg.num_experts_per_tok == 8
            and cfg.moe_intermediate_size == 512
            and cfg.shared_expert_intermediate_size == 512
        )
        is_qwen38_flash_next = (
            cfg.hidden_size == 2560
            and cfg.hc_lowrank == 320
            and cfg.num_attention_heads == 24
            and cfg.linear_num_value_heads == 48
            and cfg.num_experts == 512
            and cfg.num_experts_per_tok == 10
            and cfg.moe_intermediate_size == 640
            and cfg.shared_expert_intermediate_size == 640
        )
        if (
            not (is_qwen4_35b or is_qwen38_flash_next)
            or cfg.hc_count != 4
            or len(cfg.layer_types) != cfg.num_hidden_layers
            or cfg.num_key_value_heads != 2
            or cfg.head_dim != 256
            or cfg.indexer_n_heads != 4
            or cfg.indexer_kv_heads != 1
            or cfg.indexer_head_dim != 128
            or cfg.indexer_budget != 2048
            or cfg.indexer_compress_ratio != 4
            or cfg.linear_num_key_heads != 16
            or cfg.linear_key_head_dim != 128
            or cfg.linear_value_head_dim != 128
            or cfg.linear_conv_kernel_dim != 4
            or cfg.output_gate_type not in {"sigmoid", "silu"}
            or cfg.vocab_size % 8 != 0
            or len(cfg.ple_layer_ids) > 1
        ):
            raise ValueError(f"Unsupported Qwen4 MoE SM120 shape profile: {cfg}")
        return cfg

    @property
    def hc_hidden(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def ple_head_dim(self) -> int:
        return self.ple_embed_dim // 16

    @property
    def linear_v_per_k(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads


@dataclass
class Qwen4HcWeights:
    hc_norm_w: torch.Tensor  # [8192] bf16
    w_down_inj: torch.Tensor  # [260, 8192] or [256, 8192] bf16
    w_up: torch.Tensor  # [8192, 256] bf16
    has_inject: bool


@dataclass
class Qwen4PleWeights:
    layer_idx: int
    ngram_shard: torch.Tensor  # [local_rows, ple_head_dim] bf16 or fp8
    row_start: int
    row_end: int
    layer_multipliers: torch.Tensor  # [3] int64
    head_vocab_sizes: torch.Tensor  # [16] int64
    head_offsets: torch.Tensor  # [16] int64
    w_ple_kv: torch.Tensor  # [5*hidden, hidden] bf16
    norm_key_w: torch.Tensor  # [4*hidden] bf16
    norm_query_w: torch.Tensor  # [4*hidden] bf16
    norm_conv_w: torch.Tensor  # [4*hidden] bf16
    conv_w: torch.Tensor  # [4*hidden, 4] bf16
    ple_scale: float = 1.0


@dataclass
class Qwen4Nvfp4MoeExtra:
    w1_sf: torch.Tensor
    w1_alpha: torch.Tensor
    w1_input_scale: torch.Tensor
    w2_sf: torch.Tensor
    w2_alpha: torch.Tensor
    w2_alpha_w4a16: torch.Tensor
    w2_input_scale: torch.Tensor
    b12x_weight_views: Any | None = None


@dataclass
class Qwen4LinearLayerWeights:
    attn_hc: Qwen4HcWeights
    mlp_hc: Qwen4HcWeights
    w_qkvzba: torch.Tensor
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    gated_norm_w: torch.Tensor
    w_out_proj: torch.Tensor
    w_router_shared_gu: torch.Tensor
    w_shared_down: torch.Tensor
    w_experts_gate_up: torch.Tensor
    w_experts_down: torch.Tensor
    state_layer_idx: int
    w_experts_gate_up_scale: torch.Tensor | None = None
    w_experts_down_scale: torch.Tensor | None = None
    nvfp4_moe: Qwen4Nvfp4MoeExtra | None = None


@dataclass
class Qwen4QsaLayerWeights:
    attn_hc: Qwen4HcWeights
    mlp_hc: Qwen4HcWeights
    w_qkv_idx: torch.Tensor
    q_norm_w: torch.Tensor  # [256] bf16
    k_norm_w: torch.Tensor  # [256] bf16
    idx_q_norm_w: torch.Tensor  # [128] bf16
    idx_k_norm_w: torch.Tensor  # [128] bf16
    w_o_proj: torch.Tensor
    w_router_shared_gu: torch.Tensor
    w_shared_down: torch.Tensor
    w_experts_gate_up: torch.Tensor
    w_experts_down: torch.Tensor
    kv_layer_idx: int
    w_experts_gate_up_scale: torch.Tensor | None = None
    w_experts_down_scale: torch.Tensor | None = None
    nvfp4_moe: Qwen4Nvfp4MoeExtra | None = None


class _Qwen4SafetensorReader:
    """Lazy safetensors slice reader supporting both sharded and single-file checkpoints."""

    def __init__(self, model_dir: Path, *, quant_config: dict[str, Any] | None = None) -> None:
        self._mxfp8_weights: set[str] = set()
        for name, entry in ((quant_config or {}).get("quantized_layers") or {}).items():
            if isinstance(entry, dict) and entry.get("quant_algo") == "MXFP8":
                if entry.get("group_size") != 32:
                    raise ValueError(f"Unsupported MXFP8 group size for {name}")
                self._mxfp8_weights.add(f"{name}.weight")
        self.model_dir: Path = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            raw_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))[
                "weight_map"
            ]
        else:
            single = model_dir / "model.safetensors"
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
        if key in self._mxfp8_weights:
            return decode_mxfp8(handle.get_tensor(key), self.get_tensor(f"{key}_scale"))
        return handle.get_slice(key)

    def get_tensor(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        handle = self._handles.get(shard_name)
        if handle is None:
            handle = safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
            self._handles[shard_name] = handle
        return handle.get_tensor(key)

    def close(self) -> None:
        self._handles.clear()


def load_qwen4_hc_weights(
    reader: _Qwen4SafetensorReader,
    hc_prefix: str,
    device: torch.device,
    *,
    has_inject: bool,
) -> Qwen4HcWeights:
    hc_norm_w = (
        reader.get_slice(f"{hc_prefix}hc_norm.weight")[:]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    w_down = reader.get_slice(f"{hc_prefix}input_mix_weight_down.weight")[:].to(
        device=device, dtype=torch.bfloat16, non_blocking=True
    )
    if has_inject:
        w_inj = reader.get_slice(f"{hc_prefix}block_inject_weight.weight")[:].to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
        w_down_inj = torch.cat([w_down, w_inj], dim=0).contiguous()
    else:
        w_down_inj = w_down.contiguous()
    w_up = (
        reader.get_slice(f"{hc_prefix}input_mix_weight_up.weight")[:]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    return Qwen4HcWeights(
        hc_norm_w=hc_norm_w,
        w_down_inj=w_down_inj,
        w_up=w_up,
        has_inject=has_inject,
    )


class _SingleGpuArgmaxChannel:
    """Zero-IPC single-GPU Top-2 argmax adapter matching `_Tp8ArgmaxShmChannel`."""

    def __init__(self, *, device: torch.device) -> None:
        self.device = device
        self._qwen_ext = get_qwen35_cuda_ext()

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
        del local_top2_vals, local_top2_ids, vocab_per_rank
        rows = logits.shape[0]
        stream_handle = torch.cuda.current_stream(self.device).cuda_stream
        self._qwen_ext.launch_local_top2_bf16(
            logits,
            out_logprob_bits.view(torch.float32),
            out_tokens,
            rows,
            stream_handle,
        )

    def signal_abort(self) -> None:
        pass

    def close(self, *, abort: bool = False) -> None:
        del abort


def _swizzle_nvfp4_sf_6d(sf_fp8: torch.Tensor) -> torch.Tensor:
    """Convert `[E, N_pad, K_blocks]` FP8 block-16 scales to SM120 6D MMA swizzled layout."""
    import flashinfer

    e_dim, n_dim, kb_dim = sf_fp8.shape
    sw = flashinfer.nvfp4_block_scale_interleave(sf_fp8.view(torch.uint8)).view(
        torch.float8_e4m3fn
    )
    return sw.view(e_dim, n_dim // 128, kb_dim // 4, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)


def load_qwen4_moe_weights(
    reader: _Qwen4SafetensorReader,
    mlp_prefix: str,
    rank: int,
    world_size: int,
    device: torch.device,
    *,
    offload_experts_to_host: bool = False,
    num_experts: int = 256,
    moe_intermediate_size: int = 512,
    hidden_size: int = 2048,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    Qwen4Nvfp4MoeExtra | None,
]:
    inter_local = moe_intermediate_size // world_size
    c0 = rank * inter_local
    c1 = (rank + 1) * inter_local
    router_w = reader.get_slice(f"{mlp_prefix}gate.weight")[:].to(
        device=device, dtype=torch.bfloat16, non_blocking=True
    )
    sh_gate_w = reader.get_slice(f"{mlp_prefix}shared_expert_gate.weight")[:].to(
        device=device, dtype=torch.bfloat16, non_blocking=True
    )
    sh_gate_pad = torch.zeros((8, hidden_size), dtype=torch.bfloat16, device=device)
    sh_gate_pad[0:1].copy_(sh_gate_w)
    sh_gp = reader.get_slice(f"{mlp_prefix}shared_expert.gate_proj.weight")[c0:c1, :].to(
        device=device, dtype=torch.bfloat16, non_blocking=True
    )
    sh_up = reader.get_slice(f"{mlp_prefix}shared_expert.up_proj.weight")[c0:c1, :].to(
        device=device, dtype=torch.bfloat16, non_blocking=True
    )
    w_router_shared_gu = torch.cat([router_w, sh_gate_pad, sh_gp, sh_up], dim=0).contiguous()

    w_shared_down = (
        reader.get_slice(f"{mlp_prefix}shared_expert.down_proj.weight")[:, c0:c1]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )

    if has_nvfp4_experts(reader.weight_map, mlp_prefix):
        # ModelOpt NVFP4 TP=8 sliced (`inter_local=80`, zero-padded to `I_pad=128` for SM120 b12x MMA).
        # FC1 layout is `up_first`: `[0:I_pad]=up`, `[I_pad:2*I_pad]=gate`.
        i_pad = ((inter_local + 127) // 128) * 128
        w1_u8 = torch.zeros((num_experts, 2 * i_pad, hidden_size // 2), dtype=torch.uint8)
        w1_sf = torch.zeros((num_experts, 2 * i_pad, hidden_size // 16), dtype=torch.float8_e4m3fn)
        w1_s2 = torch.empty((num_experts,), dtype=torch.float32)
        w1_is = torch.empty((num_experts,), dtype=torch.float32)

        w2_u8 = torch.zeros((num_experts, hidden_size, i_pad // 2), dtype=torch.uint8)
        w2_sf = torch.zeros((num_experts, hidden_size, i_pad // 16), dtype=torch.float8_e4m3fn)
        w2_s2 = torch.empty((num_experts,), dtype=torch.float32)
        w2_is = torch.empty((num_experts,), dtype=torch.float32)

        c0_b = c0 // 2
        c1_b = c1 // 2
        c0_s = c0 // 16
        c1_s = c1 // 16
        for e_idx in range(num_experts):
            ep = f"{mlp_prefix}experts.{e_idx}."
            w1_u8[e_idx, :inter_local].copy_(reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :])
            w1_u8[e_idx, i_pad : i_pad + inter_local].copy_(
                reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :]
            )
            w1_sf[e_idx, :inter_local].copy_(
                reader.get_slice(f"{ep}up_proj.weight_scale")[c0:c1, :]
            )
            w1_sf[e_idx, i_pad : i_pad + inter_local].copy_(
                reader.get_slice(f"{ep}gate_proj.weight_scale")[c0:c1, :]
            )
            w1_s2[e_idx] = reader.get_tensor(f"{ep}gate_proj.weight_scale_2")
            w1_is[e_idx] = reader.get_tensor(f"{ep}gate_proj.input_scale")

            w2_u8[e_idx, :, : inter_local // 2].copy_(
                reader.get_slice(f"{ep}down_proj.weight")[:, c0_b:c1_b]
            )
            w2_sf[e_idx, :, : inter_local // 16].copy_(
                reader.get_slice(f"{ep}down_proj.weight_scale")[:, c0_s:c1_s]
            )
            w2_s2[e_idx] = reader.get_tensor(f"{ep}down_proj.weight_scale_2")
            w2_is[e_idx] = reader.get_tensor(f"{ep}down_proj.input_scale")

        w1_u8_g = w1_u8.to(device=device, non_blocking=True)
        w2_u8_g = w2_u8.to(device=device, non_blocking=True)
        w1_sf_g = _swizzle_nvfp4_sf_6d(w1_sf.to(device=device, non_blocking=True))
        w2_sf_g = _swizzle_nvfp4_sf_6d(w2_sf.to(device=device, non_blocking=True))
        w1_s2_g = w1_s2.to(device=device, non_blocking=True)
        w1_is_g = w1_is.to(device=device, non_blocking=True)
        w2_s2_g = w2_s2.to(device=device, non_blocking=True)
        w2_is_g = w2_is.to(device=device, non_blocking=True)
        w1_alpha_folded = (w1_s2_g * w1_is_g).contiguous()
        w2_alpha_folded = (w2_s2_g * w2_is_g).contiguous()
        wv = build_b12x_nvfp4_weight_views(
            w1_u8=w1_u8_g,
            w1_sf_6d=w1_sf_g,
            w2_u8=w2_u8_g,
            w2_sf_6d=w2_sf_g,
            w1_alpha_folded=w1_alpha_folded,
            w2_alpha_folded=w2_alpha_folded,
            hidden_size=hidden_size,
            inter_pad=i_pad,
            num_experts=num_experts,
        )
        # Drop duplicate 6D scale buffers once `_WeightViews` holds its contiguous scale copies.
        if wv is not None:
            w1_sf_g = wv.w1_scale_storage
            w2_sf_g = wv.w2_scale_storage
        nvfp4_extra = Qwen4Nvfp4MoeExtra(
            w1_sf=w1_sf_g,
            w1_alpha=w1_s2_g,
            w1_input_scale=w1_is_g,
            w2_sf=w2_sf_g,
            w2_alpha=w2_alpha_folded,
            w2_alpha_w4a16=w2_s2_g,
            w2_input_scale=w2_is_g,
            b12x_weight_views=wv,
        )
        return (
            w_router_shared_gu,
            w_shared_down,
            w1_u8_g,
            w2_u8_g,
            None,
            None,
            nvfp4_extra,
        )

    fp8_probe_key = f"{mlp_prefix}experts.0.gate_proj.weight_scale_inv"
    is_fp8 = fp8_probe_key in reader.weight_map
    w_experts_gate_up_scale: torch.Tensor | None = None
    w_experts_down_scale: torch.Tensor | None = None

    if is_fp8 and (inter_local % 64 != 0 or num_experts != 256):
        # E.g. Qwen3.8-Flash-Next `mtp.layers.0.mlp.experts`: 512 experts FP8 block-128 with
        # `inter=640`, TP=8 `inter_local=80` (crosses 128-row scale block boundary). Dequantize
        # on GPU to BF16 TP=8 shard (~600 MiB total for the single MTP layer).
        w_experts_gate_up = torch.empty(
            (num_experts, 2 * inter_local, hidden_size), dtype=torch.bfloat16, device=device
        )
        w_experts_down = torch.empty(
            (num_experts, hidden_size, inter_local), dtype=torch.bfloat16, device=device
        )
        b_row0 = c0 // 128
        b_row1 = (c1 + 127) // 128
        local_r0 = c0 - b_row0 * 128
        local_r1 = local_r0 + inter_local
        for e_idx in range(num_experts):
            ep = f"{mlp_prefix}experts.{e_idx}."
            wg_q = reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            wg_s = reader.get_slice(f"{ep}gate_proj.weight_scale_inv")[b_row0:b_row1, :].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            wg_s_exp = wg_s.repeat_interleave(128, dim=0)[local_r0:local_r1].repeat_interleave(
                128, dim=1
            )
            w_experts_gate_up[e_idx, :inter_local].copy_((wg_q * wg_s_exp).to(torch.bfloat16))

            wu_q = reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            wu_s = reader.get_slice(f"{ep}up_proj.weight_scale_inv")[b_row0:b_row1, :].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            wu_s_exp = wu_s.repeat_interleave(128, dim=0)[local_r0:local_r1].repeat_interleave(
                128, dim=1
            )
            w_experts_gate_up[e_idx, inter_local:].copy_((wu_q * wu_s_exp).to(torch.bfloat16))

            wd_q = reader.get_slice(f"{ep}down_proj.weight")[:, c0:c1].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            wd_s = reader.get_slice(f"{ep}down_proj.weight_scale_inv")[:, b_row0:b_row1].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            wd_s_exp = wd_s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[
                :, local_r0:local_r1
            ]
            w_experts_down[e_idx].copy_((wd_q * wd_s_exp).to(torch.bfloat16))
        return (
            w_router_shared_gu,
            w_shared_down,
            w_experts_gate_up,
            w_experts_down,
            None,
            None,
            None,
        )

    if is_fp8:
        scale_n = max(1, inter_local // 128)
        s0 = c0 // 128
        s1 = s0 + scale_n
        if offload_experts_to_host:
            w_experts_gate_up = torch.empty(
                (256, 2 * inter_local, 2048), dtype=torch.float8_e4m3fn, pin_memory=True
            )
            w_experts_down = torch.empty(
                (256, 2048, inter_local), dtype=torch.float8_e4m3fn, pin_memory=True
            )
            w_experts_gate_up_scale = torch.empty(
                (256, 2 * scale_n, 16), dtype=torch.float32, pin_memory=True
            )
            w_experts_down_scale = torch.empty(
                (256, 16, scale_n), dtype=torch.float32, pin_memory=True
            )
            for e_idx in range(256):
                ep = f"{mlp_prefix}experts.{e_idx}."
                w_experts_gate_up[e_idx, :inter_local].copy_(
                    reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :]
                )
                w_experts_gate_up[e_idx, inter_local:].copy_(
                    reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :]
                )
                w_experts_down[e_idx].copy_(
                    reader.get_slice(f"{ep}down_proj.weight")[:, c0:c1]
                )
                w_experts_gate_up_scale[e_idx, :scale_n].copy_(
                    reader.get_slice(f"{ep}gate_proj.weight_scale_inv")[s0:s1, :]
                )
                w_experts_gate_up_scale[e_idx, scale_n:].copy_(
                    reader.get_slice(f"{ep}up_proj.weight_scale_inv")[s0:s1, :]
                )
                w_experts_down_scale[e_idx].copy_(
                    reader.get_slice(f"{ep}down_proj.weight_scale_inv")[:, s0:s1]
                )
        else:
            w_experts_gate_up = torch.empty(
                (256, 2 * inter_local, 2048), dtype=torch.float8_e4m3fn, device=device
            )
            w_experts_down = torch.empty(
                (256, 2048, inter_local), dtype=torch.float8_e4m3fn, device=device
            )
            w_experts_gate_up_scale = torch.empty(
                (256, 2 * scale_n, 16), dtype=torch.float32, device=device
            )
            w_experts_down_scale = torch.empty(
                (256, 16, scale_n), dtype=torch.float32, device=device
            )
            for e_idx in range(256):
                ep = f"{mlp_prefix}experts.{e_idx}."
                w_experts_gate_up[e_idx, :inter_local].copy_(
                    reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :].to(
                        device=device, dtype=torch.float8_e4m3fn, non_blocking=True
                    )
                )
                w_experts_gate_up[e_idx, inter_local:].copy_(
                    reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :].to(
                        device=device, dtype=torch.float8_e4m3fn, non_blocking=True
                    )
                )
                w_experts_down[e_idx].copy_(
                    reader.get_slice(f"{ep}down_proj.weight")[:, c0:c1].to(
                        device=device, dtype=torch.float8_e4m3fn, non_blocking=True
                    )
                )
                w_experts_gate_up_scale[e_idx, :scale_n].copy_(
                    reader.get_slice(f"{ep}gate_proj.weight_scale_inv")[s0:s1, :].to(
                        device=device, dtype=torch.float32, non_blocking=True
                    )
                )
                w_experts_gate_up_scale[e_idx, scale_n:].copy_(
                    reader.get_slice(f"{ep}up_proj.weight_scale_inv")[s0:s1, :].to(
                        device=device, dtype=torch.float32, non_blocking=True
                    )
                )
                w_experts_down_scale[e_idx].copy_(
                    reader.get_slice(f"{ep}down_proj.weight_scale_inv")[:, s0:s1].to(
                        device=device, dtype=torch.float32, non_blocking=True
                    )
                )
        return (
            w_router_shared_gu,
            w_shared_down,
            w_experts_gate_up,
            w_experts_down,
            w_experts_gate_up_scale,
            w_experts_down_scale,
            None,
        )

    gu_key = f"{mlp_prefix}experts.gate_up_proj"
    if gu_key in reader.weight_map:
        gu_sl = reader.get_slice(gu_key)
        if offload_experts_to_host:
            w_experts_gate_up = torch.empty(
                (num_experts, 2 * inter_local, hidden_size), dtype=torch.bfloat16, pin_memory=True
            )
            w_experts_gate_up[:, :inter_local].copy_(
                gu_sl[:, moe_intermediate_size + c0 : moe_intermediate_size + c1, :]
            )
            w_experts_gate_up[:, inter_local:].copy_(gu_sl[:, c0:c1, :])
            w_experts_down = torch.empty(
                (num_experts, hidden_size, inter_local), dtype=torch.bfloat16, pin_memory=True
            )
            w_experts_down.copy_(reader.get_slice(f"{mlp_prefix}experts.down_proj")[:, :, c0:c1])
        else:
            eg = gu_sl[:, c0:c1, :].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            eu = gu_sl[:, moe_intermediate_size + c0 : moe_intermediate_size + c1, :].to(
                device=device, dtype=torch.bfloat16, non_blocking=True
            )
            w_experts_gate_up = torch.cat([eu, eg], dim=1).contiguous()
            del eg, eu
            w_experts_down = (
                reader.get_slice(f"{mlp_prefix}experts.down_proj")[:, :, c0:c1]
                .to(device=device, dtype=torch.bfloat16, non_blocking=True)
                .contiguous()
            )
    else:
        if offload_experts_to_host:
            w_experts_gate_up = torch.empty(
                (num_experts, 2 * inter_local, hidden_size), dtype=torch.bfloat16, pin_memory=True
            )
            w_experts_down = torch.empty(
                (num_experts, hidden_size, inter_local), dtype=torch.bfloat16, pin_memory=True
            )
            for e_idx in range(num_experts):
                ep = f"{mlp_prefix}experts.{e_idx}."
                w_experts_gate_up[e_idx, :inter_local].copy_(
                    reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :]
                )
                w_experts_gate_up[e_idx, inter_local:].copy_(
                    reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :]
                )
                w_experts_down[e_idx].copy_(
                    reader.get_slice(f"{ep}down_proj.weight")[:, c0:c1]
                )
        else:
            gu_parts = []
            down_parts = []
            for e_idx in range(num_experts):
                ep = f"{mlp_prefix}experts.{e_idx}."
                eg = reader.get_slice(f"{ep}gate_proj.weight")[c0:c1, :].to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                eu = reader.get_slice(f"{ep}up_proj.weight")[c0:c1, :].to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                gu_parts.append(torch.cat([eu, eg], dim=0))
                down_parts.append(
                    reader.get_slice(f"{ep}down_proj.weight")[:, c0:c1].to(
                        device=device, dtype=torch.bfloat16, non_blocking=True
                    )
                )
            w_experts_gate_up = torch.stack(gu_parts, dim=0).contiguous()
            w_experts_down = torch.stack(down_parts, dim=0).contiguous()

    return (
        w_router_shared_gu,
        w_shared_down,
        w_experts_gate_up,
        w_experts_down,
        w_experts_gate_up_scale,
        w_experts_down_scale,
        None,
    )


def load_qwen4_qsa_layer_weights(
    reader: _Qwen4SafetensorReader,
    layer_prefix: str,
    rank: int,
    world_size: int,
    kv_layer_idx: int,
    device: torch.device,
    *,
    offload_experts_to_host: bool = False,
    num_attention_heads: int = 16,
    num_experts: int = 256,
    moe_intermediate_size: int = 512,
    hidden_size: int = 2048,
) -> Qwen4QsaLayerWeights:
    attn_hc = load_qwen4_hc_weights(
        reader, f"{layer_prefix}attn_hyper_connection.", device, has_inject=True
    )
    mlp_hc = load_qwen4_hc_weights(
        reader, f"{layer_prefix}mlp_hyper_connection.", device, has_inject=True
    )
    (
        w_router_shared_gu,
        w_shared_down,
        w_experts_gate_up,
        w_experts_down,
        w_experts_gate_up_scale,
        w_experts_down_scale,
        nvfp4_moe,
    ) = load_qwen4_moe_weights(
        reader,
        f"{layer_prefix}mlp.",
        rank,
        world_size,
        device,
        offload_experts_to_host=offload_experts_to_host,
        num_experts=num_experts,
        moe_intermediate_size=moe_intermediate_size,
        hidden_size=hidden_size,
    )

    n_q_local = num_attention_heads // world_size
    q_rows = n_q_local * 512
    qp = reader.get_slice(f"{layer_prefix}self_attn.q_proj.weight")[
        rank * q_rows : (rank + 1) * q_rows, :
    ].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    if world_size == 1:
        kp = reader.get_slice(f"{layer_prefix}self_attn.k_proj.weight")[0:512, :].to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
        vp = reader.get_slice(f"{layer_prefix}self_attn.v_proj.weight")[0:512, :].to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
    else:
        kv_head = rank // max(1, world_size // 2)
        kp = reader.get_slice(f"{layer_prefix}self_attn.k_proj.weight")[
            kv_head * 256 : (kv_head + 1) * 256, :
        ].to(device=device, dtype=torch.bfloat16, non_blocking=True)
        vp = reader.get_slice(f"{layer_prefix}self_attn.v_proj.weight")[
            kv_head * 256 : (kv_head + 1) * 256, :
        ].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    idx_qk = reader.get_slice(f"{layer_prefix}self_attn.indexer.index_qk_proj.weight")[:].to(
        device=device, dtype=torch.bfloat16, non_blocking=True
    )
    w_qkv_idx = torch.cat([qp, kp, vp, idx_qk], dim=0).contiguous()

    qn = (
        reader.get_slice(f"{layer_prefix}self_attn.q_norm.weight")[:]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    kn = (
        reader.get_slice(f"{layer_prefix}self_attn.k_norm.weight")[:]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    iqn = (
        reader.get_slice(f"{layer_prefix}self_attn.indexer.q_layernorm.weight")[:]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    ikn = (
        reader.get_slice(f"{layer_prefix}self_attn.indexer.k_layernorm.weight")[:]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    o_cols = n_q_local * 256
    wo = (
        reader.get_slice(f"{layer_prefix}self_attn.o_proj.weight")[
            :, rank * o_cols : (rank + 1) * o_cols
        ]
        .to(device=device, dtype=torch.bfloat16, non_blocking=True)
        .contiguous()
    )
    return Qwen4QsaLayerWeights(
        attn_hc=attn_hc,
        mlp_hc=mlp_hc,
        w_qkv_idx=w_qkv_idx,
        q_norm_w=qn,
        k_norm_w=kn,
        idx_q_norm_w=iqn,
        idx_k_norm_w=ikn,
        w_o_proj=wo,
        w_router_shared_gu=w_router_shared_gu,
        w_shared_down=w_shared_down,
        w_experts_gate_up=w_experts_gate_up,
        w_experts_down=w_experts_down,
        kv_layer_idx=kv_layer_idx,
        w_experts_gate_up_scale=w_experts_gate_up_scale,
        w_experts_down_scale=w_experts_down_scale,
        nvfp4_moe=nvfp4_moe,
    )


class Qwen4StepRunner:
    """Explicit GPU step runner for Qwen/Qwen4-35B-A3B (`TP in {1,2,4,8}`, `bfloat16`, `sm_120`)."""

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
        if self.world_size not in (1, 2, 4, 8):
            raise ValueError(
                f"Qwen4StepRunner requires world_size in (1, 2, 4, 8), got world_size={self.world_size}"
            )
        if self.geometry.page_block_tokens != 16:
            raise ValueError(
                f"Qwen4StepRunner requires page_block_tokens=16, got {self.geometry.page_block_tokens}"
            )

        torch.cuda.set_device(rank)
        self.device: torch.device = torch.device("cuda", rank)
        self.config: Qwen4MoeTextConfig = Qwen4MoeTextConfig.from_model_dir(model_dir)
        self.hidden_size: int = self.config.hidden_size
        self.hc_hidden: int = self.config.hc_hidden
        self.hc_lowrank: int = self.config.hc_lowrank
        self.num_experts: int = self.config.num_experts
        self.top_k: int = self.config.num_experts_per_tok
        self.gdn_v_per_k: int = self.config.linear_v_per_k
        self.gdn_v_heads_group: int = 2 * self.gdn_v_per_k  # 4 (Qwen4-35B) or 6 (Qwen3.8-Flash-Next)
        self.gdn_v_dim_group: int = self.gdn_v_heads_group * 128  # 512 or 768
        self.gdn_conv_dim_group: int = 512 + self.gdn_v_dim_group  # 1024 or 1280
        self.gdn_qkvzba_group: int = (
            self.gdn_conv_dim_group + self.gdn_v_dim_group + 2 * self.gdn_v_heads_group
        )  # 1544 or 2060
        self.vocab_per_rank: int = self.config.vocab_size // self.world_size
        self.n_gdn_groups: int = 8 // self.world_size
        self.n_q_local: int = self.config.num_attention_heads // self.world_size
        self.n_kv_local: int = max(1, self.config.num_key_value_heads // self.world_size)
        self.inter_local: int = self.config.moe_intermediate_size // self.world_size
        self.qkv_idx_cols: int = self.n_q_local * 512 + self.n_kv_local * 512 + 640
        self.q_attn_cols: int = self.n_q_local * 256
        self.router_shared_cols: int = (self.num_experts + 8) + 2 * self.inter_local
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
        cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        qcfg = cfg_json.get("quantization_config") or cfg_json.get("text_config", {}).get(
            "quantization_config"
        )
        self.is_fp8_checkpoint: bool = (
            isinstance(qcfg, dict) and str(qcfg.get("quant_method", "")).lower() == "fp8"
        )
        reader = _Qwen4SafetensorReader(self.model_dir, quant_config=qcfg)
        self.is_nvfp4_checkpoint = any(
            has_nvfp4_experts(reader.weight_map, f"{reader.prefix}layers.{i}.mlp.")
            for i in range(self.config.num_hidden_layers)
        )
        self.nvfp4_moe_quant_mode: str = "nvfp4"
        total_vram_gib = torch.cuda.get_device_properties(self.device).total_memory / (1024.0**3)
        ple_mode = self.runtime_config.qwen4_ple_offload
        if ple_mode == "auto":
            self.ple_host_offload: bool = (
                self.world_size == 1
                or (self.world_size == 2 and not self.is_fp8_checkpoint)
                or (self.is_nvfp4_checkpoint and total_vram_gib < 42.0)
                or (
                    total_vram_gib < 42.0
                    and (
                        self.world_size == 2
                        or (self.world_size == 4 and not self.is_fp8_checkpoint)
                    )
                )
            )
        else:
            self.ple_host_offload = ple_mode == "on"
        offload_cfg = self.runtime_config.qwen4_expert_offload_layers
        if offload_cfg >= 0:
            self.expert_offload_layers: int = min(offload_cfg, self.config.num_hidden_layers)
        elif self.world_size == 1 and total_vram_gib < 42.0:
            self.expert_offload_layers = 16 if self.is_fp8_checkpoint else 32
        else:
            self.expert_offload_layers = 0
        self.max_model_len: int = min(
            int(self.runtime_config.max_model_len),
            self.config.max_position_embeddings,
            self.max_pages_per_seq * 16,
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
            raise ValueError(f"Qwen4StepRunner does not support speculative method {self.spec_method}")
        self.mtp_drafter: Any = None

        self.p2p_report: P2pTopologyReport | None = None
        self.exchange_group: dist.ProcessGroup | None = None
        self.nccl_group: dist.ProcessGroup | None = None
        self.communicator: HostMappedShmAllReduce | None = None
        self.shm_ar_calls: int = 0
        self.nccl_eager_large_calls: int = 0
        self.shm_max_ar_numel: int = 0
        self.argmax_channel: _Tp8ArgmaxShmChannel | _SingleGpuArgmaxChannel
        if self.world_size > 1:
            self.p2p_report = configure_adaptive_p2p_env(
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
            self.nccl_group = (
                dist.new_group(backend="nccl") if dist.is_nccl_available() else None
            )
            self.communicator = HostMappedShmAllReduce(
                name=allreduce_name,
                rank=rank,
                world_size=self.world_size,
                capacity_elements=self.max_step_tokens * self.config.hidden_size,
                blocks=allreduce_blocks,
                threads=allreduce_threads,
                exchange_group=self.exchange_group,
                enable_pxb_p2p=self.p2p_report.pxb_shm_enabled,
                enable_pxb_bfp=self.runtime_config.shm_pxb_bfp_mode,
                stable_bfp_rows=self.runtime_config.qwen4_stable_bfp_rows,
            )
            default_ar_rows = (
                4096
                if self.communicator.dual_socket_hier
                else (2048 if self.communicator.pxb_enabled else 384)
            )
            self.shm_max_ar_numel = self.runtime_config.effective_shm_max_ar_numel(
                default_ar_rows * self.config.hidden_size
            )
            self.argmax_channel = _Tp8ArgmaxShmChannel(
                name=f"{allreduce_name}_argmax",
                rank=rank,
                world_size=self.world_size,
                device=self.device,
                exchange_group=self.exchange_group,
                max_rows_per_step=max(512, self.max_step_tokens, self.max_seqs),
            )
        else:
            self.argmax_channel = _SingleGpuArgmaxChannel(device=self.device)

        self.embed_weight: torch.Tensor
        self.final_hc: Qwen4HcWeights
        self.lm_head_weight: torch.Tensor
        self.ple: Qwen4PleWeights | None = None
        self.layers: list[Qwen4LinearLayerWeights | Qwen4QsaLayerWeights] = []
        self._load_weights(reader)
        del reader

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

        self.num_linear_layers: int = sum(
            1 for lw in self.layers if isinstance(lw, Qwen4LinearLayerWeights)
        )
        self.num_qsa_layers: int = sum(
            1 for lw in self.layers if isinstance(lw, Qwen4QsaLayerWeights)
        )

        max_pos = max(65536, self.max_pages_per_seq * 16 + 16)
        self.cos_cache, self.sin_cache = _build_rope_caches(
            max_positions=max_pos,
            rotary_dim=64,
            rope_theta=self.config.rope_theta,
            device=self.device,
        )

        total_slots = self.max_seqs + 1
        n_lin = max(1, self.num_linear_layers)
        n_qsa = max(1, self.num_qsa_layers)
        g = self.n_gdn_groups

        self.ssm_state_dtype: torch.dtype = (
            torch.bfloat16
            if self.runtime_config.sm120.qwen_gdn_state_dtype == "bf16"
            else torch.float32
        )
        self.conv_states: torch.Tensor = torch.zeros(
            (n_lin, g, total_slots, self.gdn_conv_dim_group, 3),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.ssm_states: torch.Tensor = torch.zeros(
            (n_lin, g, total_slots, self.gdn_v_heads_group, 128, 128),
            dtype=self.ssm_state_dtype,
            device=self.device,
        )
        self.ple_tok_hist: torch.Tensor = torch.full(
            (total_slots, 2), self.config.eos_token_id, dtype=torch.int64, device=self.device
        )
        self.ple_conv_state: torch.Tensor = torch.zeros(
            (total_slots, self.hc_hidden, 9), dtype=torch.bfloat16, device=self.device
        )
        self.idx_k_tails: torch.Tensor = torch.zeros(
            (n_qsa, total_slots, 3, 128), dtype=torch.bfloat16, device=self.device
        )

        self.num_recurrent_checkpoints: int = self.runtime_config.num_recurrent_checkpoints
        self.spec_slots_per_seq: int = max(1, self.num_spec_tokens)
        mt = self.max_step_tokens
        ms = total_slots
        sc = (
            ms
            if self.spec_method == "none"
            else max(ms, min(mt, self.max_seqs * (self.num_spec_tokens + 1)))
        )
        self.max_graph_bucket: int = min(self.max_seqs, 128)
        max_verify_rows = min(320, self.max_step_tokens, sc)
        (
            self.spec_scratch_seq_capacity,
            self.verify_buckets,
            self.max_spec_graph_bucket,
        ) = compute_spec_scratch_pool_plan(
            spec_method=self.spec_method,
            max_seqs=self.max_seqs,
            max_graph_bucket=self.max_graph_bucket,
            max_verify_rows=max_verify_rows,
            num_spec_tokens=self.num_spec_tokens,
            max_spec_batch_size=self.runtime_config.max_spec_batch_size,
            decode_buckets=DECODE_GRAPH_BUCKETS,
        )
        if self.verify_buckets and 3 <= self.verify_buckets[-1] and 3 not in self.verify_buckets:
            self.verify_buckets = tuple(sorted((*self.verify_buckets, 3)))
        self.num_cached_recurrent_slots: int = self.num_recurrent_checkpoints + (
            self.spec_scratch_seq_capacity * self.spec_slots_per_seq
        )
        n_ckpt = self.num_cached_recurrent_slots
        self.cached_conv_states: torch.Tensor | None = (
            torch.zeros(
                (n_lin, g, n_ckpt, self.gdn_conv_dim_group, 3),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if n_ckpt > 0
            else None
        )
        self.cached_ssm_states: torch.Tensor | None = (
            torch.zeros(
                (n_lin, g, n_ckpt, self.gdn_v_heads_group, 128, 128),
                dtype=self.ssm_state_dtype,
                device=self.device,
            )
            if n_ckpt > 0
            else None
        )
        self.cached_ple_tok_hist: torch.Tensor | None = (
            torch.full((n_ckpt, 2), self.config.eos_token_id, dtype=torch.int64, device=self.device)
            if n_ckpt > 0 and self.ple is not None
            else None
        )
        self.cached_ple_conv_state: torch.Tensor | None = (
            torch.zeros((n_ckpt, self.hc_hidden, 9), dtype=torch.bfloat16, device=self.device)
            if n_ckpt > 0 and self.ple is not None
            else None
        )
        self.cached_idx_k_tails: torch.Tensor | None = (
            torch.zeros((n_qsa, n_ckpt, 3, 128), dtype=torch.bfloat16, device=self.device)
            if n_ckpt > 0
            else None
        )

        # Paged QSA KV caches (+1 dummy page) and Block-4 compressed-K cache (4 blocks per 16-tok page)
        self.k_caches: torch.Tensor = torch.zeros(
            (n_qsa, self.num_kv_pages + 1, 16, self.n_kv_local, 256),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.v_caches: torch.Tensor = torch.zeros(
            (n_qsa, self.num_kv_pages + 1, 16, self.n_kv_local, 256),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.idx_k_comp_caches: torch.Tensor = torch.zeros(
            (n_qsa, self.num_kv_pages + 1, 4, 128), dtype=torch.bfloat16, device=self.device
        )

        max_tiles = (
            max_moe_tiles_for_rows_512(mt, top_k=self.top_k)
            if self.num_experts == 512
            else max_moe_tiles_for_rows(mt)
        )

        self.token_ids_gpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.positions_gpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.rope_positions_gpu: torch.Tensor = torch.zeros(
            mt, dtype=torch.int32, device=self.device
        )
        self._row_idx_i32_gpu: torch.Tensor = torch.arange(
            mt, dtype=torch.int32, device=self.device
        )
        self.req_slot_ids_gpu: torch.Tensor = torch.full(
            (mt,), self.dummy_slot, dtype=torch.int32, device=self.device
        )
        self.seq_lens_gpu: torch.Tensor = torch.zeros(ms, dtype=torch.int32, device=self.device)
        self.query_start_loc_gpu: torch.Tensor = torch.zeros(
            ms + 1, dtype=torch.int32, device=self.device
        )
        self.query_start_loc_i64_gpu: torch.Tensor = torch.zeros(
            ms + 1, dtype=torch.int64, device=self.device
        )
        self.sample_rows_gpu: torch.Tensor = torch.zeros(sc, dtype=torch.int64, device=self.device)
        self.restore_slot_ids_gpu: torch.Tensor | None = (
            torch.full((ms,), -1, dtype=torch.int32, device=self.device)
            if n_ckpt > 0
            else None
        )
        self.save_slot_ids_gpu: torch.Tensor | None = (
            torch.full((mt,), -1, dtype=torch.int32, device=self.device)
            if n_ckpt > 0
            else None
        )

        db = self.max_graph_bucket
        self._dec_mode_offset: int = 4 * db
        self._dec_pt_offset: int = 4 * db + 4
        io_numel = self._dec_pt_offset + ms * self.max_pages_per_seq
        self.dec_io_gpu: torch.Tensor = torch.zeros(io_numel, dtype=torch.int32, device=self.device)
        self.dec_io_cpu: torch.Tensor = torch.zeros(
            (2, io_numel), dtype=torch.int32, pin_memory=True
        )
        self.dec_token_ids_gpu: torch.Tensor = self.dec_io_gpu[0:db]
        self.dec_positions_gpu: torch.Tensor = self.dec_io_gpu[db : 2 * db]
        self.dec_rope_positions_gpu: torch.Tensor = torch.zeros(
            db, dtype=torch.int32, device=self.device
        )
        self.dec_rope_positions_cpu: torch.Tensor = torch.zeros(
            (2, db), dtype=torch.int32, pin_memory=True
        )
        self._dec_rope_positions_np: list[np.ndarray] = [
            self.dec_rope_positions_cpu[0].numpy(),
            self.dec_rope_positions_cpu[1].numpy(),
        ]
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
        self.last_token_gpu: torch.Tensor = torch.zeros(ms, dtype=torch.int32, device=self.device)

        self.token_ids_cpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.positions_cpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.rope_positions_cpu: torch.Tensor = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self._rope_positions_np: np.ndarray = self.rope_positions_cpu.numpy()
        self.req_slot_ids_cpu: torch.Tensor = torch.full(
            (mt,), self.dummy_slot, dtype=torch.int32, pin_memory=True
        )
        self.seq_lens_cpu: torch.Tensor = torch.zeros(ms, dtype=torch.int32, pin_memory=True)
        self.query_start_loc_cpu: torch.Tensor = torch.zeros(
            ms + 1, dtype=torch.int32, pin_memory=True
        )
        self.query_start_loc_i64_cpu: torch.Tensor = torch.zeros(
            ms + 1, dtype=torch.int64, pin_memory=True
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
        self._query_start_loc_i64_np: np.ndarray = self.query_start_loc_i64_cpu.numpy()
        self.restore_slot_ids_cpu: torch.Tensor | None = (
            torch.full((2, ms), -1, dtype=torch.int32, pin_memory=True)
            if n_ckpt > 0
            else None
        )
        self.save_slot_ids_cpu: torch.Tensor | None = (
            torch.full((2, mt), -1, dtype=torch.int32, pin_memory=True)
            if n_ckpt > 0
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
        self.out_io_cpu: torch.Tensor = torch.zeros(
            (2, 2, sc, 2), dtype=torch.int32, pin_memory=True
        )

        # 4-stream HC + PLE + GDN + QSA + MoE workspaces
        h_dim = self.hidden_size
        hc_dim = self.hc_hidden
        lr_dim = self.hc_lowrank
        self.embed_buf: torch.Tensor = torch.empty(
            (mt, h_dim), dtype=torch.bfloat16, device=self.device
        )
        self.hyper_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.h_norm_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.hc_down_inj_buf: torch.Tensor = torch.empty(
            (mt, lr_dim + 4), dtype=torch.bfloat16, device=self.device
        )
        self.hc_low_buf: torch.Tensor = torch.empty(
            (mt, lr_dim), dtype=torch.bfloat16, device=self.device
        )
        self.hc_up_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.hc_inj_buf: torch.Tensor = torch.empty(
            (mt, 4), dtype=torch.bfloat16, device=self.device
        )
        self.mixed_buf: torch.Tensor = torch.empty(
            (mt, h_dim), dtype=torch.bfloat16, device=self.device
        )
        self.proj_local_buf: torch.Tensor = torch.empty(
            (mt, h_dim), dtype=torch.bfloat16, device=self.device
        )
        self.reduced_buf: torch.Tensor = torch.empty(
            (mt, h_dim), dtype=torch.bfloat16, device=self.device
        )

        # PLE scratch & async prefetch side-stream (overlaps PCIe UVA gather with Layer 0)
        self.ple_stream: torch.cuda.Stream = torch.cuda.Stream(device=self.device)
        self._ple_start_event: torch.cuda.Event = torch.cuda.Event()
        self._ple_done_event: torch.cuda.Event = torch.cuda.Event()
        self.ple_prefetch_buf: torch.Tensor = torch.empty(
            (mt, self.config.ple_embed_dim), dtype=torch.bfloat16, device=self.device
        )
        self.ple_mix_buf: torch.Tensor = torch.empty(
            (mt, 2), dtype=torch.int64, device=self.device
        )
        self.ple_kv_buf: torch.Tensor = torch.empty(
            (mt, hc_dim + h_dim), dtype=torch.bfloat16, device=self.device
        )
        self.ple_kn_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.ple_qn_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.ple_gv_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.ple_gvn_buf: torch.Tensor = torch.empty(
            (mt, hc_dim), dtype=torch.bfloat16, device=self.device
        )

        # GDN scratch
        self.qkvzba_buf: torch.Tensor = torch.empty(
            (mt, g * self.gdn_qkvzba_group), dtype=torch.bfloat16, device=self.device
        )
        self.qkv_conv_buf: torch.Tensor = torch.empty(
            (mt, self.gdn_conv_dim_group), dtype=torch.bfloat16, device=self.device
        )
        self.lin_raw_out_buf: torch.Tensor = torch.empty(
            (mt, self.gdn_v_dim_group), dtype=torch.bfloat16, device=self.device
        )
        self.lin_group_gated_out_buf: torch.Tensor = torch.empty(
            (g, mt, self.gdn_v_dim_group), dtype=torch.bfloat16, device=self.device
        )
        self.lin_gated_out_buf: torch.Tensor = (
            self.lin_group_gated_out_buf[0]
            if g == 1
            else torch.empty((mt, g * self.gdn_v_dim_group), dtype=torch.bfloat16, device=self.device)
        )
        self.lin_qk_norm_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.float32, device=self.device
        )
        self._gdn_prefill_ws: dict[str, torch.Tensor] = {}
        self._pending_tree_commits: dict[tuple[int, int], dict[str, Any]] = {}

        # QSA scratch: micro-tile prefill scoring in 256-row chunks (keeping >= `sc` rows for
        # single-launch decode/verify graphs) instead of allocating full `(mt, max_blocks)` FP32.
        from evokernels.sm120.qsa_grid import compute_qsa_score_workspace_rows

        max_blocks_per_seq = max(1, self.max_pages_per_seq * 4)
        self.qsa_score_rows: int = compute_qsa_score_workspace_rows(
            mt, max(sc, self.max_graph_bucket)
        )
        self.qkv_idx_buf: torch.Tensor = torch.empty(
            (mt, self.qkv_idx_cols), dtype=torch.bfloat16, device=self.device
        )
        self.q_attn_buf: torch.Tensor = torch.empty(
            (mt, self.q_attn_cols), dtype=torch.bfloat16, device=self.device
        )
        self.gate_attn_buf: torch.Tensor = torch.empty(
            (mt, self.q_attn_cols), dtype=torch.bfloat16, device=self.device
        )
        self.idx_q_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.bfloat16, device=self.device
        )
        self.attn_out_buf: torch.Tensor = torch.empty(
            (mt, self.q_attn_cols), dtype=torch.bfloat16, device=self.device
        )
        self.qsa_scores_buf: torch.Tensor = torch.empty(
            (self.qsa_score_rows, max_blocks_per_seq), dtype=torch.float32, device=self.device
        )
        self.qsa_page_mask_buf: torch.Tensor = torch.zeros(
            (mt, self.max_pages_per_seq), dtype=torch.uint8, device=self.device
        )
        self.qsa_page_group_mask_buf: torch.Tensor = torch.zeros(
            (mt, (self.max_pages_per_seq + 15) // 16), dtype=torch.uint16, device=self.device
        )
        self.qsa_top512_buf: torch.Tensor = torch.empty(
            (mt, 512), dtype=torch.int32, device=self.device
        )
        self.qsa_vis_lens_buf: torch.Tensor = torch.empty(
            (mt,), dtype=torch.int32, device=self.device
        )
        self._fi_topk_ws: dict[str, Any] = {}
        self.partial_acc_buf: torch.Tensor = torch.empty(
            (sc, 16, self.q_attn_cols), dtype=torch.float32, device=self.device
        )
        self.partial_m_buf: torch.Tensor = torch.empty(
            (sc, 16, self.n_q_local), dtype=torch.float32, device=self.device
        )
        self.partial_l_buf: torch.Tensor = torch.empty(
            (sc, 16, self.n_q_local), dtype=torch.float32, device=self.device
        )

        # MoE scratch
        self.router_shared_buf: torch.Tensor = torch.empty(
            (mt, self.router_shared_cols), dtype=torch.bfloat16, device=self.device
        )
        self.topk_ids_buf: torch.Tensor = torch.empty(
            mt * self.top_k, dtype=torch.int32, device=self.device
        )
        self.topk_weights_buf: torch.Tensor = torch.empty(
            mt * self.top_k,
            dtype=torch.float32 if self.num_experts == 512 else torch.bfloat16,
            device=self.device,
        )
        self.shared_gate_scale_buf: torch.Tensor = torch.empty(
            mt, dtype=torch.float32, device=self.device
        )
        self.shared_inter_buf: torch.Tensor = torch.empty(
            (mt, self.inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.shared_out_buf: torch.Tensor = torch.empty(
            (mt, h_dim), dtype=torch.bfloat16, device=self.device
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
        self._expert_offload_staging: (
            tuple[
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
            ]
            | None
        ) = None
        if self.expert_offload_layers > 0:
            stage_dtype = torch.float8_e4m3fn if self.is_fp8_checkpoint else torch.bfloat16
            scale_n = max(1, self.inter_local // 128)
            self._expert_offload_staging = (
                torch.empty(
                    (self.num_experts, 2 * self.inter_local, h_dim),
                    dtype=stage_dtype,
                    device=self.device,
                ),
                torch.empty(
                    (self.num_experts, 2 * scale_n, h_dim // 128),
                    dtype=torch.float32,
                    device=self.device,
                )
                if self.is_fp8_checkpoint
                else None,
                torch.empty(
                    (self.num_experts, h_dim, self.inter_local),
                    dtype=stage_dtype,
                    device=self.device,
                ),
                torch.empty(
                    (self.num_experts, h_dim // 128, scale_n),
                    dtype=torch.float32,
                    device=self.device,
                )
                if self.is_fp8_checkpoint
                else None,
                torch.empty_like(self.topk_ids_buf),
            )
        self.moe_inter_buf: torch.Tensor = torch.empty(
            (mt * self.top_k, self.inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.pair_out_buf: torch.Tensor = torch.empty(
            (mt * self.top_k, h_dim), dtype=torch.bfloat16, device=self.device
        )
        self.moe_out_buf: torch.Tensor = torch.empty(
            (mt, h_dim), dtype=torch.bfloat16, device=self.device
        )
        self._b12x_micro_ws: Any | None = None
        self._b12x_dyn_ws: Any | None = None
        if self.is_nvfp4_checkpoint:
            i_pad = ((self.inter_local + 127) // 128) * 128
            self._b12x_micro_ws, self._b12x_dyn_ws = allocate_b12x_nvfp4_workspaces(
                num_experts=self.num_experts,
                top_k=self.top_k,
                hidden_size=self.hidden_size,
                inter_pad=i_pad,
                max_step_tokens=mt,
                device=self.device,
            )

        # LM head + sampling buffers
        self.sample_hidden_buf: torch.Tensor = torch.empty(
            (sc, h_dim), dtype=torch.bfloat16, device=self.device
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
            (2, sc), dtype=torch.float32, pin_memory=True
        )
        self.sample_top_p_cpu: torch.Tensor = torch.ones(
            (2, sc), dtype=torch.float32, pin_memory=True
        )
        self.sample_top_k_cpu: torch.Tensor = torch.zeros(
            (2, sc), dtype=torch.int32, pin_memory=True
        )
        self.sample_seed_cpu: torch.Tensor = torch.zeros(
            (2, sc), dtype=torch.int64, pin_memory=True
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
            sc, dtype=torch.float32, device=self.device
        )
        self.sample_top_p_gpu: torch.Tensor = torch.ones(
            sc, dtype=torch.float32, device=self.device
        )
        self.sample_top_k_gpu: torch.Tensor = torch.zeros(
            sc, dtype=torch.int32, device=self.device
        )
        self.sample_seed_gpu: torch.Tensor = torch.zeros(
            sc, dtype=torch.int64, device=self.device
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
        self._mm_start_event: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
        self._mm_end_event: torch.cuda.Event = torch.cuda.Event(enable_timing=True)
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        verify_width = self.num_spec_tokens + 1
        self.verify_qsl_gpu: torch.Tensor = (
            torch.arange(ms + 1, dtype=torch.int32, device=self.device) * verify_width
        )
        self._verify_padded_width: list[int] = [0, 0]
        self._verify_compact_idx_cpu: torch.Tensor = torch.zeros(
            (2, mt), dtype=torch.int64, pin_memory=True
        )
        self._verify_compact_idx_np: list[np.ndarray] = [
            self._verify_compact_idx_cpu[0].numpy(),
            self._verify_compact_idx_cpu[1].numpy(),
        ]
        self._verify_compact_idx_gpu: torch.Tensor = torch.zeros(
            mt, dtype=torch.int64, device=self.device
        )
        if self.spec_method == "mtp":
            from xengine_worker.models.qwen4_mtp import Qwen4MtpDrafter

            self.mtp_drafter = Qwen4MtpDrafter(self)
        self._warmup_and_capture_decode_graphs()
        self._register_static_audit_routes()

    def _load_weights(self, reader: _Qwen4SafetensorReader) -> None:
        r = self.rank
        ws = self.world_size
        g = self.n_gdn_groups
        pfx = reader.prefix

        self.embed_weight = (
            reader.get_slice(f"{pfx}embed_tokens.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            .contiguous()
        )
        self.final_hc = load_qwen4_hc_weights(
            reader, f"{pfx}hyper_connection_mixer.", self.device, has_inject=False
        )
        lm_key = "lm_head.weight" if "lm_head.weight" in reader.weight_map else f"{pfx}lm_head.weight"
        self.lm_head_weight = (
            reader.get_slice(lm_key)[r * self.vocab_per_rank : (r + 1) * self.vocab_per_rank, :]
            .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            .contiguous()
        )
        _cert_max_rows = min(64, max(32, self.max_seqs * (self.num_spec_tokens + 1)))
        self._certified_head: CertifiedArgmaxHead | None = (
            CertifiedArgmaxHead(self.lm_head_weight, max_rows=_cert_max_rows, kmax=128)
            if self.world_size == 1
            and self.lm_head_weight.device.type == "cuda"
            and self.lm_head_weight.dtype == torch.bfloat16
            and self.lm_head_weight.is_contiguous()
            else None
        )

        lin_idx = 0
        kv_idx = 0
        ple_target_idx = self.config.ple_layer_idx
        for layer_i in range(self.config.num_hidden_layers):
            lp = f"{pfx}layers.{layer_i}."
            if layer_i == ple_target_idx:
                self.ple = self._load_ple_weights(reader, f"{lp}ple.", layer_i)

            ltype = self.config.layer_types[layer_i]
            offload_this_layer = (
                layer_i >= self.config.num_hidden_layers - self.expert_offload_layers
            )
            if ltype == "linear_attention":
                attn_hc = load_qwen4_hc_weights(
                    reader, f"{lp}attn_hyper_connection.", self.device, has_inject=True
                )
                mlp_hc = load_qwen4_hc_weights(
                    reader, f"{lp}mlp_hyper_connection.", self.device, has_inject=True
                )
                (
                    w_router_shared_gu,
                    w_shared_down,
                    w_experts_gate_up,
                    w_experts_down,
                    w_experts_gate_up_scale,
                    w_experts_down_scale,
                    nvfp4_moe,
                ) = load_qwen4_moe_weights(
                    reader,
                    f"{lp}mlp.",
                    r,
                    ws,
                    self.device,
                    offload_experts_to_host=offload_this_layer,
                    num_experts=self.num_experts,
                    moe_intermediate_size=self.config.moe_intermediate_size,
                    hidden_size=self.hidden_size,
                )

                qkv_sl = reader.get_slice(f"{lp}linear_attn.in_proj_qkv.weight")
                z_sl = reader.get_slice(f"{lp}linear_attn.in_proj_z.weight")
                b_sl = reader.get_slice(f"{lp}linear_attn.in_proj_b.weight")
                a_sl = reader.get_slice(f"{lp}linear_attn.in_proj_a.weight")
                cw_sl = reader.get_slice(f"{lp}linear_attn.conv1d.weight")
                alog_sl = reader.get_slice(f"{lp}linear_attn.A_log")
                dt_sl = reader.get_slice(f"{lp}linear_attn.dt_bias")

                vh_g = self.gdn_v_heads_group
                vd_g = self.gdn_v_dim_group
                qkvzba_groups = []
                conv_groups = []
                alog_groups = []
                dt_groups = []
                for gi in range(g):
                    sr = r * g + gi
                    lq = qkv_sl[sr * 256 : (sr + 1) * 256, :].to(self.device, dtype=torch.bfloat16)
                    lk = qkv_sl[2048 + sr * 256 : 2048 + (sr + 1) * 256, :].to(
                        self.device, dtype=torch.bfloat16
                    )
                    lv = qkv_sl[4096 + sr * vd_g : 4096 + (sr + 1) * vd_g, :].to(
                        self.device, dtype=torch.bfloat16
                    )
                    lz = z_sl[sr * vd_g : (sr + 1) * vd_g, :].to(self.device, dtype=torch.bfloat16)
                    lb = b_sl[sr * vh_g : (sr + 1) * vh_g, :].to(self.device, dtype=torch.bfloat16)
                    la = a_sl[sr * vh_g : (sr + 1) * vh_g, :].to(self.device, dtype=torch.bfloat16)
                    qkvzba_groups.append(torch.cat([lq, lk, lv, lz, lb, la], dim=0))

                    cq = cw_sl[sr * 256 : (sr + 1) * 256, 0, :].to(
                        self.device, dtype=torch.bfloat16
                    )
                    ck = cw_sl[2048 + sr * 256 : 2048 + (sr + 1) * 256, 0, :].to(
                        self.device, dtype=torch.bfloat16
                    )
                    cv = cw_sl[4096 + sr * vd_g : 4096 + (sr + 1) * vd_g, 0, :].to(
                        self.device, dtype=torch.bfloat16
                    )
                    conv_groups.append(torch.cat([cq, ck, cv], dim=0))
                    alog_groups.append(
                        alog_sl[sr * vh_g : (sr + 1) * vh_g].to(self.device, dtype=torch.float32)
                    )
                    dt_groups.append(
                        dt_sl[sr * vh_g : (sr + 1) * vh_g].to(self.device, dtype=torch.bfloat16)
                    )

                w_qkvzba = torch.cat(qkvzba_groups, dim=0).contiguous()
                conv_w = torch.stack(conv_groups, dim=0).contiguous()
                a_log = torch.stack(alog_groups, dim=0).contiguous()
                dt_bias = torch.stack(dt_groups, dim=0).contiguous()
                gated_norm_w = (
                    reader.get_slice(f"{lp}linear_attn.norm.weight")[:]
                    .to(self.device, dtype=torch.float32)
                    .contiguous()
                )
                out_cols = g * vd_g
                w_out = (
                    reader.get_slice(f"{lp}linear_attn.out_proj.weight")[
                        :, r * out_cols : (r + 1) * out_cols
                    ]
                    .to(self.device, dtype=torch.bfloat16)
                    .contiguous()
                )
                self.layers.append(
                    Qwen4LinearLayerWeights(
                        attn_hc=attn_hc,
                        mlp_hc=mlp_hc,
                        w_qkvzba=w_qkvzba,
                        conv_w=conv_w,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        gated_norm_w=gated_norm_w,
                        w_out_proj=w_out,
                        w_router_shared_gu=w_router_shared_gu,
                        w_shared_down=w_shared_down,
                        w_experts_gate_up=w_experts_gate_up,
                        w_experts_down=w_experts_down,
                        state_layer_idx=lin_idx,
                        w_experts_gate_up_scale=w_experts_gate_up_scale,
                        w_experts_down_scale=w_experts_down_scale,
                        nvfp4_moe=nvfp4_moe,
                    )
                )
                lin_idx += 1
            else:
                self.layers.append(
                    load_qwen4_qsa_layer_weights(
                        reader,
                        lp,
                        r,
                        ws,
                        kv_idx,
                        self.device,
                        offload_experts_to_host=offload_this_layer,
                        num_attention_heads=self.config.num_attention_heads,
                        num_experts=self.num_experts,
                        moe_intermediate_size=self.config.moe_intermediate_size,
                        hidden_size=self.hidden_size,
                    )
                )
                kv_idx += 1

        reader.close()
        torch.cuda.synchronize(self.device)

    def _load_ple_weights(
        self,
        reader: _Qwen4SafetensorReader,
        ple_prefix: str,
        layer_idx: int,
    ) -> Qwen4PleWeights:
        r = self.rank
        total_shards = self.config.split_ngram_parts
        if total_shards % self.world_size != 0:
            raise ValueError(
                f"split_ngram_parts={total_shards} must be divisible by world_size={self.world_size}"
            )
        per_rank = total_shards // self.world_size
        start_shard = r * per_rank
        end_shard = (r + 1) * per_rank

        row_start = 0
        for s_idx in range(start_shard):
            s_key = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            row_start += int(reader.get_slice(s_key).get_shape()[0])

        shard_rows: list[int] = []
        ple_head_dim = self.config.ple_head_dim
        for s_idx in range(start_shard, end_shard):
            s_key = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            shape = reader.get_slice(s_key).get_shape()
            shard_rows.append(int(shape[0]))
            ple_head_dim = int(shape[1])
        total_local_rows = sum(shard_rows)
        ple_scale_key = f"{ple_prefix}ple_embedding.ngram_embedding.weight_scale"
        ple_scale_val = 1.0
        first_chunk = reader.get_slice(
            f"{ple_prefix}ple_embedding.ngram_embedding.shard_{start_shard}.weight"
        )[0:1]
        packed_ple = first_chunk.dtype == torch.uint8
        if packed_ple:
            ple_head_dim *= 2
            if ple_head_dim != self.config.ple_head_dim:
                raise ValueError("Packed NVFP4 PLE width disagrees with model geometry")
            global_scale = reader.get_tensor(f"{ple_scale_key}_2")
            if global_scale.device.type != "cpu" or global_scale.numel() != 1:
                raise ValueError("Expected one host-side NVFP4 PLE global scale")
            ple_scale_val = float(global_scale.reshape(-1)[0])
        keep_fp8_ple = (
            first_chunk.dtype == torch.float8_e4m3fn and ple_scale_key in reader.weight_map
        )
        if not packed_ple and ple_scale_key in reader.weight_map:
            ple_scale_t = reader.get_slice(ple_scale_key)[:].to(dtype=torch.float32).reshape(-1)
            ple_scale_val = float(ple_scale_t[0])
        shard_dtype = torch.float8_e4m3fn if keep_fp8_ple else torch.bfloat16
        if self.ple_host_offload:
            ngram_shard = torch.empty(
                (total_local_rows, ple_head_dim), dtype=shard_dtype, pin_memory=True
            )
            _advise_hugepage(ngram_shard)
        else:
            ngram_shard = torch.empty(
                (total_local_rows, ple_head_dim), dtype=shard_dtype, device=self.device
            )
        cursor = 0
        for offset_i, s_idx in enumerate(range(start_shard, end_shard)):
            s_key = f"{ple_prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            n_rows = shard_rows[offset_i]
            chunk = reader.get_slice(s_key)[:]
            if packed_ple:
                scales = reader.get_slice(f"{s_key}_scale")
                for start in range(0, n_rows, 65536):
                    end = min(start + 65536, n_rows)
                    decoded = unpack_nvfp4_embedding(
                        chunk[start:end].to(self.device),
                        scales[start:end].to(self.device),
                        ple_scale_val,
                    )
                    ngram_shard[cursor + start : cursor + end].copy_(decoded)
            elif keep_fp8_ple:
                if self.ple_host_offload:
                    ngram_shard[cursor : cursor + n_rows].copy_(chunk)
                else:
                    ngram_shard[cursor : cursor + n_rows].copy_(
                        chunk.to(device=self.device, non_blocking=True)
                    )
            elif self.ple_host_offload:
                if ple_scale_val != 1.0:
                    chunk = (chunk.to(dtype=torch.float32) * ple_scale_val).to(dtype=torch.bfloat16)
                elif chunk.dtype != torch.bfloat16:
                    chunk = chunk.to(dtype=torch.bfloat16)
                ngram_shard[cursor : cursor + n_rows].copy_(chunk)
            else:
                gpu_chunk = chunk.to(device=self.device, non_blocking=True)
                if ple_scale_val != 1.0:
                    gpu_chunk = (gpu_chunk.to(dtype=torch.float32) * ple_scale_val).to(
                        dtype=torch.bfloat16
                    )
                elif gpu_chunk.dtype != torch.bfloat16:
                    gpu_chunk = gpu_chunk.to(dtype=torch.bfloat16)
                ngram_shard[cursor : cursor + n_rows].copy_(gpu_chunk)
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
            device=self.device, dtype=torch.bfloat16, non_blocking=True
        )
        w_val = reader.get_slice(f"{ple_prefix}value_proj.weight")[:].to(
            device=self.device, dtype=torch.bfloat16, non_blocking=True
        )
        w_ple_kv = torch.cat([w_key, w_val], dim=0).contiguous()
        del w_key, w_val

        norm_key_w = (
            reader.get_slice(f"{ple_prefix}norm_key.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            .contiguous()
        )
        norm_query_w = (
            reader.get_slice(f"{ple_prefix}norm_query.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            .contiguous()
        )
        norm_conv_w = (
            reader.get_slice(f"{ple_prefix}norm_conv.weight")[:]
            .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            .contiguous()
        )
        conv_w = (
            reader.get_slice(f"{ple_prefix}conv1d.weight")[:]
            .squeeze(1)
            .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
            .contiguous()
        )
        return Qwen4PleWeights(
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
            ple_scale=ple_scale_val if keep_fp8_ple else 1.0,
        )

    def _barrier(self) -> None:
        if self.world_size > 1 and self.exchange_group is not None:
            dist.barrier(group=self.exchange_group)

    def _all_reduce_decode(self, input_: torch.Tensor, *, output: torch.Tensor) -> None:
        if self.world_size == 1 or self.communicator is None:
            if output.data_ptr() != input_.data_ptr():
                output.copy_(input_)
            return
        self.communicator.all_reduce(input_, output=output)

    def _all_reduce_prefill(self, input_: torch.Tensor, *, output: torch.Tensor) -> None:
        if self.world_size == 1 or self.communicator is None:
            if output.data_ptr() != input_.data_ptr():
                output.copy_(input_)
            return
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

    def _run_moe_layer(
        self,
        lw: Qwen4LinearLayerWeights | Qwen4QsaLayerWeights,
        mixed: torch.Tensor,
        *,
        num_active_rows: int,
    ) -> torch.Tensor:
        if lw.nvfp4_moe is not None:
            nv = lw.nvfp4_moe
            return sparse_moe_nvfp4_tp8_forward(
                mixed,
                lw.w_router_shared_gu,
                lw.w_shared_down,
                lw.w_experts_gate_up,
                nv.w1_sf,
                nv.w1_alpha,
                nv.w1_input_scale,
                lw.w_experts_down,
                nv.w2_sf,
                nv.w2_alpha,
                nv.w2_input_scale,
                router_shared_buf=self.router_shared_buf,
                topk_ids_buf=self.topk_ids_buf,
                topk_weights_f32_buf=self.topk_weights_buf,
                shared_gate_scale_buf=self.shared_gate_scale_buf,
                shared_inter_buf=self.shared_inter_buf,
                shared_out_buf=self.shared_out_buf,
                moe_out_buf=self.moe_out_buf,
                num_active_rows=num_active_rows,
                quant_mode=self.nvfp4_moe_quant_mode,
                w2_alpha_w4a16=nv.w2_alpha_w4a16,
                b12x_weight_views=nv.b12x_weight_views,
                b12x_micro_ws=self._b12x_micro_ws,
                b12x_dyn_ws=self._b12x_dyn_ws,
            )
        if self.num_experts == 512:
            return sparse_moe_bf16_512_tp8_forward(
                mixed,
                lw.w_router_shared_gu,
                lw.w_shared_down,
                lw.w_experts_gate_up,
                lw.w_experts_down,
                router_shared_buf=self.router_shared_buf,
                topk_ids_buf=self.topk_ids_buf,
                topk_weights_f32_buf=self.topk_weights_buf,
                shared_gate_scale_buf=self.shared_gate_scale_buf,
                shared_inter_buf=self.shared_inter_buf,
                shared_out_buf=self.shared_out_buf,
                sorted_pair_ids_buf=self.sorted_pair_ids_buf,
                expert_ids_per_tile_buf=self.expert_ids_per_tile_buf,
                num_valid_tiles_buf=self.num_valid_tiles_buf,
                moe_inter_buf=self.moe_inter_buf,
                pair_out_buf=self.pair_out_buf,
                moe_out_buf=self.moe_out_buf,
                num_active_rows=num_active_rows,
            )
        return sparse_moe_tp8_forward(
            mixed,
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
            num_active_rows=num_active_rows,
            w_experts_gate_up_scale=lw.w_experts_gate_up_scale,
            w_experts_down_scale=lw.w_experts_down_scale,
            offload_staging=self._expert_offload_staging,
            fc1_up_first=not self.is_fp8_checkpoint,
        )

    def _run_gdn_decode(
        self,
        lw: Qwen4LinearLayerWeights,
        qkvzba: torch.Tensor,
        *,
        bucket: int,
        eps: float,
        sig_gate: bool,
    ) -> torch.Tensor:
        g = self.n_gdn_groups
        if self.gdn_v_per_k == 3:
            stride_g = self.gdn_qkvzba_group
            for gi in range(g):
                qkvzba_g = qkvzba[:, gi * stride_g : (gi + 1) * stride_g]
                linear_attn_decode_step_vk6(
                    qkvzba_g,
                    self.conv_states[lw.state_layer_idx, gi],
                    lw.conv_w[gi],
                    lw.a_log[gi],
                    lw.dt_bias[gi],
                    self.ssm_states[lw.state_layer_idx, gi],
                    lw.gated_norm_w,
                    self.dec_positions_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    qkv_conv_buf=self.qkv_conv_buf[:bucket],
                    raw_out_buf=self.lin_raw_out_buf[:bucket],
                    gated_out_buf=self.lin_group_gated_out_buf[gi, :bucket],
                    num_active_rows=bucket,
                    eps=eps,
                    qk_norm_buf=self.lin_qk_norm_buf[:bucket],
                    use_sigmoid_gate=sig_gate,
                )
            if g == 1:
                return self.lin_group_gated_out_buf[0, :bucket]
            return gather_gdn_group_outputs(
                self.lin_group_gated_out_buf, out=self.lin_gated_out_buf, rows=bucket
            )
        if g > 1:
            grouped = linear_attn_decode_step_grouped(
                qkvzba,
                self.conv_states[lw.state_layer_idx],
                lw.conv_w,
                lw.a_log,
                lw.dt_bias,
                self.ssm_states[lw.state_layer_idx],
                lw.gated_norm_w,
                self.dec_positions_gpu[:bucket],
                self.dec_req_slot_ids_gpu[:bucket],
                gated_out_buf=self.lin_gated_out_buf[:bucket],
                num_active_rows=bucket,
                eps=eps,
                use_sigmoid_gate=sig_gate,
            )
            if grouped is not None:
                return grouped
        for gi in range(g):
            qkvzba_g = qkvzba[:, gi * 1544 : (gi + 1) * 1544]
            linear_attn_decode_step(
                qkvzba_g,
                self.conv_states[lw.state_layer_idx, gi],
                lw.conv_w[gi],
                lw.a_log[gi],
                lw.dt_bias[gi],
                self.ssm_states[lw.state_layer_idx, gi],
                lw.gated_norm_w,
                self.dec_positions_gpu[:bucket],
                self.dec_req_slot_ids_gpu[:bucket],
                qkv_conv_buf=self.qkv_conv_buf[:bucket],
                raw_out_buf=self.lin_raw_out_buf[:bucket],
                gated_out_buf=self.lin_group_gated_out_buf[gi, :bucket],
                num_active_rows=bucket,
                eps=eps,
                qk_norm_buf=self.lin_qk_norm_buf[:bucket],
                use_sigmoid_gate=sig_gate,
            )
        if g == 1:
            return self.lin_group_gated_out_buf[0, :bucket]
        return gather_gdn_group_outputs(
            self.lin_group_gated_out_buf, out=self.lin_gated_out_buf, rows=bucket
        )

    def _run_gdn_varlen(
        self,
        lw: Qwen4LinearLayerWeights,
        qkvzba: torch.Tensor,
        *,
        total_tokens: int,
        num_seqs: int,
        max_q_len: int,
        qsl: torch.Tensor,
        qsl_i64: torch.Tensor | None = None,
        restore_ids: torch.Tensor | None,
        save_ids: torch.Tensor | None,
        eps: float,
        sig_gate: bool,
        is_spec_verify: bool,
        save_chunk_aligned: bool,
        has_save_slots: bool | None,
        use_tree_wy: bool,
    ) -> torch.Tensor:
        g = self.n_gdn_groups
        if self.gdn_v_per_k == 3:
            stride_g = self.gdn_qkvzba_group
            for gi in range(g):
                qkvzba_g = qkvzba[:, gi * stride_g : (gi + 1) * stride_g]
                cached_conv = (
                    self.cached_conv_states[lw.state_layer_idx, gi]
                    if self.cached_conv_states is not None
                    else None
                )
                cached_ssm = (
                    self.cached_ssm_states[lw.state_layer_idx, gi]
                    if self.cached_ssm_states is not None
                    else None
                )
                linear_attn_prefill_varlen_vk6(
                    qkvzba_g,
                    self.conv_states[lw.state_layer_idx, gi],
                    lw.conv_w[gi],
                    lw.a_log[gi],
                    lw.dt_bias[gi],
                    self.ssm_states[lw.state_layer_idx, gi],
                    lw.gated_norm_w,
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    qkv_conv_buf=self.qkv_conv_buf[:total_tokens],
                    raw_out_buf=self.lin_raw_out_buf[:total_tokens],
                    gated_out_buf=self.lin_group_gated_out_buf[gi, :total_tokens],
                    num_seqs=num_seqs,
                    eps=eps,
                    qk_norm_buf=self.lin_qk_norm_buf[:total_tokens],
                    cached_conv_state=cached_conv,
                    cached_ssm_state=cached_ssm,
                    restore_slot_ids=restore_ids,
                    save_slot_ids=save_ids,
                    use_sigmoid_gate=sig_gate,
                    max_seq_len=0 if is_spec_verify else max_q_len,
                    save_chunk_aligned=save_chunk_aligned,
                    has_save_slots=has_save_slots,
                    prefill_ws=None if is_spec_verify else self._gdn_prefill_ws,
                    cu_seqlens_i64=qsl_i64,
                )
            if g == 1:
                return self.lin_group_gated_out_buf[0, :total_tokens]
            return gather_gdn_group_outputs(
                self.lin_group_gated_out_buf, out=self.lin_gated_out_buf, rows=total_tokens
            )
        if g > 1 and is_spec_verify and not use_tree_wy:
            grouped_v = linear_attn_spec_verify_grouped(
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
                gated_out_buf=self.lin_gated_out_buf[:total_tokens],
                num_seqs=num_seqs,
                max_q_len=max_q_len,
                eps=eps,
                cached_conv_states=(
                    self.cached_conv_states[lw.state_layer_idx]
                    if self.cached_conv_states is not None
                    else None
                ),
                cached_ssm_states=(
                    self.cached_ssm_states[lw.state_layer_idx]
                    if self.cached_ssm_states is not None
                    else None
                ),
                restore_slot_ids=restore_ids,
                save_slot_ids=save_ids,
                use_sigmoid_gate=sig_gate,
                dummy_slot=self.dummy_slot,
            )
            if grouped_v is not None:
                return grouped_v
        if g > 1 and not is_spec_verify:
            batched = linear_attn_prefill_varlen_grouped(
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
                gated_out_buf=self.lin_gated_out_buf[:total_tokens],
                num_seqs=num_seqs,
                eps=eps,
                cached_conv_states=(
                    self.cached_conv_states[lw.state_layer_idx]
                    if self.cached_conv_states is not None
                    else None
                ),
                cached_ssm_states=(
                    self.cached_ssm_states[lw.state_layer_idx]
                    if self.cached_ssm_states is not None
                    else None
                ),
                restore_slot_ids=restore_ids,
                save_slot_ids=save_ids,
                use_sigmoid_gate=sig_gate,
                max_seq_len=max_q_len,
                has_save_slots=has_save_slots,
                prefill_ws=self._gdn_prefill_ws,
                cu_seqlens_i64=qsl_i64,
            )
            if batched is not None:
                return batched
        for gi in range(g):
            qkvzba_g = qkvzba[:, gi * 1544 : (gi + 1) * 1544]
            cached_conv = (
                self.cached_conv_states[lw.state_layer_idx, gi]
                if self.cached_conv_states is not None
                else None
            )
            cached_ssm = (
                self.cached_ssm_states[lw.state_layer_idx, gi]
                if self.cached_ssm_states is not None
                else None
            )
            if is_spec_verify:
                tree_out: dict[str, Any] | None = {} if use_tree_wy else None
                linear_attn_spec_verify(
                    qkvzba_g,
                    self.conv_states[lw.state_layer_idx, gi],
                    lw.conv_w[gi],
                    lw.a_log[gi],
                    lw.dt_bias[gi],
                    self.ssm_states[lw.state_layer_idx, gi],
                    lw.gated_norm_w,
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    qkv_conv_buf=self.qkv_conv_buf[:total_tokens],
                    raw_out_buf=self.lin_raw_out_buf[:total_tokens],
                    gated_out_buf=self.lin_group_gated_out_buf[gi, :total_tokens],
                    num_seqs=num_seqs,
                    max_q_len=max_q_len,
                    eps=eps,
                    qk_norm_buf=self.lin_qk_norm_buf[:total_tokens],
                    cached_conv_state=cached_conv,
                    cached_ssm_state=cached_ssm,
                    restore_slot_ids=restore_ids,
                    save_slot_ids=save_ids,
                    use_sigmoid_gate=sig_gate,
                    use_tree_wy=use_tree_wy,
                    tree_commit_out=tree_out,
                )
                if tree_out is not None and "batch" in tree_out:
                    self._pending_tree_commits[(lw.state_layer_idx, gi)] = tree_out["batch"]
            else:
                linear_attn_prefill_varlen(
                    qkvzba_g,
                    self.conv_states[lw.state_layer_idx, gi],
                    lw.conv_w[gi],
                    lw.a_log[gi],
                    lw.dt_bias[gi],
                    self.ssm_states[lw.state_layer_idx, gi],
                    lw.gated_norm_w,
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    qkv_conv_buf=self.qkv_conv_buf[:total_tokens],
                    raw_out_buf=self.lin_raw_out_buf[:total_tokens],
                    gated_out_buf=self.lin_group_gated_out_buf[gi, :total_tokens],
                    num_seqs=num_seqs,
                    eps=eps,
                    qk_norm_buf=self.lin_qk_norm_buf[:total_tokens],
                    cached_conv_state=cached_conv,
                    cached_ssm_state=cached_ssm,
                    restore_slot_ids=restore_ids,
                    save_slot_ids=save_ids,
                    use_sigmoid_gate=sig_gate,
                    max_seq_len=max_q_len,
                    save_chunk_aligned=save_chunk_aligned,
                    has_save_slots=has_save_slots,
                    prefill_ws=self._gdn_prefill_ws,
                    cu_seqlens_i64=qsl_i64,
                )
        if g == 1:
            return self.lin_group_gated_out_buf[0, :total_tokens]
        return gather_gdn_group_outputs(
            self.lin_group_gated_out_buf, out=self.lin_gated_out_buf, rows=total_tokens
        )

    def _run_decode_bucket_forward(self, bucket: int) -> None:
        eps = self.config.rms_norm_eps
        sm_scale = self.config.head_dim**-0.5
        sig_gate = self.config.use_sigmoid_gate

        embed = self.embed_buf[:bucket]
        hyper = self.hyper_buf[:bucket]
        h_norm = self.h_norm_buf[:bucket]
        mixed = self.mixed_buf[:bucket]
        inj = self.hc_inj_buf[:bucket]
        proj_local = self.proj_local_buf[:bucket]
        reduced = self.reduced_buf[:bucket]

        ext = get_qwen35_cuda_ext()
        main_stream = torch.cuda.current_stream(self.device)
        stream_handle = main_stream.cuda_stream
        ext.launch_decode_select_tokens(
            self.dec_token_ids_gpu,
            self.last_token_gpu,
            self.dec_req_slot_ids_gpu,
            self.dec_mode_gpu,
            bucket,
            self.max_seqs,
            stream_handle,
        )

        num_layers = len(self.layers)
        ple_layer_idx = self.ple.layer_idx if self.ple is not None else -1
        ple_prefetched = self.ple is not None and ple_layer_idx > 0 and self.ple_host_offload
        if ple_prefetched and self.ple is not None:
            self._ple_start_event.record(main_stream)
            self.ple_stream.wait_event(self._ple_start_event)
            with torch.cuda.stream(self.ple_stream):
                ple_ngram_lookup_decode(
                    self.dec_token_ids_gpu[:bucket],
                    self.dec_positions_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    self.ple_tok_hist,
                    self.ple.layer_multipliers,
                    self.ple.head_vocab_sizes,
                    self.ple.head_offsets,
                    self.ple.ngram_shard,
                    local_embed_out=self.ple_prefetch_buf[:bucket],
                    row_start=self.ple.row_start,
                    row_end=self.ple.row_end,
                    eos_token_id=self.config.eos_token_id,
                    num_active_rows=bucket,
                    mix_buf=self.ple_mix_buf[:bucket],
                    ple_scale=self.ple.ple_scale,
                )
            self._ple_done_event.record(self.ple_stream)

        torch.index_select(
            self.embed_weight, 0, self.dec_token_ids_gpu[:bucket], out=embed
        )
        widen_streams_4x(embed, out=hyper)
        grouped_zero_centered_rmsnorm(
            hyper, self.layers[0].attn_hc.hc_norm_w, out=h_norm, eps=eps
        )

        for idx, lw in enumerate(self.layers):
            if idx == ple_layer_idx and self.ple is not None:
                if ple_prefetched:
                    main_stream.wait_event(self._ple_done_event)
                    ple_local = self.ple_prefetch_buf[:bucket]
                    if self.world_size > 1:
                        self._all_reduce_decode(ple_local, output=reduced)
                        ple_embed = reduced
                    else:
                        ple_embed = ple_local
                else:
                    ple_dst = reduced if self.world_size == 1 else proj_local
                    ple_ngram_lookup_decode(
                        self.dec_token_ids_gpu[:bucket],
                        self.dec_positions_gpu[:bucket],
                        self.dec_req_slot_ids_gpu[:bucket],
                        self.ple_tok_hist,
                        self.ple.layer_multipliers,
                        self.ple.head_vocab_sizes,
                        self.ple.head_offsets,
                        self.ple.ngram_shard,
                        local_embed_out=ple_dst,
                        row_start=self.ple.row_start,
                        row_end=self.ple.row_end,
                        eos_token_id=self.config.eos_token_id,
                        num_active_rows=bucket,
                        mix_buf=self.ple_mix_buf[:bucket],
                        ple_scale=self.ple.ple_scale,
                    )
                    if self.world_size > 1:
                        self._all_reduce_decode(proj_local, output=reduced)
                    ple_embed = reduced
                ple_gate_and_conv_decode(
                    ple_embed,
                    hyper,
                    self.ple.w_ple_kv,
                    self.ple.norm_key_w,
                    self.ple.norm_query_w,
                    self.ple.norm_conv_w,
                    self.ple.conv_w,
                    self.ple_conv_state,
                    self.dec_positions_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    ple_kv_buf=self.ple_kv_buf,
                    key_normed_buf=self.ple_kn_buf,
                    query_normed_buf=self.ple_qn_buf,
                    gated_value_buf=self.ple_gv_buf,
                    gv_normed_buf=self.ple_gvn_buf,
                    num_active_rows=bucket,
                    eps=eps,
                )
                grouped_zero_centered_rmsnorm(
                    hyper, lw.attn_hc.hc_norm_w, out=h_norm, eps=eps
                )

            hc_mix_from_normed(
                h_norm,
                lw.attn_hc.w_down_inj,
                lw.attn_hc.w_up,
                down_inj_buf=self.hc_down_inj_buf,
                low_buf=self.hc_low_buf,
                up_buf=self.hc_up_buf,
                mixed_out=mixed,
                inj_out=inj,
            )

            attn_proj_dst = reduced if self.world_size == 1 else proj_local
            if isinstance(lw, Qwen4LinearLayerWeights):
                qkvzba = self.qkvzba_buf[:bucket]
                skinny_linear(mixed, lw.w_qkvzba, out=qkvzba)
                gated = self._run_gdn_decode(
                    lw, qkvzba, bucket=bucket, eps=eps, sig_gate=sig_gate
                )
                qwen4_projection(gated, lw.w_out_proj, out=attn_proj_dst)
            else:
                qkv_idx = self.qkv_idx_buf[:bucket]
                q_out = self.q_attn_buf[:bucket]
                gate_out = self.gate_attn_buf[:bucket]
                idx_q = self.idx_q_buf[:bucket]
                attn_out = self.attn_out_buf[:bucket]
                skinny_linear(mixed, lw.w_qkv_idx, out=qkv_idx)
                qwen4_qsa_prologue_decode(
                    qkv_idx,
                    self.dec_positions_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    self.page_table_gpu,
                    lw.q_norm_w,
                    lw.k_norm_w,
                    lw.idx_q_norm_w,
                    lw.idx_k_norm_w,
                    self.cos_cache,
                    self.sin_cache,
                    q_out=q_out,
                    gate_out=gate_out,
                    idx_q_out=idx_q,
                    dummy_slot=self.dummy_slot,
                    k_cache=self.k_caches[lw.kv_layer_idx],
                    v_cache=self.v_caches[lw.kv_layer_idx],
                    idx_k_tail=self.idx_k_tails[lw.kv_layer_idx],
                    idx_k_comp_cache=self.idx_k_comp_caches[lw.kv_layer_idx],
                    num_active_rows=bucket,
                    eps=eps,
                    n_q_local=self.n_q_local,
                    n_kv_local=self.n_kv_local,
                    rope_positions=self.dec_rope_positions_gpu[:bucket],
                )
                paged_qsa_decode_gated(
                    q_out,
                    gate_out,
                    idx_q,
                    self.k_caches[lw.kv_layer_idx],
                    self.v_caches[lw.kv_layer_idx],
                    self.idx_k_comp_caches[lw.kv_layer_idx],
                    self.page_table_gpu,
                    self.dec_positions_gpu[:bucket],
                    self.dec_seq_lens_gpu[:bucket],
                    self.dec_req_slot_ids_gpu[:bucket],
                    qsa_scores_buf=self.qsa_scores_buf[:bucket],
                    qsa_page_mask_buf=self.qsa_page_mask_buf[:bucket],
                    qsa_top512_buf=self.qsa_top512_buf[:bucket],
                    partial_acc=self.partial_acc_buf[:bucket],
                    partial_m=self.partial_m_buf[:bucket],
                    partial_l=self.partial_l_buf[:bucket],
                    out=attn_out,
                    num_active_seqs=bucket,
                    sm_scale=sm_scale,
                    n_q_local=self.n_q_local,
                    n_kv_local=self.n_kv_local,
                    qsa_vis_lens_buf=self.qsa_vis_lens_buf[:bucket],
                    fi_topk_ws=self._fi_topk_ws,
                )
                qwen4_projection(attn_out, lw.w_o_proj, out=attn_proj_dst)

            if self.world_size > 1:
                self._all_reduce_decode(proj_local, output=reduced)
            hc_combine_and_grouped_rmsnorm(
                reduced,
                hyper,
                inj,
                lw.mlp_hc.hc_norm_w,
                next_h_norm_out=h_norm,
                eps=eps,
            )

            hc_mix_from_normed(
                h_norm,
                lw.mlp_hc.w_down_inj,
                lw.mlp_hc.w_up,
                down_inj_buf=self.hc_down_inj_buf,
                low_buf=self.hc_low_buf,
                up_buf=self.hc_up_buf,
                mixed_out=mixed,
                inj_out=inj,
            )
            moe_local = self._run_moe_layer(lw, mixed, num_active_rows=bucket)
            moe_reduced = moe_local if self.world_size == 1 else reduced
            if self.world_size > 1:
                self._all_reduce_decode(moe_local, output=reduced)

            # Layer `ple_layer_idx - 1` must NOT fuse next `attn_hc.hc_norm` because PLE mutates
            # `hyper` first; all other layers fuse `next_layer.attn_hc.hc_norm` or `final_hc.hc_norm`.
            if idx + 1 == ple_layer_idx:
                hc_combine(moe_reduced, hyper, inj)
            else:
                next_hc_norm_w = (
                    self.layers[idx + 1].attn_hc.hc_norm_w
                    if idx + 1 < num_layers
                    else self.final_hc.hc_norm_w
                )
                hc_combine_and_grouped_rmsnorm(
                    moe_reduced,
                    hyper,
                    inj,
                    next_hc_norm_w,
                    next_h_norm_out=h_norm,
                    eps=eps,
                )

        hc_mix_from_normed(
            h_norm,
            self.final_hc.w_down_inj,
            self.final_hc.w_up,
            down_inj_buf=self.hc_down_inj_buf,
            low_buf=self.hc_low_buf,
            up_buf=self.hc_up_buf,
            mixed_out=mixed,
            inj_out=None,
        )
        logits = self.logits_local_buf[:bucket]
        torch.matmul(mixed, self.lm_head_weight.t(), out=logits)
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

    def _run_prefill_varlen_forward(
        self,
        *,
        total_tokens: int,
        num_seqs: int,
        num_sample_rows: int,
        max_q_len: int,
        max_kv_len: int = 0,
        qsl_gpu: torch.Tensor | None = None,
        sample_all_rows_direct: bool = False,
        is_spec_verify: bool = False,
        save_chunk_aligned: bool = False,
        has_save_slots: bool | None = None,
        use_tree_wy: bool = False,
        q_start_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        is_multimodal: bool = False,
        use_certified: bool = True,
    ) -> None:
        eps = self.config.rms_norm_eps
        sm_scale = self.config.head_dim**-0.5
        sig_gate = self.config.use_sigmoid_gate

        embed = self.embed_buf[:total_tokens]
        hyper = self.hyper_buf[:total_tokens]
        h_norm = self.h_norm_buf[:total_tokens]
        mixed = self.mixed_buf[:total_tokens]
        inj = self.hc_inj_buf[:total_tokens]
        proj_local = self.proj_local_buf[:total_tokens]
        reduced = self.reduced_buf[:total_tokens]
        qsl = qsl_gpu if qsl_gpu is not None else self.query_start_loc_gpu[: num_seqs + 1]
        qsl_i64 = (
            self.query_start_loc_i64_gpu[: num_seqs + 1]
            if qsl_gpu is None and not is_spec_verify
            else None
        )
        restore_ids = (
            self.restore_slot_ids_gpu[:num_seqs]
            if self.restore_slot_ids_gpu is not None
            else None
        )
        save_ids = (
            self.save_slot_ids_gpu[:total_tokens]
            if self.save_slot_ids_gpu is not None
            else None
        )

        num_layers = len(self.layers)
        ple_layer_idx = self.ple.layer_idx if self.ple is not None else -1
        ple_prefetched = self.ple is not None and ple_layer_idx > 0 and self.ple_host_offload
        main_stream = torch.cuda.current_stream(self.device)
        if ple_prefetched and self.ple is not None:
            self._ple_start_event.record(main_stream)
            self.ple_stream.wait_event(self._ple_start_event)
            with torch.cuda.stream(self.ple_stream):
                ple_ngram_lookup_varlen(
                    self.token_ids_gpu[:total_tokens],
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    self.ple_tok_hist,
                    self.ple.layer_multipliers,
                    self.ple.head_vocab_sizes,
                    self.ple.head_offsets,
                    self.ple.ngram_shard,
                    local_embed_out=self.ple_prefetch_buf[:total_tokens],
                    row_start=self.ple.row_start,
                    row_end=self.ple.row_end,
                    eos_token_id=self.config.eos_token_id,
                    num_seqs=num_seqs,
                    cached_ple_hist=self.cached_ple_tok_hist,
                    restore_slot_ids=restore_ids,
                    save_slot_ids=save_ids,
                    mix_buf=self.ple_mix_buf[:total_tokens],
                    ple_scale=self.ple.ple_scale,
                )
            self._ple_done_event.record(self.ple_stream)

        torch.index_select(
            self.embed_weight, 0, self.token_ids_gpu[:total_tokens], out=embed
        )
        mm_cos_row: torch.Tensor | None = None
        mm_sin_row: torch.Tensor | None = None
        deepstack_buf: torch.Tensor | None = None
        if (
            is_multimodal
            and not is_spec_verify
            and self.vision_cfg is not None
            and self._slot_mm_states
            and q_start_np is not None
            and slot_np is not None
            and pos_np is not None
        ):
            mm_cos_row, mm_sin_row, deepstack_buf = merge_qwen4_multimodal_prefill(
                slot_states=self._slot_mm_states,
                emb=embed,
                q_start_np=q_start_np,
                slot_np=slot_np,
                pos_np=pos_np,
                positions_gpu=self.positions_gpu[:total_tokens],
                cos_table=self.cos_cache,
                sin_table=self.sin_cache,
                mrope_section=self.vision_cfg.mrope_section,
                mrope_interleaved=self.vision_cfg.mrope_interleaved,
                half_dim_table=True,
            )
        widen_streams_4x(embed, out=hyper)
        grouped_zero_centered_rmsnorm(
            hyper, self.layers[0].attn_hc.hc_norm_w, out=h_norm, eps=eps
        )

        for idx, lw in enumerate(self.layers):
            if idx == ple_layer_idx and self.ple is not None:
                if ple_prefetched:
                    main_stream.wait_event(self._ple_done_event)
                    ple_local = self.ple_prefetch_buf[:total_tokens]
                    if self.world_size > 1:
                        self._all_reduce_prefill(ple_local, output=reduced)
                        ple_embed = reduced
                    else:
                        ple_embed = ple_local
                else:
                    ple_dst = reduced if self.world_size == 1 else proj_local
                    ple_ngram_lookup_varlen(
                        self.token_ids_gpu[:total_tokens],
                        qsl,
                        self.positions_gpu[:total_tokens],
                        self.req_slot_ids_gpu[:total_tokens],
                        self.ple_tok_hist,
                        self.ple.layer_multipliers,
                        self.ple.head_vocab_sizes,
                        self.ple.head_offsets,
                        self.ple.ngram_shard,
                        local_embed_out=ple_dst,
                        row_start=self.ple.row_start,
                        row_end=self.ple.row_end,
                        eos_token_id=self.config.eos_token_id,
                        num_seqs=num_seqs,
                        cached_ple_hist=self.cached_ple_tok_hist,
                        restore_slot_ids=restore_ids,
                        save_slot_ids=save_ids,
                        mix_buf=self.ple_mix_buf[:total_tokens],
                        ple_scale=self.ple.ple_scale,
                    )
                    if self.world_size > 1:
                        self._all_reduce_prefill(proj_local, output=reduced)
                    ple_embed = reduced
                ple_gate_and_conv_varlen(
                    ple_embed,
                    hyper,
                    self.ple.w_ple_kv,
                    self.ple.norm_key_w,
                    self.ple.norm_query_w,
                    self.ple.norm_conv_w,
                    self.ple.conv_w,
                    self.ple_conv_state,
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    ple_kv_buf=self.ple_kv_buf,
                    key_normed_buf=self.ple_kn_buf,
                    query_normed_buf=self.ple_qn_buf,
                    gated_value_buf=self.ple_gv_buf,
                    gv_normed_buf=self.ple_gvn_buf,
                    num_seqs=num_seqs,
                    eps=eps,
                    cached_ple_conv=self.cached_ple_conv_state,
                    restore_slot_ids=restore_ids,
                    save_slot_ids=save_ids,
                )
                grouped_zero_centered_rmsnorm(
                    hyper, lw.attn_hc.hc_norm_w, out=h_norm, eps=eps
                )

            hc_mix_from_normed(
                h_norm,
                lw.attn_hc.w_down_inj,
                lw.attn_hc.w_up,
                down_inj_buf=self.hc_down_inj_buf,
                low_buf=self.hc_low_buf,
                up_buf=self.hc_up_buf,
                mixed_out=mixed,
                inj_out=inj,
            )

            attn_proj_dst = reduced if self.world_size == 1 else proj_local
            if isinstance(lw, Qwen4LinearLayerWeights):
                qkvzba = self.qkvzba_buf[:total_tokens]
                skinny_linear(mixed, lw.w_qkvzba, out=qkvzba)
                gated = self._run_gdn_varlen(
                    lw,
                    qkvzba,
                    total_tokens=total_tokens,
                    num_seqs=num_seqs,
                    max_q_len=max_q_len,
                    qsl=qsl,
                    qsl_i64=qsl_i64,
                    restore_ids=restore_ids,
                    save_ids=save_ids,
                    eps=eps,
                    sig_gate=sig_gate,
                    is_spec_verify=is_spec_verify,
                    save_chunk_aligned=save_chunk_aligned,
                    has_save_slots=has_save_slots,
                    use_tree_wy=use_tree_wy,
                )
                torch.matmul(gated, lw.w_out_proj.t(), out=attn_proj_dst)
            else:
                qkv_idx = self.qkv_idx_buf[:total_tokens]
                q_out = self.q_attn_buf[:total_tokens]
                gate_out = self.gate_attn_buf[:total_tokens]
                idx_q = self.idx_q_buf[:total_tokens]
                attn_out = self.attn_out_buf[:total_tokens]
                skinny_linear(mixed, lw.w_qkv_idx, out=qkv_idx)
                use_row_cs = mm_cos_row is not None and mm_sin_row is not None
                eff_cos = mm_cos_row if use_row_cs else self.cos_cache
                eff_sin = mm_sin_row if use_row_cs else self.sin_cache
                assert eff_cos is not None and eff_sin is not None
                prologue_rope_pos = (
                    self._row_idx_i32_gpu[:total_tokens]
                    if use_row_cs
                    else self.rope_positions_gpu[:total_tokens]
                )
                qwen4_qsa_prologue_varlen(
                    qkv_idx,
                    qsl,
                    self.positions_gpu[:total_tokens],
                    self.req_slot_ids_gpu[:total_tokens],
                    self.page_table_gpu,
                    lw.q_norm_w,
                    lw.k_norm_w,
                    lw.idx_q_norm_w,
                    lw.idx_k_norm_w,
                    eff_cos,
                    eff_sin,
                    q_out=q_out,
                    gate_out=gate_out,
                    idx_q_out=idx_q,
                    dummy_slot=self.dummy_slot,
                    k_cache=self.k_caches[lw.kv_layer_idx],
                    v_cache=self.v_caches[lw.kv_layer_idx],
                    idx_k_tail=self.idx_k_tails[lw.kv_layer_idx],
                    idx_k_comp_cache=self.idx_k_comp_caches[lw.kv_layer_idx],
                    num_seqs=num_seqs,
                    eps=eps,
                    cached_idx_k_tail=(
                        self.cached_idx_k_tails[lw.kv_layer_idx]
                        if self.cached_idx_k_tails is not None
                        else None
                    ),
                    restore_slot_ids=restore_ids,
                    save_slot_ids=save_ids,
                    n_q_local=self.n_q_local,
                    n_kv_local=self.n_kv_local,
                    max_q_len=max_q_len,
                    rope_positions=prologue_rope_pos,
                    use_row_cos_sin=use_row_cs,
                )
                if is_spec_verify and total_tokens <= self.partial_acc_buf.shape[0]:
                    paged_qsa_decode_gated(
                        q_out,
                        gate_out,
                        idx_q,
                        self.k_caches[lw.kv_layer_idx],
                        self.v_caches[lw.kv_layer_idx],
                        self.idx_k_comp_caches[lw.kv_layer_idx],
                        self.page_table_gpu,
                        self.positions_gpu[:total_tokens],
                        self.positions_gpu[:total_tokens],
                        self.req_slot_ids_gpu[:total_tokens],
                        qsa_scores_buf=self.qsa_scores_buf[:total_tokens],
                        qsa_page_mask_buf=self.qsa_page_mask_buf[:total_tokens],
                        qsa_top512_buf=self.qsa_top512_buf[:total_tokens],
                        partial_acc=self.partial_acc_buf[:total_tokens],
                        partial_m=self.partial_m_buf[:total_tokens],
                        partial_l=self.partial_l_buf[:total_tokens],
                        out=attn_out,
                        num_active_seqs=total_tokens,
                        sm_scale=sm_scale,
                        n_q_local=self.n_q_local,
                        n_kv_local=self.n_kv_local,
                        pos_is_seqlen=True,
                        query_start_loc=qsl,
                        num_seqs=num_seqs,
                        max_q_len=max_q_len,
                        qsa_vis_lens_buf=self.qsa_vis_lens_buf[:total_tokens],
                        fi_topk_ws=self._fi_topk_ws,
                    )
                else:
                    paged_qsa_prefill_varlen_gated(
                        q_out,
                        gate_out,
                        idx_q,
                        self.k_caches[lw.kv_layer_idx],
                        self.v_caches[lw.kv_layer_idx],
                        self.idx_k_comp_caches[lw.kv_layer_idx],
                        self.page_table_gpu,
                        qsl,
                        self.positions_gpu[:total_tokens],
                        self.req_slot_ids_gpu[:total_tokens],
                        qsa_scores_buf=self.qsa_scores_buf,
                        qsa_page_mask_buf=self.qsa_page_mask_buf[:total_tokens],
                        out=attn_out,
                        num_seqs=num_seqs,
                        max_q_len=max_q_len,
                        sm_scale=sm_scale,
                        n_q_local=self.n_q_local,
                        n_kv_local=self.n_kv_local,
                        qsa_page_group_mask_buf=self.qsa_page_group_mask_buf[:total_tokens],
                        qsa_top512_buf=self.qsa_top512_buf[:total_tokens],
                        max_kv_len=max_kv_len,
                        qsa_vis_lens_buf=self.qsa_vis_lens_buf[:total_tokens],
                        fi_topk_ws=self._fi_topk_ws,
                    )
                torch.matmul(attn_out, lw.w_o_proj.t(), out=attn_proj_dst)

            if self.world_size > 1:
                self._all_reduce_prefill(proj_local, output=reduced)
            hc_combine_and_grouped_rmsnorm(
                reduced,
                hyper,
                inj,
                lw.mlp_hc.hc_norm_w,
                next_h_norm_out=h_norm,
                eps=eps,
            )

            hc_mix_from_normed(
                h_norm,
                lw.mlp_hc.w_down_inj,
                lw.mlp_hc.w_up,
                down_inj_buf=self.hc_down_inj_buf,
                low_buf=self.hc_low_buf,
                up_buf=self.hc_up_buf,
                mixed_out=mixed,
                inj_out=inj,
            )
            moe_local = self._run_moe_layer(lw, mixed, num_active_rows=total_tokens)
            moe_reduced = moe_local if self.world_size == 1 else reduced
            if self.world_size > 1:
                self._all_reduce_prefill(moe_local, output=reduced)

            has_deepstack_add = deepstack_buf is not None and idx < deepstack_buf.shape[0]
            if idx + 1 == ple_layer_idx:
                hc_combine(moe_reduced, hyper, inj)
                if has_deepstack_add and deepstack_buf is not None:
                    hyper.add_(deepstack_buf[idx].repeat(1, 4))
            elif has_deepstack_add and deepstack_buf is not None:
                hc_combine(moe_reduced, hyper, inj)
                hyper.add_(deepstack_buf[idx].repeat(1, 4))
                next_hc_norm_w = (
                    self.layers[idx + 1].attn_hc.hc_norm_w
                    if idx + 1 < num_layers
                    else self.final_hc.hc_norm_w
                )
                grouped_zero_centered_rmsnorm(hyper, next_hc_norm_w, out=h_norm, eps=eps)
            else:
                next_hc_norm_w = (
                    self.layers[idx + 1].attn_hc.hc_norm_w
                    if idx + 1 < num_layers
                    else self.final_hc.hc_norm_w
                )
                hc_combine_and_grouped_rmsnorm(
                    moe_reduced,
                    hyper,
                    inj,
                    next_hc_norm_w,
                    next_h_norm_out=h_norm,
                    eps=eps,
                )

        # `self.hyper_buf[:total_tokens]` now holds post-Layer-39 BF16 `hc_hidden_states` (`[T, 8192]`)
        # for `Qwen4MtpDrafter.draft(...)`, while `final_hc` writes `[T, 2048]` into `mixed`.
        hc_mix_from_normed(
            h_norm,
            self.final_hc.w_down_inj,
            self.final_hc.w_up,
            down_inj_buf=self.hc_down_inj_buf,
            low_buf=self.hc_low_buf,
            up_buf=self.hc_up_buf,
            mixed_out=mixed,
            inj_out=None,
        )

        if num_sample_rows > 0:
            if sample_all_rows_direct:
                sampled_hidden = mixed
            else:
                sampled_hidden = self.sample_hidden_buf[:num_sample_rows]
                torch.index_select(
                    mixed, 0, self.sample_rows_gpu[:num_sample_rows], out=sampled_hidden
                )
            if (
                use_certified
                and self._certified_head is not None
                and num_sample_rows <= self._certified_head.max_rows
            ):
                ids, vals = self._certified_head.forward_local_argmax(sampled_hidden)
                self.out_tokens_gpu[:num_sample_rows, 0].copy_(ids)
                self.out_logprobs_gpu[:num_sample_rows, 0].copy_(vals.float().view(torch.int32))
            else:
                logits = self.logits_local_buf[:num_sample_rows]
                torch.matmul(sampled_hidden, self.lm_head_weight.t(), out=logits)
                self.argmax_channel.gather_argmax(
                    logits,
                    local_top2_vals=self.local_max_vals_buf[:num_sample_rows],
                    local_top2_ids=self.local_max_ids_buf[:num_sample_rows],
                    out_tokens=self.out_tokens_gpu[:num_sample_rows],
                    out_logprob_bits=self.out_logprobs_gpu[:num_sample_rows],
                    vocab_per_rank=self.vocab_per_rank,
                )

    def _reset_runtime_states(self) -> None:
        self.conv_states.zero_()
        self.ssm_states.zero_()
        self.ple_tok_hist.fill_(self.config.eos_token_id)
        self.ple_conv_state.zero_()
        self.idx_k_tails.zero_()
        if self.cached_conv_states is not None:
            self.cached_conv_states.zero_()
        if self.cached_ssm_states is not None:
            self.cached_ssm_states.zero_()
        if self.cached_ple_tok_hist is not None:
            self.cached_ple_tok_hist.fill_(self.config.eos_token_id)
        if self.cached_ple_conv_state is not None:
            self.cached_ple_conv_state.zero_()
        if self.cached_idx_k_tails is not None:
            self.cached_idx_k_tails.zero_()
        self.k_caches.zero_()
        self.v_caches.zero_()
        self.idx_k_comp_caches.zero_()

    def _warmup_and_capture_decode_graphs(self, *, skip_prefill_warmup: bool = False) -> None:
        # Grouped FlashInfer GDN starts at 128 rows. Triton specializes its active
        # row count on divisibility by 16, so shorter unaligned calls cannot warm it.
        self.page_table_gpu.fill_(self.dummy_page)
        warm_cap = min(self.max_step_tokens, self.max_pages_per_seq * 16)
        warm_sizes = [w for w in (1, 2, 5, 16, 32, 128, 129, 2048) if w <= warm_cap]
        if self.spec_method != "none":
            verify_w = self.num_spec_tokens + 1
            if verify_w <= self.max_step_tokens and verify_w not in warm_sizes:
                warm_sizes.append(verify_w)
        if not skip_prefill_warmup:
            for warm_tokens in warm_sizes:
                self.token_ids_gpu[:warm_tokens].zero_()
                self.positions_gpu[:warm_tokens].copy_(
                    torch.arange(warm_tokens, dtype=torch.int32, device=self.device)
                )
                self.rope_positions_gpu[:warm_tokens].copy_(self.positions_gpu[:warm_tokens])
                self.req_slot_ids_gpu[:warm_tokens].fill_(self.dummy_slot)
                self.seq_lens_gpu[0] = warm_tokens
                self.query_start_loc_gpu[0] = 0
                self.query_start_loc_gpu[1] = warm_tokens
                self.query_start_loc_i64_gpu[0] = 0
                self.query_start_loc_i64_gpu[1] = warm_tokens
                self.sample_rows_gpu[0] = warm_tokens - 1
                if self.restore_slot_ids_gpu is not None:
                    self.restore_slot_ids_gpu[0] = -1
                if self.save_slot_ids_gpu is not None:
                    self.save_slot_ids_gpu[:warm_tokens].fill_(-1)
                self._run_prefill_varlen_forward(
                    total_tokens=warm_tokens,
                    num_seqs=1,
                    num_sample_rows=1,
                    max_q_len=warm_tokens,
                    max_kv_len=(
                        4097
                        if warm_tokens in (2, 5, 16)
                        else (2052 if warm_tokens in (4, 32) else warm_tokens)
                    ),
                )
                torch.cuda.synchronize(self.device)
                self._barrier()

        if (not skip_prefill_warmup) and self.max_seqs >= 2 and warm_cap >= 256:
            # Pre-compile FlashInfer multi-sequence GDN CuTe-DSL kernel (`_FullyFusedDeltaRuleSm120`)
            # so the first concurrent prefill batch incurs zero runtime JIT latency.
            self.token_ids_gpu[:256].zero_()
            self.positions_gpu[:128].copy_(torch.arange(128, dtype=torch.int32, device=self.device))
            self.positions_gpu[128:256].copy_(
                torch.arange(128, dtype=torch.int32, device=self.device)
            )
            self.rope_positions_gpu[:256].copy_(self.positions_gpu[:256])
            self.req_slot_ids_gpu[:256].fill_(self.dummy_slot)
            self.seq_lens_gpu[:2].fill_(128)
            self.query_start_loc_gpu[0] = 0
            self.query_start_loc_gpu[1] = 128
            self.query_start_loc_gpu[2] = 256
            self.query_start_loc_i64_gpu[0] = 0
            self.query_start_loc_i64_gpu[1] = 128
            self.query_start_loc_i64_gpu[2] = 256
            self.sample_rows_gpu[0] = 127
            self.sample_rows_gpu[1] = 255
            if self.restore_slot_ids_gpu is not None:
                self.restore_slot_ids_gpu[:2].fill_(-1)
            if self.save_slot_ids_gpu is not None:
                self.save_slot_ids_gpu[:256].fill_(-1)
            self._run_prefill_varlen_forward(
                total_tokens=256,
                num_seqs=2,
                num_sample_rows=2,
                max_q_len=128,
                max_kv_len=128,
            )
            torch.cuda.synchronize(self.device)
            self._barrier()

        if self.nccl_group is not None:
            self.reduced_buf[:1].zero_()
            dist.all_reduce(self.reduced_buf[:1], group=self.nccl_group)
            torch.cuda.synchronize(self.device)
            self._barrier()

        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_graph_bucket]
        if not buckets or buckets[-1] != self.max_graph_bucket:
            buckets.append(self.max_graph_bucket)

        if self.expert_offload_layers > 0:
            for b in buckets:
                self.dec_token_ids_gpu[:b].zero_()
                self.dec_positions_gpu[:b].zero_()
                self.dec_rope_positions_gpu[:b].zero_()
                self.dec_req_slot_ids_gpu[:b].fill_(self.dummy_slot)
                self.dec_seq_lens_gpu[:b].zero_()
                self._run_decode_bucket_forward(b)
            if self.verify_buckets:
                width = self.num_spec_tokens + 1
                for b in self.verify_buckets:
                    rows = b * width
                    self.token_ids_gpu[:rows].zero_()
                    self.positions_gpu[:rows].copy_(
                        torch.arange(rows, dtype=torch.int32, device=self.device) % width
                    )
                    self.rope_positions_gpu[:rows].copy_(self.positions_gpu[:rows])
                    self.req_slot_ids_gpu[:rows].fill_(self.dummy_slot)
                    self.seq_lens_gpu[:b].fill_(width)
                    self.query_start_loc_gpu[: b + 1].copy_(
                        torch.arange(b + 1, dtype=torch.int32, device=self.device) * width
                    )
                    self.sample_rows_gpu[:rows].copy_(
                        torch.arange(rows, dtype=torch.int32, device=self.device)
                    )
                    self._run_prefill_varlen_forward(
                        total_tokens=rows,
                        num_seqs=b,
                        num_sample_rows=rows,
                        max_q_len=width,
                    )
            torch.cuda.synchronize(self.device)
            self._barrier()
            return

        graph_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=self.device)
        for b in buckets:
            self.dec_token_ids_gpu[:b].zero_()
            self.dec_positions_gpu[:b].zero_()
            self.dec_rope_positions_gpu[:b].zero_()
            self.dec_req_slot_ids_gpu[:b].fill_(self.dummy_slot)
            self.dec_seq_lens_gpu[:b].zero_()
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_decode_bucket_forward(b)
            capture_stream.synchronize()
            self._barrier()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_decode_bucket_forward(b)
            capture_stream.synchronize()
            self._barrier()
            self.decode_graphs[b] = g

        if self.verify_buckets and not self.runtime_config.disable_verify_graphs:
            width = self.num_spec_tokens + 1
            for b in self.verify_buckets:
                rows = b * width
                self.token_ids_gpu[:rows].zero_()
                self.positions_gpu[:rows].copy_(
                    torch.arange(rows, dtype=torch.int32, device=self.device) % width
                )
                self.rope_positions_gpu[:rows].copy_(self.positions_gpu[:rows])
                self.req_slot_ids_gpu[:rows].fill_(self.dummy_slot)
                self.seq_lens_gpu[:b].fill_(width)
                if self.restore_slot_ids_gpu is not None:
                    self.restore_slot_ids_gpu[:b].fill_(-1)
                if self.save_slot_ids_gpu is not None:
                    self.save_slot_ids_gpu[:rows].fill_(-1)
                qsl_b = self.verify_qsl_gpu[: b + 1]
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        self._run_prefill_varlen_forward(
                            total_tokens=rows,
                            num_seqs=b,
                            num_sample_rows=rows,
                            max_q_len=width,
                            qsl_gpu=qsl_b,
                            sample_all_rows_direct=True,
                            is_spec_verify=True,
                        )
                capture_stream.synchronize()
                self._barrier()

                vg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(vg, pool=graph_pool, stream=capture_stream):
                    self._run_prefill_varlen_forward(
                        total_tokens=rows,
                        num_seqs=b,
                        num_sample_rows=rows,
                        max_q_len=width,
                        qsl_gpu=qsl_b,
                        sample_all_rows_direct=True,
                        is_spec_verify=True,
                    )
                capture_stream.synchronize()
                self._barrier()
                self.verify_graphs[b] = vg

        if self.mtp_drafter is not None:
            self.mtp_drafter.capture_graphs(graph_pool, capture_stream)

        self._reset_runtime_states()
        torch.cuda.synchronize(self.device)
        self._barrier()

    def _copy_out_io_to_host(self, rows: int, parity: int) -> None:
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
        top_p_view = plan.top_p(count)
        top_k_view = plan.top_k(count)
        np.copyto(self._sample_temp_np[parity][:count], plan.temperatures(count))
        np.copyto(self._sample_top_p_np[parity][:count], top_p_view)
        np.copyto(self._sample_top_k_np[parity][:count], top_k_view)
        np.copyto(self._sample_seed_np[parity][:count], plan.rng_seeds(count).view(np.int64))
        no_truncation_hint = bool(np.all(top_k_view <= 0) and np.all(top_p_view >= 1.0))
        max_top_k_hint = (
            int(top_k_view.max())
            if (not no_truncation_hint and count > 0 and bool(np.all(top_k_view > 0)))
            else 0
        )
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
            max_top_k_hint=max_top_k_hint,
            no_truncation_hint=no_truncation_hint,
        )
        self.out_tokens_gpu[:count, 0].copy_(sampled)
        self.out_tokens_gpu[:count, 1].copy_(ru_toks)
        self.out_logprobs_gpu[:count, 0].copy_(sampled_lps.view(torch.int32))
        self.out_logprobs_gpu[:count, 1].copy_(ru_lps.view(torch.int32))

    def _apply_stochastic_verify_sampling(
        self,
        plan: StepPlanView,
        num_seqs: int,
        q_start_np: np.ndarray,
        total_tokens: int,
        parity: int,
    ) -> None:
        """Exact lossless stochastic MTP verification (`T > 0`, no penalties/constraints).

        Since `Qwen4MtpDrafter` drafts deterministically (`q(d) = 1`), independently sampling
        `Y_i ~ p_target(. | prefix, d_1..d_{i-1})` at each verify row and accepting while
        `Y_i == d_{i+1}` matches Leviathan/Chen rejection sampling identically without extra
        SHM fields (expanding `[num_seqs] -> [total_tokens]` with SplitMix64 per-row seeds).
        """
        temps_seq = plan.temperatures(num_seqs)
        top_p_seq = plan.top_p(num_seqs)
        top_k_seq = plan.top_k(num_seqs)
        seeds_seq = plan.rng_seeds(num_seqs)

        t_dst = self._sample_temp_np[parity]
        p_dst = self._sample_top_p_np[parity]
        k_dst = self._sample_top_k_np[parity]
        s_dst = self._sample_seed_np[parity]
        mask64 = 0xFFFF_FFFF_FFFF_FFFF
        for seq_idx in range(num_seqs):
            begin = int(q_start_np[seq_idx])
            end = int(q_start_np[seq_idx + 1])
            t_dst[begin:end] = temps_seq[seq_idx]
            p_dst[begin:end] = top_p_seq[seq_idx]
            k_dst[begin:end] = top_k_seq[seq_idx]
            base_seed = int(seeds_seq[seq_idx]) & mask64
            for rel in range(end - begin):
                if rel == 0:
                    z = base_seed
                else:
                    x = (base_seed + rel * 0x9E37_79B9_7F4A_7C15) & mask64
                    x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask64
                    x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & mask64
                    z = (x ^ (x >> 31)) & mask64
                s_dst[begin + rel] = z - (1 << 64) if z >= (1 << 63) else z

        no_truncation_hint = bool(np.all(top_k_seq <= 0) and np.all(top_p_seq >= 1.0))
        max_top_k_hint = (
            int(top_k_seq.max())
            if (not no_truncation_hint and num_seqs > 0 and bool(np.all(top_k_seq > 0)))
            else 0
        )
        self.sample_temp_gpu[:total_tokens].copy_(
            self.sample_temp_cpu[parity, :total_tokens], non_blocking=True
        )
        self.sample_top_p_gpu[:total_tokens].copy_(
            self.sample_top_p_cpu[parity, :total_tokens], non_blocking=True
        )
        self.sample_top_k_gpu[:total_tokens].copy_(
            self.sample_top_k_cpu[parity, :total_tokens], non_blocking=True
        )
        self.sample_seed_gpu[:total_tokens].copy_(
            self.sample_seed_cpu[parity, :total_tokens], non_blocking=True
        )
        sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
            self.logits_local_buf[:total_tokens],
            temperatures=self.sample_temp_gpu[:total_tokens],
            top_p=self.sample_top_p_gpu[:total_tokens],
            top_k=self.sample_top_k_gpu[:total_tokens],
            rng_seeds=self.sample_seed_gpu[:total_tokens],
            tp_group=self.nccl_group,
            world_size=self.world_size,
            vocab_size=self.config.vocab_size,
            return_top2=True,
            max_top_k_hint=max_top_k_hint,
            no_truncation_hint=no_truncation_hint,
        )
        self.out_tokens_gpu[:total_tokens, 0].copy_(sampled)
        self.out_tokens_gpu[:total_tokens, 1].copy_(ru_toks)
        self.out_logprobs_gpu[:total_tokens, 0].copy_(sampled_lps.view(torch.int32))
        self.out_logprobs_gpu[:total_tokens, 1].copy_(ru_lps.view(torch.int32))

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
                "received StepOpcode::EncodeMultimodal on a text-only Qwen4StepRunner"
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

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def launch(self, plan: StepPlanView, header: StepHeader) -> _LaunchedStep | None:
        num_seqs = header.num_seqs
        total_tokens = header.num_encoder_tokens
        num_sample = header.num_sample_rows
        if total_tokens == 0 or num_seqs == 0:
            return None
        parity = header.step_id & 1
        self._verify_padded_width[parity] = 0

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
        is_multimodal = (header.flags & STEP_FLAG_MULTIMODAL) != 0
        restored_seq_indices: frozenset[int] = frozenset()
        max_seq_len = int(seq_lens_np.max()) if num_seqs > 0 else 0
        active_pages = min(self.max_pages_per_seq, max(1, (max_seq_len + 15) // 16 + 1))
        use_active_pt_slice = active_pages * 2 < self.max_pages_per_seq
        pt_end = max_slot_end * self.max_pages_per_seq
        if use_active_pt_slice:
            np.copyto(
                self._page_table_np[parity][:max_slot_end, :active_pages],
                pt_np[:, :active_pages],
            )
        else:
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
            dec_rp = self._dec_rope_positions_np[parity]
            dec_rp[:num_seqs] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
            if bucket > num_seqs:
                dec_rp[num_seqs:bucket] = 0
            self.dec_rope_positions_gpu[:bucket].copy_(
                self.dec_rope_positions_cpu[parity, :bucket], non_blocking=True
            )
            if use_active_pt_slice:
                self.dec_io_gpu[: self._dec_pt_offset].copy_(
                    self.dec_io_cpu[parity, : self._dec_pt_offset], non_blocking=True
                )
                self.page_table_gpu[:max_slot_end, :active_pages].copy_(
                    self.page_table_cpu[parity][:max_slot_end, :active_pages],
                    non_blocking=True,
                )
            else:
                io_end = self._dec_pt_offset + pt_end
                self.dec_io_gpu[:io_end].copy_(
                    self.dec_io_cpu[parity, :io_end], non_blocking=True
                )

            if bucket in self.decode_graphs:
                self.decode_graphs[bucket].replay()
                used_decode_graph = True
            else:
                self._run_decode_bucket_forward(bucket)
                used_decode_graph = False
            if self.exec_auditor.enabled:
                self.exec_auditor.record_graph_step(
                    phase="decode",
                    num_tokens=num_seqs,
                    bucket=bucket,
                    used_graph=used_decode_graph,
                )
                dec_numel = bucket * self.config.hidden_size
                if self.communicator is None:
                    ar_cfg, ar_algo = "local_tp1", "local_tp1"
                else:
                    ar_cfg, ar_algo = self.communicator.describe_allreduce_audit(dec_numel)
                self.exec_auditor.record_collective(
                    op_name="all_reduce_decode",
                    algo_configured=ar_cfg,
                    algo_executed=ar_algo,
                    payload_bytes=dec_numel * 2,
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
            if use_active_pt_slice:
                self.page_table_gpu[:max_slot_end, :active_pages].copy_(
                    self.page_table_cpu[parity][:max_slot_end, :active_pages],
                    non_blocking=True,
                )
            else:
                self.page_table_gpu[:max_slot_end].copy_(
                    self.page_table_cpu[parity][:max_slot_end], non_blocking=True
                )
            q_lens = q_start_np[1:] - q_start_np[:-1]
            width = self.num_spec_tokens + 1
            is_uniform_verify = (
                total_tokens == num_seqs * width and bool(np.all(q_lens == width))
            )
            is_ragged_verify = (
                not is_uniform_verify
                and num_seqs > 0
                and total_tokens > 0
                and bool(np.all((q_lens >= 1) & (q_lens <= width)))
                and bool(np.all(pos_np[q_start_np[:-1]] > 0))
            )
            v_bucket = (
                next((b for b in self.verify_buckets if num_seqs <= b), 0)
                if (
                    header.is_dspark_verify != 0
                    and not self.runtime_config.sm120.enable_tree_gdn_wy
                    and self.verify_graphs
                    and num_seqs <= self.verify_buckets[-1]
                    and num_sample == total_tokens
                    and (is_uniform_verify or is_ragged_verify)
                    and (not is_sampling or self._certified_head is None)
                )
                else 0
            )
            if v_bucket in self.verify_graphs:
                rows = v_bucket * width
                if is_ragged_verify:
                    # Pack ragged `1 <= q_len <= width` sequences into the uniform
                    # `[v_bucket, width]` verify graph layout. Trailing pad positions use
                    # `pos=4` (`!= 0` so recurrent states do not reset, `4 % 4 == 0` so
                    # QSA Block-4 compression never writes to KV pages, `< 16` so dummy_slot
                    # page 0 is always in bounds) and `req_slot_id=dummy_slot`. Recurrent
                    # states are rolled back to `scratch_slot[num_accepted - 1]` after replay.
                    self._token_ids_np[:rows] = 0
                    self._positions_np[:rows] = 4
                    self._rope_positions_np[:rows] = 4
                    self._req_slot_ids_np[:rows] = self.dummy_slot
                    compact_dst = self._verify_compact_idx_np[parity]
                    out_cursor = 0
                    for seq_idx in range(num_seqs):
                        src_beg = int(q_start_np[seq_idx])
                        ql = int(q_lens[seq_idx])
                        dst_beg = seq_idx * width
                        src_end = src_beg + ql
                        dst_end = dst_beg + ql
                        self._token_ids_np[dst_beg:dst_end] = tok_np[src_beg:src_end]
                        self._positions_np[dst_beg:dst_end] = pos_np[src_beg:src_end]
                        self._rope_positions_np[dst_beg:dst_end] = np.maximum(
                            0,
                            pos_np[src_beg:src_end]
                            + self._slot_mrope_deltas_np[slot_np[src_beg:src_end]],
                        )
                        self._req_slot_ids_np[dst_beg:dst_end] = slot_np[src_beg:src_end]
                        for rel in range(ql):
                            compact_dst[out_cursor] = dst_beg + rel
                            out_cursor += 1
                    np.copyto(self._seq_lens_np[:num_seqs], seq_lens_np)
                    if v_bucket > num_seqs:
                        self._seq_lens_np[num_seqs:v_bucket] = width
                else:
                    np.copyto(self._token_ids_np[:total_tokens], tok_np)
                    np.copyto(self._positions_np[:total_tokens], pos_np)
                    self._rope_positions_np[:total_tokens] = np.maximum(
                        0, pos_np + self._slot_mrope_deltas_np[slot_np]
                    )
                    np.copyto(self._req_slot_ids_np[:total_tokens], slot_np)
                    np.copyto(self._seq_lens_np[:num_seqs], seq_lens_np)
                    if rows > total_tokens:
                        self._token_ids_np[total_tokens:rows] = 0
                        self._positions_np[total_tokens:rows] = (
                            np.arange(rows - total_tokens, dtype=np.int32) % width
                        )
                        self._rope_positions_np[total_tokens:rows] = self._positions_np[
                            total_tokens:rows
                        ]
                        self._req_slot_ids_np[total_tokens:rows] = self.dummy_slot
                        self._seq_lens_np[num_seqs:v_bucket] = width
                self.token_ids_gpu[:rows].copy_(self.token_ids_cpu[:rows], non_blocking=True)
                self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
                self.rope_positions_gpu[:rows].copy_(
                    self.rope_positions_cpu[:rows], non_blocking=True
                )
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
                    if num_seqs > self.spec_scratch_seq_capacity:
                        raise RuntimeError(
                            f"[Spec-Scratch-01] Speculative verify batch num_seqs={num_seqs} "
                            f"exceeds spec_scratch_seq_capacity={self.spec_scratch_seq_capacity} "
                            f"(XENGINE_MAX_SPEC_BATCH_SIZE={self.runtime_config.max_spec_batch_size}) "
                            "| scheduler/worker speculative capacity contract violated "
                            "| Fix: align --max-spec-batch-size with XENGINE_MAX_SPEC_BATCH_SIZE."
                        )
                    if width > self.spec_slots_per_seq + 1:
                        raise RuntimeError(
                            f"[Spec-Scratch-01] Speculative verify width={width} exceeds "
                            f"spec_slots_per_seq+1={self.spec_slots_per_seq + 1} "
                            "| per-sequence scratch pool overflow prevented "
                            "| Fix: align verify width with XENGINE_NUM_SPEC_TOKENS."
                        )
                    self._restore_slot_ids_np[parity][:v_bucket].fill(-1)
                    save_dest = self._save_slot_ids_np[parity][:rows]
                    save_dest.fill(-1)
                    for seq_idx in range(num_seqs):
                        begin = seq_idx * width
                        for rel in range(width - 1):
                            save_dest[begin + rel] = self._speculative_scratch_slot(
                                seq_idx, rel + 1
                            )
                    self.restore_slot_ids_gpu[:v_bucket].copy_(
                        self.restore_slot_ids_cpu[parity, :v_bucket], non_blocking=True
                    )
                    self.save_slot_ids_gpu[:rows].copy_(
                        self.save_slot_ids_cpu[parity, :rows], non_blocking=True
                    )
                self.verify_graphs[v_bucket].replay()
                if is_ragged_verify:
                    self._verify_compact_idx_gpu[:total_tokens].copy_(
                        self._verify_compact_idx_cpu[parity, :total_tokens], non_blocking=True
                    )
                    c_idx = self._verify_compact_idx_gpu[:total_tokens]
                    self.hyper_buf[:total_tokens].copy_(self.hyper_buf.index_select(0, c_idx))
                    if is_sampling and num_sample > 0:
                        self.logits_local_buf[:total_tokens].copy_(
                            self.logits_local_buf.index_select(0, c_idx)
                        )
                        self._apply_stochastic_verify_sampling(
                            plan, num_seqs, q_start_np, num_sample, parity
                        )
                    else:
                        self.out_tokens_gpu[:total_tokens].copy_(
                            self.out_tokens_gpu.index_select(0, c_idx)
                        )
                        self.out_logprobs_gpu[:total_tokens].copy_(
                            self.out_logprobs_gpu.index_select(0, c_idx)
                        )
                    self._verify_padded_width[parity] = width
                elif is_sampling and num_sample > 0:
                    self._apply_stochastic_verify_sampling(
                        plan, num_seqs, q_start_np, num_sample, parity
                    )
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="verify",
                        num_tokens=total_tokens,
                        bucket=v_bucket,
                        used_graph=True,
                    )
                    ver_numel = rows * self.config.hidden_size
                    if self.communicator is None:
                        ar_cfg, ar_algo = "local_tp1", "local_tp1"
                    else:
                        ar_cfg, ar_algo = self.communicator.describe_allreduce_audit(ver_numel)
                    self.exec_auditor.record_collective(
                        op_name="all_reduce_verify",
                        algo_configured=ar_cfg,
                        algo_executed=ar_algo,
                        payload_bytes=ver_numel * 2,
                        is_fallback=False,
                    )
                self._copy_out_io_to_host(num_sample, parity)
            else:
                np.copyto(self._token_ids_np[:total_tokens], tok_np)
                np.copyto(self._positions_np[:total_tokens], pos_np)
                # Clear stale multimodal slot state when a recycled slot starts a fresh text-only prompt.
                for s_i in range(num_seqs):
                    beg = int(q_start_np[s_i])
                    if int(pos_np[beg]) == 0:
                        s_slot = int(slot_np[beg])
                        if s_slot in self._slot_mm_fresh:
                            self._slot_mm_fresh.discard(s_slot)
                        elif not is_multimodal:
                            self._slot_mm_states.pop(s_slot, None)
                            self._slot_mrope_deltas_np[s_slot] = 0
                self._rope_positions_np[:total_tokens] = np.maximum(
                    0, pos_np + self._slot_mrope_deltas_np[slot_np]
                )
                np.copyto(self._req_slot_ids_np[:total_tokens], slot_np)
                np.copyto(self._seq_lens_np[:num_seqs], seq_lens_np)
                np.copyto(self._query_start_loc_np[: num_seqs + 1], q_start_np)
                self._query_start_loc_i64_np[: num_seqs + 1] = q_start_np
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
                self.rope_positions_gpu[:total_tokens].copy_(
                    self.rope_positions_cpu[:total_tokens], non_blocking=True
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
                self.query_start_loc_i64_gpu[: num_seqs + 1].copy_(
                    self.query_start_loc_i64_cpu[: num_seqs + 1], non_blocking=True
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
                has_any_save = False
                save_chunk_aligned = False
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
                        if num_seqs > self.spec_scratch_seq_capacity:
                            raise RuntimeError(
                                f"[Spec-Scratch-01] Speculative verify batch num_seqs={num_seqs} "
                                f"exceeds spec_scratch_seq_capacity={self.spec_scratch_seq_capacity} "
                                f"(XENGINE_MAX_SPEC_BATCH_SIZE={self.runtime_config.max_spec_batch_size}) "
                                "| scheduler/worker speculative capacity contract violated "
                                "| Fix: align --max-spec-batch-size with XENGINE_MAX_SPEC_BATCH_SIZE."
                            )
                        for seq_idx in range(num_seqs):
                            seq_rows = int(q_start_np[seq_idx + 1]) - int(q_start_np[seq_idx])
                            if not (1 <= seq_rows <= self.spec_slots_per_seq + 1):
                                raise RuntimeError(
                                    f"[Spec-Scratch-01] Eager verify seq_idx={seq_idx} has "
                                    f"rows={seq_rows} outside 1..={self.spec_slots_per_seq + 1} "
                                    "| per-sequence scratch slot isolation violation prevented "
                                    "| Fix: ensure draft rows match XENGINE_NUM_SPEC_TOKENS."
                                )
                        save_dest.fill(-1)
                        self._restore_slot_ids_np[parity][:num_seqs].fill(-1)
                        for seq_idx in range(num_seqs):
                            begin = int(q_start_np[seq_idx])
                            end = int(q_start_np[seq_idx + 1])
                            for row in range(begin, end - 1):
                                save_dest[row] = self._speculative_scratch_slot(
                                    seq_idx, row - begin + 1
                                )
                        has_any_save = True
                    elif self.num_recurrent_checkpoints > 0:
                        restore_np = plan.compressor_slot_ids(num_seqs)
                        np.copyto(self._restore_slot_ids_np[parity][:num_seqs], restore_np)
                        restored_seq_indices = frozenset(
                            int(i) for i in np.flatnonzero(restore_np >= 0)
                        )
                        save_np = plan.replay_mask(total_tokens).astype(np.int32)
                        save_dest[:] = np.where(save_np == 0xFF, -1, save_np)
                        save_positions = np.flatnonzero(save_dest >= 0)
                        has_any_save = bool(save_positions.size > 0)
                        if has_any_save:
                            seq_of_save = np.searchsorted(q_start_np, save_positions, side="right") - 1
                            rel_of_save = save_positions - q_start_np[seq_of_save]
                            save_chunk_aligned = bool(np.all((rel_of_save + 1) % 64 == 0))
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
                use_tree_wy = bool(
                    is_spec_verify and self.runtime_config.sm120.enable_tree_gdn_wy
                )
                self._pending_tree_commits.clear()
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
                    if self.communicator is None:
                        ar_cfg, ar_algo = "local_tp1", "local_tp1"
                    else:
                        ar_cfg, shm_algo = self.communicator.describe_allreduce_audit(step_numel)
                        ar_algo = shm_algo if used_shm else "nccl"
                    self.exec_auditor.record_collective(
                        op_name="all_reduce_prefill",
                        algo_configured=ar_cfg,
                        algo_executed=ar_algo,
                        payload_bytes=step_numel * 2,
                        is_fallback=not used_shm and self.communicator is not None,
                        fallback_reason="payload_exceeds_shm_cap" if ar_algo == "nccl" else "",
                    )
                self._run_prefill_varlen_forward(
                    total_tokens=total_tokens,
                    num_seqs=num_seqs,
                    num_sample_rows=num_sample,
                    max_q_len=max_q_len,
                    max_kv_len=max_seq_len,
                    is_spec_verify=is_spec_verify,
                    save_chunk_aligned=save_chunk_aligned,
                    has_save_slots=has_any_save,
                    use_tree_wy=use_tree_wy,
                    q_start_np=q_start_np,
                    slot_np=slot_np,
                    pos_np=pos_np,
                    is_multimodal=is_multimodal,
                    use_certified=not is_sampling,
                )
                if is_sampling and num_sample > 0:
                    if is_spec_verify:
                        self._apply_stochastic_verify_sampling(
                            plan, num_seqs, q_start_np, num_sample, parity
                        )
                    else:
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
        self, verified: list[VerifiedSequence], *, padded_width: int = 0
    ) -> list[tuple[VerifiedSequence, int]]:
        """Validate all verified sequences atomically and resolve `(seq, scratch_slot)` pairs."""
        if padded_width > 0 and padded_width > self.spec_slots_per_seq + 1:
            raise RuntimeError(
                f"[Spec-Scratch-01] Invalid padded_width={padded_width} "
                f"(max={self.spec_slots_per_seq + 1}) "
                "| per-sequence scratch pool overflow prevented "
                "| Fix: align verify padded width with XENGINE_NUM_SPEC_TOKENS."
            )
        plan: list[tuple[VerifiedSequence, int]] = []
        for sequence in verified:
            if not (0 <= sequence.req_slot < self.max_seqs):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Invalid rollback target req_slot={sequence.req_slot} "
                    f"(expected 0..<{self.max_seqs}) "
                    "| live recurrent slot corruption prevented "
                    "| Fix: ensure verified sequence req_slot is a valid live slot (< max_seqs)."
                )
            if not (0 <= sequence.batch_index < self.spec_scratch_seq_capacity):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Invalid speculative batch_index={sequence.batch_index} "
                    f"(capacity={self.spec_scratch_seq_capacity}) "
                    "| scheduler/worker speculative capacity contract violated "
                    "| Fix: align --max-spec-batch-size with XENGINE_MAX_SPEC_BATCH_SIZE."
                )
            num_rows = len(sequence.rows)
            num_drafts = num_rows - 1
            num_accepted = len(sequence.accepted_tokens)
            if not (1 <= num_rows <= self.spec_slots_per_seq + 1):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Verified seq batch_index={sequence.batch_index} has "
                    f"rows={num_rows} outside 1..={self.spec_slots_per_seq + 1} "
                    "| per-sequence scratch slot isolation violation prevented "
                    "| Fix: ensure draft length matches XENGINE_NUM_SPEC_TOKENS."
                )
            if not (1 <= num_accepted <= num_rows):
                raise RuntimeError(
                    f"[Spec-Scratch-01] Verified seq batch_index={sequence.batch_index} has "
                    f"accepted={num_accepted} outside 1..={num_rows} "
                    "| per-sequence scratch slot underflow/overflow prevented "
                    "| Fix: every verified sequence must accept 1..=len(rows) tokens."
                )
            if padded_width > 0:
                if num_accepted == padded_width:
                    continue
            elif num_drafts == 0 or num_accepted == num_rows:
                continue
            slot = self._speculative_scratch_slot(sequence.batch_index, num_accepted)
            plan.append((sequence, slot))
        return plan

    def _rollback_recurrent_states(
        self, verified: list[VerifiedSequence], *, padded_width: int = 0
    ) -> None:
        if self._pending_tree_commits:
            # Validate all rollback slots atomically BEFORE mutating any GDN/PLE/QSA state.
            rollback_plan = self._plan_speculative_rollbacks(verified, padded_width=0)
            first_batch = next(iter(self._pending_tree_commits.values()))
            num_seqs = int(first_batch["num_seqs"])
            n_nodes = int(first_batch["n_nodes"])
            accepted_paths = np.zeros((num_seqs, n_nodes), dtype=np.int32)
            commit_lengths = np.zeros((num_seqs,), dtype=np.int32)
            for sequence in verified:
                bi = sequence.batch_index
                if not (0 <= bi < self.spec_scratch_seq_capacity):
                    raise RuntimeError(
                        f"[Spec-Scratch-01] Tree commit batch_index={bi} out of range "
                        f"(capacity={self.spec_scratch_seq_capacity}) "
                        "| scheduler/worker speculative capacity contract violated "
                        "| Fix: align --max-spec-batch-size with XENGINE_MAX_SPEC_BATCH_SIZE."
                    )
                if 0 <= bi < num_seqs:
                    n_acc = min(len(sequence.accepted_tokens), n_nodes)
                    commit_lengths[bi] = n_acc
                    for k in range(n_acc):
                        accepted_paths[bi, k] = k
            for (layer_idx, gi), batch_commit in self._pending_tree_commits.items():
                linear_attn_tree_commit(
                    conv_state=self.conv_states[layer_idx, gi],
                    ssm_state=self.ssm_states[layer_idx, gi],
                    batch_commit=batch_commit,
                    accepted_paths=accepted_paths,
                    commit_lengths=commit_lengths,
                )
            self._pending_tree_commits.clear()
            for sequence, scratch_slot in rollback_plan:
                if self.cached_idx_k_tails is not None:
                    self.idx_k_tails[:, sequence.req_slot].copy_(
                        self.cached_idx_k_tails[:, scratch_slot]
                    )
                if self.cached_ple_tok_hist is not None and self.cached_ple_conv_state is not None:
                    self.ple_tok_hist[sequence.req_slot].copy_(
                        self.cached_ple_tok_hist[scratch_slot]
                    )
                    self.ple_conv_state[sequence.req_slot].copy_(
                        self.cached_ple_conv_state[scratch_slot]
                    )
            return

        if (
            self.cached_conv_states is None
            or self.cached_ssm_states is None
            or self.cached_idx_k_tails is None
        ):
            raise RuntimeError("speculative verification requires recurrent scratch states")
        # Validate all sequences atomically BEFORE mutating any live recurrent state.
        rollback_plan = self._plan_speculative_rollbacks(verified, padded_width=padded_width)
        for sequence, scratch_slot in rollback_plan:
            self.conv_states[:, :, sequence.req_slot].copy_(
                self.cached_conv_states[:, :, scratch_slot]
            )
            self.ssm_states[:, :, sequence.req_slot].copy_(
                self.cached_ssm_states[:, :, scratch_slot]
            )
            self.idx_k_tails[:, sequence.req_slot].copy_(
                self.cached_idx_k_tails[:, scratch_slot]
            )
            if self.cached_ple_tok_hist is not None and self.cached_ple_conv_state is not None:
                self.ple_tok_hist[sequence.req_slot].copy_(
                    self.cached_ple_tok_hist[scratch_slot]
                )
                self.ple_conv_state[sequence.req_slot].copy_(
                    self.cached_ple_conv_state[scratch_slot]
                )

    def _speculative_results(self, step: _LaunchedStep) -> list[SeqResult]:
        sampled = self.out_io_cpu[step.parity, :, : step.num_sample].numpy()
        verified = verify_batch(
            predictions=sampled[0, :, 0],
            logprob_bits=sampled[1, :, 0],
            token_ids=step.token_ids_np,
            sample_rows=step.sample_rows_np,
            query_start_loc=step.query_start_np,
            req_slot_ids=step.slot_np,
        )
        self._rollback_recurrent_states(
            verified, padded_width=self._verify_padded_width[step.parity]
        )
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
        return seq_results(verified, drafts) if self.rank == 0 else []

    def finish(self, step: _LaunchedStep | None) -> tuple[list[SeqResult], int]:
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
        if self.communicator is not None:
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
            "qwen4_qsa_attention",
            "block4_top512_qsa",
            "block4_top512_qsa",
            phase="decode",
            is_fallback=False,
            fallback_reason="",
        )
        self.exec_auditor.set_captured_buckets(sorted(self.decode_graphs.keys()))

    def recapture_graphs(self) -> list[str]:
        """Drop and recapture CUDA Graphs in place without reloading model weights."""
        import gc

        torch.cuda.synchronize(self.device)
        self._barrier()
        self.decode_graphs.clear()
        self.verify_graphs.clear()
        if self.mtp_drafter is not None:
            self.mtp_drafter.mtp_graphs.clear()
            if hasattr(self.mtp_drafter, "mtp_tail_graph"):
                self.mtp_drafter.mtp_tail_graph = None
        gc.collect()
        torch.cuda.empty_cache()
        self._warmup_and_capture_decode_graphs(skip_prefill_warmup=True)
        stages: list[str] = []
        if self.decode_graphs:
            stages.append("decode")
        if self.verify_graphs:
            stages.append("verify")
        if self.mtp_drafter is not None and self.mtp_drafter.mtp_graphs:
            stages.append("mtp")
        return stages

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
        self.argmax_channel.close(abort=abort)
        if self.communicator is not None:
            self.communicator.close(abort=abort)
        self.nccl_group = None
        if not abort and dist.is_initialized():
            dist.destroy_process_group()
