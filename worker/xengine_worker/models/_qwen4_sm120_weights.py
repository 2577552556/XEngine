# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SM120 Qwen4-35B-A3B config, weight containers, safetensors reader, and layer loaders."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import torch
from safetensors import safe_open

from evokernels.sm120.qwen35_ops import (
    build_b12x_nvfp4_weight_views,
    get_qwen35_cuda_ext,
)
from xengine_worker.models._qwen4_common import has_nvfp4_experts
from xengine_worker.models._qwen4_mxfp8 import decode_mxfp8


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
        """Write single-GPU certified Top-1 `(vals, ids)` and clear runner-up slot 1."""
        del local_top2_vals, local_top2_ids, vocab_per_rank
        out_tokens[:, 0].copy_(local_ids)
        out_tokens[:, 1].fill_(-1)
        out_logprob_bits[:, 0].copy_(local_vals.float().view(torch.int32))
        out_logprob_bits[:, 1].zero_()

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
