# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Ascend Qwen4-35B-A3B config, weight containers, safetensors reader, and MoE weight loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
import torch

from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    cast_weight_nz,
    pack_qwen4_prequant_w8a8_nz,
    quant_pack_qwen4_w8a8_nz,
)


def _pad_rows_align(t: torch.Tensor, align: int = 32) -> torch.Tensor:
    """Zero-pad row dimension to a multiple of `align` for 16/32-aligned Cube FRACTAL_NZ matmuls."""
    rem = int(t.shape[0]) % align
    if rem == 0:
        return t
    pad = torch.zeros((align - rem, int(t.shape[1])), dtype=t.dtype, device=t.device)
    return torch.cat([t, pad], dim=0).contiguous()


@dataclass(frozen=True)
class _Qwen4AscendConfig:
    hidden_size: int
    hc_count: int
    hc_lowrank: int
    num_hidden_layers: int
    vocab_size: int
    rms_norm_eps: float
    eos_token_id: int
    max_position_embeddings: int
    layer_types: tuple[str, ...]
    ple_layer_idx: int
    ple_embed_dim: int
    ple_conv_kernel_size: int
    split_ngram_parts: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str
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
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    mtp_num_hidden_layers: int

    @property
    def hc_hidden(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> _Qwen4AscendConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        num_layers = int(tc.get("num_hidden_layers", 40))
        default_types = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)
        ]
        layer_types = tuple(str(x) for x in tc.get("layer_types", default_types))
        ple_ids = tc.get("ple_layer_ids") or [2]
        ple_idx = int(ple_ids[0]) - 1 if ple_ids else -1
        eos_raw = tc.get("eos_token_id", raw.get("eos_token_id", 248044))
        eos_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)
        rope_params = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
        prf = float(
            rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
        )
        return cls(
            hidden_size=int(tc.get("hidden_size", 2048)),
            hc_count=int(tc.get("hc_count", 4)),
            hc_lowrank=int(tc.get("hc_lowrank", 256)),
            num_hidden_layers=num_layers,
            vocab_size=int(tc.get("vocab_size", 248320)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            eos_token_id=eos_id,
            max_position_embeddings=int(tc.get("max_position_embeddings", 262144)),
            layer_types=layer_types,
            ple_layer_idx=ple_idx,
            ple_embed_dim=int(tc.get("ple_embed_dim", 2048)),
            ple_conv_kernel_size=int(tc.get("ple_conv_kernel_size", 4)),
            split_ngram_parts=int(tc.get("split_ngram_parts", 128)),
            linear_num_key_heads=int(tc.get("linear_num_key_heads", 16)),
            linear_key_head_dim=int(tc.get("linear_key_head_dim", 128)),
            linear_num_value_heads=int(tc.get("linear_num_value_heads", 32)),
            linear_value_head_dim=int(tc.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(tc.get("linear_conv_kernel_dim", 4)),
            output_gate_type=str(tc.get("output_gate_type", "sigmoid")).lower(),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 2)),
            head_dim=int(tc.get("head_dim", 256)),
            rope_theta=rope_theta,
            partial_rotary_factor=prf,
            indexer_n_heads=int(tc.get("indexer_n_heads", 4)),
            indexer_kv_heads=int(tc.get("indexer_kv_heads", 1)),
            indexer_head_dim=int(tc.get("indexer_head_dim", 128)),
            indexer_budget=int(tc.get("indexer_budget", 2048)),
            indexer_compress_ratio=int(tc.get("indexer_compress_ratio", 4)),
            num_experts=int(tc.get("num_experts", 256)),
            num_experts_per_tok=int(tc.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tc.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(
                tc.get("shared_expert_intermediate_size", 512)
            ),
            mtp_num_hidden_layers=int(tc.get("mtp_num_hidden_layers", 1)),
        )


class _SafetensorReader:
    """Lazy multi-shard or single-file safetensors tensor reader."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._handles: dict[str, Any] = {}
        idx_path: Path | None = None
        for candidate in (
            "model.safetensors.index.json",
            "quant_model_weights.safetensors.index.json",
        ):
            p = model_dir / candidate
            if p.is_file():
                idx_path = p
                break
        if idx_path is not None:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = dict(raw["weight_map"])
        else:
            single = model_dir / "model.safetensors"
            if single.is_file():
                with safe_open(str(single), framework="pt", device="cpu") as f:
                    self.weight_map = {k: "model.safetensors" for k in f.keys()}
            else:
                shards = sorted(model_dir.glob("*.safetensors"))
                if not shards:
                    raise FileNotFoundError(
                        "Neither model.safetensors.index.json, "
                        "quant_model_weights.safetensors.index.json, "
                        f"nor *.safetensors found in {model_dir}"
                    )
                wmap: dict[str, str] = {}
                for shard in shards:
                    with safe_open(str(shard), framework="pt", device="cpu") as f:
                        for k in f.keys():
                            wmap[k] = shard.name
                self.weight_map = wmap

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def _open(self, fname: str) -> Any:
        h = self._handles.get(fname)
        if h is None:
            h = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
            self._handles[fname] = h
        return h

    def get_cpu(self, key: str) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_tensor(key)

    def get_slice(self, key: str) -> Any:
        return self._open(self.weight_map[key]).get_slice(key)

    def get(
        self, key: str, device: torch.device, *, dtype: torch.dtype | None = torch.bfloat16
    ) -> torch.Tensor:
        t = self.get_cpu(key)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t.to(device=device, non_blocking=False).contiguous()

    def close(self) -> None:
        self._handles.clear()


@dataclass
class _HcWeights:
    norm_w: torch.Tensor
    w_down_t: torch.Tensor
    w_up_t: torch.Tensor
    has_inject: bool


@dataclass
class _PleWeights:
    ngram_shard: torch.Tensor
    row_start: int
    row_end: int
    layer_mult: torch.Tensor
    vocab_sizes: torch.Tensor
    offsets: torch.Tensor
    w_kv_t: torch.Tensor
    norm_key_w: torch.Tensor
    norm_query_w: torch.Tensor
    norm_conv_w: torch.Tensor
    conv_w: torch.Tensor


@dataclass
class _GdnWeights:
    gdn_idx: int
    w_qkvzba_t: torch.Tensor
    conv_w: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    norm_w: torch.Tensor
    w_out_t: torch.Tensor


@dataclass
class _QsaWeights:
    qsa_idx: int
    w_qkv_idx_t: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    idx_q_norm_w: torch.Tensor
    idx_k_norm_w: torch.Tensor
    w_o_t: torch.Tensor


@dataclass
class _MoeWeights:
    w_router_shared_t: torch.Tensor
    w_shared_down_t: torch.Tensor
    w_experts_gu_t: torch.Tensor | None
    w_experts_down_t: torch.Tensor | None
    w13_nz: torch.Tensor | None = None
    w13_sc: torch.Tensor | None = None
    w2_nz: torch.Tensor | None = None
    w2_sc: torch.Tensor | None = None
    w13_gmm_i8: torch.Tensor | None = None
    w13_gmm_sc_bf16: torch.Tensor | None = None
    w2_gmm_i8: torch.Tensor | None = None
    w2_gmm_sc_bf16: torch.Tensor | None = None


@dataclass
class _Qwen4LayerWeights:
    layer_idx: int
    is_qsa: bool
    attn_hc: _HcWeights
    mlp_hc: _HcWeights
    gdn: _GdnWeights | None
    qsa: _QsaWeights | None
    moe: _MoeWeights


@dataclass
class _Qwen4AscendLaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_speculative: bool
    tok_np: np.ndarray | None
    pos_np: np.ndarray | None
    slot_np: np.ndarray | None
    q_start_np: np.ndarray | None
    sample_rows_np: np.ndarray | None
    pt_np: np.ndarray | None
    restored_seq_indices: frozenset[int] = frozenset()
    fused_verify_mtp_num_seqs: int = 0
    fused_verify_mtp_k: int = 0
    fused_verify_is_prefill: bool = False
    fused_seq_slots_np: np.ndarray | None = None
    launch_ns: int = 0
    packed_d2h_len: int = 0


@dataclass
class _ApcStepPlan:
    ckpt_dst_i64: torch.Tensor
    ple_tok_fast: bool
    ple_tok_src_i64: torch.Tensor | None
    ple_conv_fast: bool
    ple_conv_src_i64: torch.Tensor | None
    gdn_conv_fast: bool
    gdn_conv_src_i64: torch.Tensor | None
    gdn_conv_end_rows_i32: torch.Tensor | None
    ckpt_dst_i32: torch.Tensor | None
    seq_entries: list[tuple[int, int, int, int, list[int], list[int]]]
    gdn_segments: list[tuple[int, int, list[tuple[int, int, int, torch.Tensor]]]]
    gdn_chunk_plans: list[list[tuple[str, int, int, int, int, int, torch.Tensor | None]]] | None = None
    gdn_all_wy: bool = False



def load_qwen4_ascend_moe_weights(self: Any, prefix: str) -> _MoeWeights:
    rd = self._reader
    dev = self.device
    nz = self.use_nz_weights
    nz_i8 = bool(getattr(self, "use_nz_int8_weights", nz))
    r = self.rank
    sh_lo = r * self.sh_inter_local
    sh_hi = sh_lo + self.sh_inter_local

    w_gate = rd.get_cpu(f"{prefix}gate.weight").to(torch.bfloat16)
    w_sgate = rd.get_cpu(f"{prefix}shared_expert_gate.weight").to(torch.bfloat16)
    w_sh_g = rd.get_cpu(f"{prefix}shared_expert.gate_proj.weight")[sh_lo:sh_hi].to(
        torch.bfloat16
    )
    w_sh_u = rd.get_cpu(f"{prefix}shared_expert.up_proj.weight")[sh_lo:sh_hi].to(
        torch.bfloat16
    )
    w_rs = _pad_rows_align(
        torch.cat([w_gate, w_sgate, w_sh_g, w_sh_u], dim=0), 32
    ).to(dev).contiguous()
    w_router_shared_t = cast_weight_nz(w_rs, enable=nz).t()

    w_sh_dn = (
        rd.get_cpu(f"{prefix}shared_expert.down_proj.weight")[:, sh_lo:sh_hi]
        .to(torch.bfloat16)
        .to(dev)
        .contiguous()
    )
    w_shared_down_t = cast_weight_nz(w_sh_dn.transpose(0, 1).contiguous(), enable=nz)

    fused_gu_key = f"{prefix}experts.gate_up_proj"
    fused_dn_key = f"{prefix}experts.down_proj"
    prequant_w8a8 = not rd.has(fused_gu_key) and rd.has(
        f"{prefix}experts.{self.e_lo}.gate_proj.weight_scale"
    )
    gu_slice: torch.Tensor | None = None
    dn_slice: torch.Tensor | None = None
    gu_i8: torch.Tensor | None = None
    dn_i8: torch.Tensor | None = None
    gu_sc: torch.Tensor | None = None
    dn_sc: torch.Tensor | None = None

    if prequant_w8a8:
        gu_i8_list: list[torch.Tensor] = []
        dn_i8_list: list[torch.Tensor] = []
        gu_sc_list: list[torch.Tensor] = []
        dn_sc_list: list[torch.Tensor] = []
        has_nonzero_offset = False
        gu_off_list: list[torch.Tensor] = []
        dn_off_list: list[torch.Tensor] = []
        for e in range(self.e_lo, self.e_hi):
            eg_p = f"{prefix}experts.{e}.gate_proj"
            eu_p = f"{prefix}experts.{e}.up_proj"
            ed_p = f"{prefix}experts.{e}.down_proj"
            eg = rd.get_cpu(f"{eg_p}.weight").to(torch.int8)
            eu = rd.get_cpu(f"{eu_p}.weight").to(torch.int8)
            ed = rd.get_cpu(f"{ed_p}.weight").to(torch.int8)
            eg_s = rd.get_cpu(f"{eg_p}.weight_scale").to(torch.float32).reshape(-1)
            eu_s = rd.get_cpu(f"{eu_p}.weight_scale").to(torch.float32).reshape(-1)
            ed_s = rd.get_cpu(f"{ed_p}.weight_scale").to(torch.float32).reshape(-1)
            gu_i8_list.append(torch.cat([eg, eu], dim=0))
            dn_i8_list.append(ed)
            gu_sc_list.append(torch.cat([eg_s, eu_s], dim=0))
            dn_sc_list.append(ed_s)
            if rd.has(f"{eg_p}.weight_offset"):
                eg_o = rd.get_cpu(f"{eg_p}.weight_offset").to(torch.float32).reshape(-1)
                eu_o = rd.get_cpu(f"{eu_p}.weight_offset").to(torch.float32).reshape(-1)
                ed_o = rd.get_cpu(f"{ed_p}.weight_offset").to(torch.float32).reshape(-1)
                if (
                    bool(np.any(eg_o.numpy() != 0.0))
                    or bool(np.any(eu_o.numpy() != 0.0))
                    or bool(np.any(ed_o.numpy() != 0.0))
                ):
                    has_nonzero_offset = True
                gu_off_list.append(torch.cat([eg_o, eu_o], dim=0))
                dn_off_list.append(ed_o)
        gu_i8 = torch.stack(gu_i8_list, dim=0)
        dn_i8 = torch.stack(dn_i8_list, dim=0)
        gu_sc = torch.stack(gu_sc_list, dim=0)
        dn_sc = torch.stack(dn_sc_list, dim=0)
        if has_nonzero_offset:
            gu_off = torch.stack(gu_off_list, dim=0).unsqueeze(-1)
            dn_off = torch.stack(dn_off_list, dim=0).unsqueeze(-1)
            gu_slice = ((gu_i8.to(torch.float32) - gu_off) * gu_sc.unsqueeze(-1)).to(
                torch.bfloat16
            )
            dn_slice = ((dn_i8.to(torch.float32) - dn_off) * dn_sc.unsqueeze(-1)).to(
                torch.bfloat16
            )
            prequant_w8a8 = False
    elif rd.has(fused_gu_key):
        gu_slice = rd.get_slice(fused_gu_key)[self.e_lo : self.e_hi].to(torch.bfloat16)
        dn_slice = rd.get_slice(fused_dn_key)[self.e_lo : self.e_hi].to(torch.bfloat16)
    else:
        gu_list: list[torch.Tensor] = []
        dn_list: list[torch.Tensor] = []
        for e in range(self.e_lo, self.e_hi):
            eg = rd.get_cpu(f"{prefix}experts.{e}.gate_proj.weight").to(torch.bfloat16)
            eu = rd.get_cpu(f"{prefix}experts.{e}.up_proj.weight").to(torch.bfloat16)
            ed = rd.get_cpu(f"{prefix}experts.{e}.down_proj.weight").to(torch.bfloat16)
            gu_list.append(torch.cat([eg, eu], dim=0))
            dn_list.append(ed)
        gu_slice = torch.stack(gu_list, dim=0)
        dn_slice = torch.stack(dn_list, dim=0)

    if self.use_mix_w8a8_moe:
        if prequant_w8a8:
            assert (
                gu_i8 is not None
                and dn_i8 is not None
                and gu_sc is not None
                and dn_sc is not None
            )
            if self.use_hybrid_w8a8_gmm_prefill:
                w13_nz, w13_sc, w13_gmm_i8, w13_gmm_sc_bf16 = pack_qwen4_prequant_w8a8_nz(
                    gu_i8.to(dev), gu_sc.to(dev), return_gmm=True, use_nz=nz_i8
                )
                w2_nz, w2_sc, w2_gmm_i8, w2_gmm_sc_bf16 = pack_qwen4_prequant_w8a8_nz(
                    dn_i8.to(dev), dn_sc.to(dev), return_gmm=True, use_nz=nz_i8
                )
            else:
                w13_nz, w13_sc = pack_qwen4_prequant_w8a8_nz(gu_i8.to(dev), gu_sc.to(dev))
                w2_nz, w2_sc = pack_qwen4_prequant_w8a8_nz(dn_i8.to(dev), dn_sc.to(dev))
                w13_gmm_i8 = None
                w13_gmm_sc_bf16 = None
                w2_gmm_i8 = None
                w2_gmm_sc_bf16 = None
        else:
            assert gu_slice is not None and dn_slice is not None
            if self.use_hybrid_w8a8_gmm_prefill:
                w13_nz, w13_sc, w13_gmm_i8, w13_gmm_sc_bf16 = quant_pack_qwen4_w8a8_nz(
                    gu_slice.to(dev), return_gmm=True, use_nz=nz_i8
                )
                w2_nz, w2_sc, w2_gmm_i8, w2_gmm_sc_bf16 = quant_pack_qwen4_w8a8_nz(
                    dn_slice.to(dev), return_gmm=True, use_nz=nz_i8
                )
            else:
                w13_nz, w13_sc = quant_pack_qwen4_w8a8_nz(gu_slice.to(dev))
                w2_nz, w2_sc = quant_pack_qwen4_w8a8_nz(dn_slice.to(dev))
                w13_gmm_i8 = None
                w13_gmm_sc_bf16 = None
                w2_gmm_i8 = None
                w2_gmm_sc_bf16 = None
        return _MoeWeights(
            w_router_shared_t=w_router_shared_t,
            w_shared_down_t=w_shared_down_t,
            w_experts_gu_t=None,
            w_experts_down_t=None,
            w13_nz=w13_nz,
            w13_sc=w13_sc,
            w2_nz=w2_nz,
            w2_sc=w2_sc,
            w13_gmm_i8=w13_gmm_i8,
            w13_gmm_sc_bf16=w13_gmm_sc_bf16,
            w2_gmm_i8=w2_gmm_i8,
            w2_gmm_sc_bf16=w2_gmm_sc_bf16,
        )

    if self.use_w8a8_gmm_moe:
        if prequant_w8a8:
            assert (
                gu_i8 is not None
                and dn_i8 is not None
                and gu_sc is not None
                and dn_sc is not None
            )
            w13_sc, w13_gmm_i8, w13_gmm_sc_bf16 = pack_qwen4_prequant_w8a8_nz(
                gu_i8.to(dev), gu_sc.to(dev), gmm_only=True, use_nz=nz_i8
            )
            w2_sc, w2_gmm_i8, w2_gmm_sc_bf16 = pack_qwen4_prequant_w8a8_nz(
                dn_i8.to(dev), dn_sc.to(dev), gmm_only=True, use_nz=nz_i8
            )
        else:
            assert gu_slice is not None and dn_slice is not None
            w13_sc, w13_gmm_i8, w13_gmm_sc_bf16 = quant_pack_qwen4_w8a8_nz(
                gu_slice.to(dev), gmm_only=True, use_nz=nz_i8
            )
            w2_sc, w2_gmm_i8, w2_gmm_sc_bf16 = quant_pack_qwen4_w8a8_nz(
                dn_slice.to(dev), gmm_only=True, use_nz=nz_i8
            )
        return _MoeWeights(
            w_router_shared_t=w_router_shared_t,
            w_shared_down_t=w_shared_down_t,
            w_experts_gu_t=None,
            w_experts_down_t=None,
            w13_sc=w13_sc,
            w2_sc=w2_sc,
            w13_gmm_i8=w13_gmm_i8,
            w13_gmm_sc_bf16=w13_gmm_sc_bf16,
            w2_gmm_i8=w2_gmm_i8,
            w2_gmm_sc_bf16=w2_gmm_sc_bf16,
        )

    if prequant_w8a8:
        assert (
            gu_i8 is not None
            and dn_i8 is not None
            and gu_sc is not None
            and dn_sc is not None
        )
        gu_slice = (gu_i8.to(torch.float32) * gu_sc.unsqueeze(-1)).to(torch.bfloat16)
        dn_slice = (dn_i8.to(torch.float32) * dn_sc.unsqueeze(-1)).to(torch.bfloat16)
    assert gu_slice is not None and dn_slice is not None
    w_experts_gu_t = cast_weight_nz(
        gu_slice.transpose(1, 2).contiguous().to(dev), enable=nz
    )
    w_experts_down_t = cast_weight_nz(
        dn_slice.transpose(1, 2).contiguous().to(dev), enable=nz
    )
    return _MoeWeights(
        w_router_shared_t=w_router_shared_t,
        w_shared_down_t=w_shared_down_t,
        w_experts_gu_t=w_experts_gu_t,
        w_experts_down_t=w_experts_down_t,
    )
