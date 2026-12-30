# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Ascend DeepSeek-V4.1-Flash weight containers, synthetic init, and safetensors loader."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from xengine_worker.ascend_config import resolve_w8a8_attn_enabled
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.models._deepseek_v41_common import _build_engram_tables
from xengine_worker.models import _deepseek_v41_modelslim as slim
from xengine_worker.models._fp8_scale_utils import (
    dequant_fp8_float_tensors as _dequant_fp8_float_tensors,
    slice_fp8_scale_safetensor as _slice_fp8_scale_safetensor,
)

@dataclass
class _AscendCompressorWeights:
    compress_ratio: int
    comp_idx: int
    norm_weight: torch.Tensor
    wkv_weight: torch.Tensor
    wgate_weight: torch.Tensor | None
    wboth_bf16_t: torch.Tensor | None = None


@dataclass
class _AscendIndexerWeights:
    owns_k: bool
    kv_src_idx: int
    compress_ratio: int
    is_candidate_source: bool
    uses_candidates: bool
    wq_b_bf16: torch.Tensor
    weights_proj_bf16: torch.Tensor
    wk_bf16: torch.Tensor | None
    k_norm_weight: torch.Tensor | None
    wq_b_mxfp8: torch.Tensor | None = None
    wq_b_mxfp8_sf: torch.Tensor | None = None


@dataclass
class _AscendEngramWeights:
    layer_hash_idx: int
    vocab_start_idx: int
    vocab_end_idx: int
    embed_weight_u8: torch.Tensor
    embed_scale_u8: torch.Tensor
    qk_prod_f32: torch.Tensor
    wkv_bf16: torch.Tensor
    code_is_int8: bool = False
    rotation: torch.Tensor | None = None


@dataclass
class _AscendLayerWeights:
    layer_id: int
    arena_swa_layer_idx: int
    compress_ratio: int
    kv_src_idx: int
    attn_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    hc_attn_fn_f32: torch.Tensor
    hc_attn_base_f32: torch.Tensor
    hc_attn_scale_f32: torch.Tensor
    hc_ffn_fn_f32: torch.Tensor
    hc_ffn_base_f32: torch.Tensor
    hc_ffn_scale_f32: torch.Tensor
    attn_sink_f32: torch.Tensor
    wq_a_bf16: torch.Tensor
    q_norm_weight: torch.Tensor
    wq_b_bf16: torch.Tensor
    wkv_bf16: torch.Tensor
    kv_norm_weight: torch.Tensor
    wo_a_bf16: torch.Tensor
    wo_b_bf16: torch.Tensor
    gate_weight_f32: torch.Tensor
    gate_bias_f32: torch.Tensor
    shared_w13_bf16: torch.Tensor
    shared_w2_bf16: torch.Tensor
    experts_w13_bf16: torch.Tensor | None
    experts_w2_bf16: torch.Tensor | None
    experts_w13_packed: torch.Tensor | None
    experts_w13_scale: torch.Tensor | None
    experts_w2_packed: torch.Tensor | None
    experts_w2_scale: torch.Tensor | None
    top_k: int
    experts_w13_i8: torch.Tensor | None = None
    experts_w13_i8_scale: torch.Tensor | None = None
    experts_w13_i8_scale_f32: torch.Tensor | None = None
    experts_w13_i8_offset: torch.Tensor | None = None
    experts_w2_i8: torch.Tensor | None = None
    experts_w2_i8_scale: torch.Tensor | None = None
    experts_w2_i8_offset: torch.Tensor | None = None
    experts_w13_mxfp4_nz: torch.Tensor | None = None
    experts_w13_mxfp4_sf: torch.Tensor | None = None
    experts_w2_mxfp4_nz: torch.Tensor | None = None
    experts_w2_mxfp4_sf: torch.Tensor | None = None
    mega_moe_w13_list: list[torch.Tensor] | None = None
    mega_moe_w2_list: list[torch.Tensor] | None = None
    mega_moe_w13_sc_i64_list: list[torch.Tensor] | None = None
    mega_moe_w2_sc_i64_list: list[torch.Tensor] | None = None
    mega_moe_b13_list: list[torch.Tensor] | None = None
    mega_moe_b2_list: list[torch.Tensor] | None = None
    cube_moe_w13_nz: torch.Tensor | None = None
    cube_moe_w2_nz: torch.Tensor | None = None
    cube_moe_w13_sc_f32: torch.Tensor | None = None
    cube_moe_w2_sc_f32: torch.Tensor | None = None
    shared_w13_i8: torch.Tensor | None = None
    shared_w13_i8_scale: torch.Tensor | None = None
    shared_w2_i8: torch.Tensor | None = None
    shared_w2_i8_scale: torch.Tensor | None = None
    compressor: _AscendCompressorWeights | None = None
    indexer: _AscendIndexerWeights | None = None
    engram: _AscendEngramWeights | None = None
    wq_kv_t_bf16: torch.Tensor | None = None
    wq_kv_i8: torch.Tensor | None = None
    wq_kv_i8_scale: torch.Tensor | None = None
    wq_kv_mxfp8: torch.Tensor | None = None
    wq_kv_mxfp8_sf: torch.Tensor | None = None
    wq_b_i8: torch.Tensor | None = None
    wq_b_i8_scale: torch.Tensor | None = None
    wq_b_mxfp8: torch.Tensor | None = None
    wq_b_mxfp8_sf: torch.Tensor | None = None
    wo_a_i8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    wo_a_mxfp8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    wo_b_mxfp8: torch.Tensor | None = None
    wo_b_mxfp8_sf: torch.Tensor | None = None
    wo_a_nz_groups: tuple[torch.Tensor, ...] | None = None
    hc_attn_fn_kn_nd: torch.Tensor | None = None
    hc_ffn_fn_kn_nd: torch.Tensor | None = None
    gate_bias_vl_f32: torch.Tensor | None = None
    shared_w13_sp_bf16: torch.Tensor | None = None
    shared_w2_sp_bf16: torch.Tensor | None = None


@dataclass(frozen=True)
class _AscendSpecVerifyContext:
    num_sample: int
    sample_rows_np: np.ndarray
    slot_np: np.ndarray
    tok_np: np.ndarray
    pos_np: np.ndarray
    q_start_np: np.ndarray
    pt_np: np.ndarray
    main_x_out: torch.Tensor | None


@dataclass(frozen=True)
class _AscendLaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    dp_out_indices: list[tuple[int, int]] | None = None
    spec_ctx: _AscendSpecVerifyContext | None = None
    obs_key: str = ""



def init_deepseek_v41_ascend_synthetic_weights(self: Any) -> None:
    """Explicit synthetic BF16/MXFP4 weight initialization for architecture benchmarking."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026 + self.rank)
    nz = self.ascend_cfg.use_nz_weights and not self.ascend_cfg.no_aclnn

    def _randn_bf16(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(
            dtype=torch.bfloat16, device=self.device
        )

    self.embed_weight = _randn_bf16((self.vocab_size, self.hidden_size))
    self.final_norm_weight = torch.ones(
        self.hidden_size, dtype=torch.bfloat16, device=self.device
    )
    _lm_nd = _randn_bf16((self.vocab_per_rank, self.hidden_size))
    self.lm_head_weight = ascend_ops.cast_weight_nz(_lm_nd, enable=nz)
    self.dspark_lm_head_i8: torch.Tensor | None = None
    self.dspark_lm_head_i8_scale: torch.Tensor | None = None
    self.dspark_lm_head_mxfp8: torch.Tensor | None = None
    self.dspark_lm_head_mxfp8_sf: torch.Tensor | None = None
    if (
        self.dspark_enabled
        and self._mxfp8_dense_enabled
        and (self.hidden_size % 64) == 0
        and (self.vocab_per_rank % 32) == 0
    ):
        (
            self.dspark_lm_head_mxfp8,
            self.dspark_lm_head_mxfp8_sf,
        ) = ascend_ops.pack_mxfp8_dense_weight(_lm_nd)
    del _lm_nd

    # Keep MXFP4 packed experts in HBM so 40 layers fit easily in 64 GiB per die even at world_size=1
    self.layers: list[_AscendLayerWeights] = []
    o_lora_local = self.o_lora_rank
    local_q_dim = self.local_heads * self.head_dim
    shared_inter = max(self.inter_per_rank, 128)
    for lid in range(self.num_layers):
        hc_base = torch.zeros(24, dtype=torch.float32, device=self.device)
        hc_base[8:24] = torch.eye(4, dtype=torch.float32, device=self.device).reshape(-1)
        hc_scale = torch.full((3,), 0.01, dtype=torch.float32, device=self.device)

        w13_p = torch.randint(
            0,
            256,
            (self.n_routed_experts, 2 * self.inter_per_rank, self.hidden_size // 2),
            dtype=torch.uint8,
            device=self.device,
        )
        w13_s = torch.full(
            (self.n_routed_experts, 2 * self.inter_per_rank, self.hidden_size // 32),
            122,
            dtype=torch.uint8,
            device=self.device,
        )
        w2_p = torch.randint(
            0,
            256,
            (self.n_routed_experts, self.hidden_size, self.inter_per_rank // 2),
            dtype=torch.uint8,
            device=self.device,
        )
        w2_s = torch.full(
            (self.n_routed_experts, self.hidden_size, self.inter_per_rank // 32),
            122,
            dtype=torch.uint8,
            device=self.device,
        )
        w13_mxfp4_nz: torch.Tensor | None = None
        w13_mxfp4_sf: torch.Tensor | None = None
        w2_mxfp4_nz: torch.Tensor | None = None
        w2_mxfp4_sf: torch.Tensor | None = None
        if self._gmm_mxfp4_enabled:
            ep_per_rank = max(self.n_routed_experts // max(self.moe_ep_size, 1), 1)
            ep_lo = (self.moe_ep_rank * ep_per_rank) if self.moe_ep_size >= 2 else 0
            ep_hi = min(ep_lo + ep_per_rank, self.n_routed_experts)
            w13_mxfp4_nz, w13_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                w13_p[ep_lo:ep_hi], w13_s[ep_lo:ep_hi]
            )
            w2_mxfp4_nz, w2_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                w2_p[ep_lo:ep_hi], w2_s[ep_lo:ep_hi]
            )

        self.layers.append(
            _AscendLayerWeights(
                layer_id=lid,
                arena_swa_layer_idx=lid,
                compress_ratio=self.compress_ratios[lid],
                kv_src_idx=-1,
                attn_norm_weight=torch.ones(
                    self.hidden_size, dtype=torch.bfloat16, device=self.device
                ),
                ffn_norm_weight=torch.ones(
                    self.hidden_size, dtype=torch.bfloat16, device=self.device
                ),
                hc_attn_fn_f32=(
                    torch.randn(
                        (24, self.hc_mult * self.hidden_size),
                        generator=gen,
                        dtype=torch.float32,
                    )
                    * 0.01
                ).to(self.device),
                hc_attn_base_f32=hc_base.clone(),
                hc_attn_scale_f32=hc_scale.clone(),
                hc_ffn_fn_f32=(
                    torch.randn(
                        (24, self.hc_mult * self.hidden_size),
                        generator=gen,
                        dtype=torch.float32,
                    )
                    * 0.01
                ).to(self.device),
                hc_ffn_base_f32=hc_base.clone(),
                hc_ffn_scale_f32=hc_scale.clone(),
                attn_sink_f32=torch.zeros(
                    self.local_heads, dtype=torch.float32, device=self.device
                ),
                wq_a_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((self.q_lora_rank, self.hidden_size)), enable=nz
                ),
                q_norm_weight=torch.ones(
                    self.q_lora_rank, dtype=torch.bfloat16, device=self.device
                ),
                wq_b_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((local_q_dim, self.q_lora_rank)), enable=nz
                ),
                wkv_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((self.head_dim, self.hidden_size)), enable=nz
                ),
                kv_norm_weight=torch.ones(
                    self.head_dim, dtype=torch.bfloat16, device=self.device
                ),
                wo_a_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((o_lora_local, local_q_dim)), enable=nz
                ),
                wo_b_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((self.hidden_size, o_lora_local)), enable=nz
                ),
                gate_weight_f32=(
                    torch.randn(
                        (self.n_routed_experts, self.hidden_size),
                        generator=gen,
                        dtype=torch.float32,
                    )
                    * 0.01
                ).to(self.device),
                gate_bias_f32=torch.zeros(
                    self.n_routed_experts, dtype=torch.float32, device=self.device
                ),
                shared_w13_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((2 * shared_inter, self.hidden_size)), enable=nz
                ),
                shared_w2_bf16=ascend_ops.cast_weight_nz(
                    _randn_bf16((self.hidden_size, shared_inter)), enable=nz
                ),
                shared_w13_sp_bf16=(
                    ascend_ops.cast_weight_nz(
                        _randn_bf16((self.hidden_size, 2 * self.moe_inter_size)),
                        enable=nz,
                    )
                    if self._ep8_sp_moe_enabled
                    else None
                ),
                shared_w2_sp_bf16=(
                    ascend_ops.cast_weight_nz(
                        _randn_bf16((self.moe_inter_size, self.hidden_size)),
                        enable=nz,
                    )
                    if self._ep8_sp_moe_enabled
                    else None
                ),
                experts_w13_bf16=None,
                experts_w2_bf16=None,
                experts_w13_packed=w13_p,
                experts_w13_scale=w13_s,
                experts_w2_packed=w2_p,
                experts_w2_scale=w2_s,
                experts_w13_mxfp4_nz=w13_mxfp4_nz,
                experts_w13_mxfp4_sf=w13_mxfp4_sf,
                experts_w2_mxfp4_nz=w2_mxfp4_nz,
                experts_w2_mxfp4_sf=w2_mxfp4_sf,
                top_k=self.num_experts_per_tok,
            )
        )


def load_deepseek_v41_ascend_safetensors_weights(self: Any, idx_path: Path) -> None:
    """Load real DeepSeek-V4.1-Flash safetensors weights onto this NPU rank."""
    from safetensors import safe_open

    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
    modelslim = idx_path.name == "quant_model_weights.safetensors.index.json"
    if modelslim:
        is_8die_modelslim = (
            self.world_size == 8
            and self.dp_size == 1
            and self.tp_size == 8
            and self.moe_ep_size == 8
            and self.local_num_experts == 48
            and self.ascend_cfg.enable_engram_cpu_offload
        )
        is_16die_modelslim = (
            self.world_size == 16
            and self.dp_size == 2
            and self.tp_size == 8
            and self.moe_ep_size == 16
            and self.local_num_experts == 24
            and not self.ascend_cfg.enable_engram_cpu_offload
        )
        if not (
            self._cube_w4a8_enabled
            and not self._mega_moe_enabled
            and (is_8die_modelslim or is_16die_modelslim)
        ):
            raise ValueError(
                "ModelSlim V4.1 requires TP8/EP8/DP1 (with Engram CPU offload) or "
                "16-die DP2/TP8/EP16 Cube W4A8 (with HBM Engram)"
            )
        if (
            self.n_routed_experts != 384
            or self.num_experts_per_tok != 6
            or self.hidden_size != 5120
            or self.moe_inter_size != 2304
        ):
            raise ValueError(
                "ModelSlim W4A8 requires 384 experts, top-6 routing, "
                "hidden size 5120 and MoE intermediate size 2304"
            )
        comm = self._cube_ep_comm
        if (
            comm is None
            or not comm._p2p_enabled
            or comm._p2p_peer_ptrs is None
            or comm._p2p_epoch is None
        ):
            raise ValueError("ModelSlim W4A8 requires P2P, the W8A8 fallback cannot read INT4")
    r = self.tp_rank
    vpr = self.vocab_per_rank
    ipr = self.inter_per_rank
    local_q_dim = self.local_heads * self.head_dim
    nz = self.ascend_cfg.use_nz_weights and not self.ascend_cfg.no_aclnn

    rotation = None
    if modelslim:
        ext = ascend_ops.get_ascend_ops_extension()
        if ext is None or not ext.has_w4a8_bias:
            raise ValueError("ModelSlim requires a rebuilt Ascend W4A8 v2 kernel")
        with safe_open(str(self.model_dir / "optional/quarot.safetensors"), framework="pt") as rot:
            matrix = rot.get_tensor("global_rotation")
            block = matrix[:32, :32].contiguous()
            if not torch.equal(matrix, torch.block_diag(*([block] * (self.hidden_size // 32)))):
                raise ValueError("ModelSlim Engram requires identical 32x32 rotation blocks")
            rotation = block.float().to(self.device)
    shards: dict[str, Any] = {}

    def _get_tensor(
        key: str,
        *,
        row_slice: tuple[int, int] | None = None,
        col_slice: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        sh = weight_map[key]
        f = shards.get(sh)
        if f is None:
            f = safe_open(str(self.model_dir / sh), framework="pt", device="cpu")
            shards[sh] = f
        sl = f.get_slice(key)
        if row_slice is not None:
            return sl[row_slice[0] : row_slice[1]]
        if col_slice is not None:
            return sl[:, col_slice[0] : col_slice[1]]
        return f.get_tensor(key)

    def _load_linear_bf16(
        base_key: str,
        *,
        row_slice: tuple[int, int] | None = None,
        col_slice: tuple[int, int] | None = None,
        full_rows: int = 0,
        full_cols: int = 0,
        pre_transpose: bool = False,
        use_nz: bool | None = None,
    ) -> torch.Tensor:
        w_key = f"{base_key}.weight"
        w_sh = weight_map[w_key]
        wf = shards.get(w_sh)
        if wf is None:
            wf = safe_open(str(self.model_dir / w_sh), framework="pt", device="cpu")
            shards[w_sh] = wf
        w_sl = wf.get_slice(w_key)
        w_full_shape = tuple(int(d) for d in w_sl.get_shape())
        eff_full_rows = full_rows if full_rows > 0 else w_full_shape[0]
        eff_full_cols = full_cols if full_cols > 0 else w_full_shape[1]
        if row_slice is not None:
            w = w_sl[row_slice[0] : row_slice[1]]
        elif col_slice is not None:
            w = w_sl[:, col_slice[0] : col_slice[1]]
        else:
            w = wf.get_tensor(w_key)

        scale_key = f"{base_key}.scale"
        if modelslim and w.dtype == torch.int8:
            w, channel = slim.read_channel(_get_tensor, base_key, row_slice)
            if col_slice is not None:
                w = w[:, slice(*col_slice)]
            w = (w.float() * channel[:, None]).to(torch.bfloat16)
        elif scale_key in weight_map:
            sh = weight_map[scale_key]
            f = shards.get(sh)
            if f is None:
                f = safe_open(str(self.model_dir / sh), framework="pt", device="cpu")
                shards[sh] = f
            sc_sl = f.get_slice(scale_key)
            if row_slice is not None:
                sc = _slice_fp8_scale_safetensor(
                    sc_sl,
                    key=scale_key,
                    kind="scale_row_slice",
                    lo=row_slice[0],
                    hi=row_slice[1],
                    full_out_features=eff_full_rows,
                    full_in_features=eff_full_cols,
                )
            elif col_slice is not None:
                sc = _slice_fp8_scale_safetensor(
                    sc_sl,
                    key=scale_key,
                    kind="scale_col_slice",
                    lo=col_slice[0],
                    hi=col_slice[1],
                    full_out_features=eff_full_rows,
                    full_in_features=eff_full_cols,
                )
            else:
                sc = f.get_tensor(scale_key)
            w = _dequant_fp8_float_tensors(
                w.float(),
                sc.float(),
                out_f=int(w.shape[0]),
                in_f=int(w.shape[1]),
                output_dtype=torch.bfloat16,
                name=base_key,
            )
        else:
            w = w.to(torch.bfloat16)
        w_dev = w.to(self.device)
        if pre_transpose:
            w_dev = w_dev.t().contiguous()
        eff_nz = nz if use_nz is None else use_nz
        return ascend_ops.cast_weight_nz(w_dev, enable=eff_nz)

    try:
        self.embed_weight = _get_tensor("embed.weight").to(torch.bfloat16).to(self.device)
        self.final_norm_weight = _get_tensor("norm.weight").to(torch.bfloat16).to(self.device)
        # Keep target backbone LM head in exact BF16 ND (Split-K Cube, lossless target logits);
        # quantize a separate W8A8 NZ copy solely for DSpark draft base logits (verified by
        # exact target, zero target quality impact).
        self.lm_head_weight = (
            _get_tensor("head.weight", row_slice=(r * vpr, (r + 1) * vpr))
            .to(torch.bfloat16)
            .contiguous()
            .to(self.device)
        )
        self.dspark_lm_head_i8 = None
        self.dspark_lm_head_i8_scale = None
        self.dspark_lm_head_mxfp8 = None
        self.dspark_lm_head_mxfp8_sf = None
        self.dspark_embed_weight = self.embed_weight
        self.dspark_head_weight = self.lm_head_weight
        if self.dspark_enabled and modelslim:
            embed, head = slim.draft_vocab(
                _get_tensor, self.num_mtp_layers, r, vpr, self.hidden_size, self.vocab_size
            )
            self.dspark_embed_weight = embed.to(self.device)
            self.dspark_head_weight = head.to(self.device)
            del embed, head
        elif (
            self.dspark_enabled
            and self._mxfp8_dense_enabled
            and (self.hidden_size % 64) == 0
            and (vpr % 32) == 0
        ):
            (
                self.dspark_lm_head_mxfp8,
                self.dspark_lm_head_mxfp8_sf,
            ) = ascend_ops.pack_mxfp8_dense_weight(self.lm_head_weight)
        elif (
            self.dspark_enabled
            and (self._mega_moe_enabled or self._cube_moe_enabled)
            and (self.hidden_size % 64) == 0
            and (vpr % 32) == 0
        ):
            lm_f = self.lm_head_weight.float()
            sc_lm = lm_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
            q_lm = torch.round(lm_f / sc_lm).clamp(-127.0, 127.0).to(torch.int8).contiguous()
            self.dspark_lm_head_i8 = ascend_ops.cast_weight_nz(q_lm, enable=nz).t()
            self.dspark_lm_head_i8_scale = sc_lm.squeeze(-1).to(torch.bfloat16).contiguous()
            del lm_f, sc_lm, q_lm

        full_q_dim = self.num_heads * self.head_dim
        full_o_lora = self.o_groups * self.o_lora_rank
        o_group_dim = (self.num_heads // self.o_groups) * self.head_dim
        kv_src_map = {lid: i for i, lid in enumerate(self.kv_source_layers)}
        comp_idx_map: dict[int, int] = {}
        cr2_counter = 0
        for lid in self.kv_source_layers:
            if self.compress_ratios[lid] > 1:
                comp_idx_map[lid] = cr2_counter
                cr2_counter += 1
            else:
                comp_idx_map[lid] = -1

        if self.engram_layer_ids and (self.model_dir / "tokenizer.json").is_file():
            (
                tok_map_np,
                mult_np,
                primes_np,
                offsets_np,
                self.engram_pad_comp_id,
            ) = _build_engram_tables(
                self.model_dir,
                layer_ids=self.engram_layer_ids,
                max_ngram_size=self.engram_max_ngram,
                engram_vocab_size=self.engram_vocab_size,
                n_heads=self.engram_n_heads,
                pad_token_id=self.engram_pad_id,
                expected_compressed_vocab=self.engram_compressed_vocab,
            )
            self.engram_token_map_cpu = torch.from_numpy(tok_map_np)
            if 0 <= self.image_token_id < self.engram_token_map_cpu.shape[0]:
                self.engram_token_map_cpu[self.image_token_id] = -1
            self.engram_mult_cpu = torch.from_numpy(mult_np)
            self.engram_primes_cpu = torch.from_numpy(primes_np)
            self.engram_offsets_cpu = torch.from_numpy(offsets_np)
            self.engram_token_map_npu = self.engram_token_map_cpu.to(self.device)
            self.engram_mult_npu = self.engram_mult_cpu.to(self.device)
            self.engram_primes_npu = self.engram_primes_cpu.to(self.device)
            self.engram_offsets_npu = self.engram_offsets_cpu.to(self.device)

        ext_load = (
            ascend_ops.get_ascend_ops_extension()
            if self.ascend_cfg.enable_ascendc_ops
            else None
        )
        # Enable zero-dynQ W8A8 wq_b / wo_a where CANN 9.3 W8A8 GEMMs + fused AIV quant
        # beat BF16 NZ end-to-end: on bandwidth-bound 40-AIV 9362 (TP <= 4) W8A8 wins and
        # frees ~1.07 GiB/die HBM, while on full-clock 24-AIC/48-AIV 9392 (192 MB L2) BF16 NZ
        # beats W8A8 across rows=5..1024 (-0.5..1.15 ms/step on verify). Override via
        # XENGINE_ASCEND_W8A8_ATTN=1/0.
        _aiv_cores_load = (
            ascend_ops.get_npu_vector_core_num() if self.device.type == "npu" else 0
        )
        _allow_w8a8_attn = not modelslim and resolve_w8a8_attn_enabled(
            self.ascend_cfg.w8a8_attn, aiv_cores=_aiv_cores_load
        )
        can_w8a8_wq_b = (
            _allow_w8a8_attn
            and (self._mega_moe_enabled or self._cube_moe_enabled)
            and ext_load is not None
            and ext_load.has_qkv_norm_rope_scatter_v2()
            and local_q_dim >= 8192
            and (self.q_lora_rank % 64) == 0
            and self.q_lora_rank <= 2048
            and self.head_dim == 512
        )
        can_w8a8_wo_a = (
            _allow_w8a8_attn
            and (self._mega_moe_enabled or self._cube_moe_enabled)
            and ext_load is not None
            and ext_load.has_mla_sink_inv_rope_quant()
            and ext_load.has_inv_rope_quant()
            and self.tp_size < self.o_groups
            and self.local_heads <= 16
            and (self.local_heads % 8) == 0
            and (self.local_heads // (self.o_groups // self.tp_size)) == 8
            and self.head_dim == 512
        )
        can_w8a8_wq_kv_base = (
            not modelslim
            and (self._mega_moe_enabled or self._cube_moe_enabled)
            and self.tp_size > 1
            and self._mm_x_pad_buf is not None
            and self._mm_out_ag_buf is not None
            and self.ascend_cfg.enable_ascendc_ops
            and self.tp_comm.has_p2p_qx_sx
            and self.hidden_size <= 5120
            and (self.hidden_size % 64) == 0
        )
        self.layers = []
        for lid in range(self.num_layers):
            if modelslim and lid and lid % 8 == 0 and self.hccl_group is not None:
                # Bound rank skew from host-side repacking before the HCCL watchdog fires.
                torch.distributed.barrier(group=self.hccl_group)
            p = f"layers.{lid}"
            cr = self.compress_ratios[lid]
            cur_kv_src = -1
            if cr > 0:
                for src_i, src_lid in enumerate(self.kv_source_layers):
                    if src_lid <= lid and self.compress_ratios[src_lid] == cr:
                        cur_kv_src = src_i

            comp_w: _AscendCompressorWeights | None = None
            if lid in kv_src_map and f"{p}.attn.compressor.wkv.weight" in weight_map:
                cn = (
                    _get_tensor(f"{p}.attn.compressor.norm.weight")
                    .to(torch.bfloat16)
                    .to(self.device)
                )
                wboth_t: torch.Tensor | None = None
                if cr > 1:
                    cwkv = (
                        _get_tensor(f"{p}.attn.compressor.wkv.weight")
                        .to(torch.bfloat16)
                        .to(self.device)
                    )
                    cwgate = (
                        _get_tensor(f"{p}.attn.compressor.wgate.weight")
                        .to(torch.bfloat16)
                        .to(self.device)
                    )
                    wboth_cat = torch.cat((cwkv.t(), cwgate.t()), dim=1)
                    if cwgate.shape[0] == 1:
                        wboth_cat = F.pad(wboth_cat, (0, 15))
                    wboth_t = ascend_ops.cast_weight_nz(
                        wboth_cat.contiguous(),
                        enable=nz,
                    )
                else:
                    cwkv = ascend_ops.cast_weight_nz(
                        _get_tensor(f"{p}.attn.compressor.wkv.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        enable=nz,
                    )
                    cwgate = None
                comp_w = _AscendCompressorWeights(
                    compress_ratio=cr,
                    comp_idx=comp_idx_map[lid],
                    norm_weight=cn,
                    wkv_weight=cwkv,
                    wgate_weight=cwgate,
                    wboth_bf16_t=wboth_t,
                )

            idx_w: _AscendIndexerWeights | None = None
            if (
                lid in self.index_source_layers
                and f"{p}.attn.indexer.wq_b.weight" in weight_map
            ):
                owns_k = lid in kv_src_map
                idx_q_local = self.index_local_heads * self.index_head_dim
                idx_q_full = self.index_n_heads * self.index_head_dim
                iwq = _load_linear_bf16(
                    f"{p}.attn.indexer.wq_b",
                    row_slice=(r * idx_q_local, (r + 1) * idx_q_local),
                    full_rows=idx_q_full,
                    full_cols=self.q_lora_rank,
                    use_nz=not self._mxfp8_dense_enabled,
                )
                iwq_mxfp8: torch.Tensor | None = None
                iwq_mxfp8_sf: torch.Tensor | None = None
                if self._mxfp8_dense_enabled and (self.q_lora_rank % 64) == 0:
                    iwq_mxfp8, iwq_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(iwq)
                    iwq = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                iwp = ascend_ops.cast_weight_nz(
                    _get_tensor(
                        f"{p}.attn.indexer.weights_proj.weight",
                        row_slice=(
                            r * self.index_local_heads,
                            (r + 1) * self.index_local_heads,
                        ),
                    )
                    .to(torch.bfloat16)
                    .to(self.device),
                    enable=nz,
                )
                iwk = (
                    ascend_ops.cast_weight_nz(
                        _get_tensor(f"{p}.attn.indexer.wk.weight")
                        .to(torch.bfloat16)
                        .t()
                        .contiguous()
                        .to(self.device),
                        enable=nz,
                    )
                    if owns_k
                    else None
                )
                ikn = (
                    _get_tensor(f"{p}.attn.indexer.k_norm.weight")
                    .to(torch.bfloat16)
                    .to(self.device)
                    if owns_k
                    else None
                )
                idx_w = _AscendIndexerWeights(
                    owns_k=owns_k,
                    kv_src_idx=cur_kv_src,
                    compress_ratio=cr,
                    is_candidate_source=(lid == self.candidate_source_layer),
                    uses_candidates=(0 <= self.candidate_source_layer < lid),
                    wq_b_bf16=iwq,
                    weights_proj_bf16=iwp,
                    wk_bf16=iwk,
                    k_norm_weight=ikn,
                    wq_b_mxfp8=iwq_mxfp8,
                    wq_b_mxfp8_sf=iwq_mxfp8_sf,
                )

            eng_w: _AscendEngramWeights | None = None
            if (
                lid in self.engram_layer_ids
                and f"{p}.engram.embed.weight" in weight_map
                and self.engram_token_map_npu is not None
            ):
                eh_idx = self.engram_layer_ids.index(lid)
                tot_rows = self.engram_num_embeddings[eh_idx]
                part_rows = (tot_rows + self.world_size - 1) // self.world_size
                lo_e = self.rank * part_rows
                hi_e = min(tot_rows, lo_e + part_rows)
                ew_u8 = (
                    _get_tensor(f"{p}.engram.embed.weight", row_slice=(lo_e, hi_e))
                    .view(torch.uint8)
                    .contiguous()
                )
                es_u8 = (
                    _get_tensor(f"{p}.engram.embed.scale", row_slice=(lo_e, hi_e))
                    .view(torch.uint8)
                    .contiguous()
                )
                # At 16-die TP8xEP2, 1/16 Engram (~12.3 GiB/die) + 192 experts (~17 GiB/die)
                # fits 100% in 64 GiB HBM. At 8-die Ascend 950PR (80 GiB HBM) with native
                # MXFP4 MoE (~24 GiB routed MoE vs ~45 GiB W8A8), 1/8 Engram (~48M rows/table,
                # ~23.6 GiB total/die) also fits in HBM and unlocks full 40-layer NPUGraph!
                max_hbm_engram_rows = (
                    0
                    if self.ascend_cfg.enable_engram_cpu_offload
                    else (
                        60_000_000
                        if (
                            self.world_size >= 8
                            and (self._mega_mxfp4_enabled or self._gmm_mxfp4_enabled)
                        )
                        else (30_000_000 if self.world_size >= 16 else 10_000_000)
                    )
                )
                if (hi_e - lo_e) <= max_hbm_engram_rows:
                    ew_u8 = ew_u8.to(self.device)
                    es_u8 = es_u8.to(self.device)
                qw = _get_tensor(f"{p}.engram.q_weight").to(torch.float32).to(self.device)
                kw = _get_tensor(f"{p}.engram.k_weight").to(torch.float32).to(self.device)
                ewkv = _load_linear_bf16(f"{p}.engram.wkv")
                eng_w = _AscendEngramWeights(
                    layer_hash_idx=eh_idx,
                    vocab_start_idx=lo_e,
                    vocab_end_idx=hi_e,
                    embed_weight_u8=ew_u8,
                    embed_scale_u8=es_u8,
                    qk_prod_f32=(qw * kw).contiguous(),
                    wkv_bf16=ewkv,
                    code_is_int8=modelslim,
                    rotation=rotation,
                )
            exp_ipr = self.expert_inter_size
            full_ep_experts = self.moe_ep_size == self.world_size and self.moe_ep_size > 1
            if modelslim:
                w13_p = w13_s = w2_p = w2_s = None
            else:
                w13_p = torch.zeros(
                    (self.local_num_experts, 2 * exp_ipr, self.hidden_size // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                w13_s = torch.zeros(
                    (self.local_num_experts, 2 * exp_ipr, self.hidden_size // 32),
                    dtype=torch.uint8,
                    device=self.device,
                )
                w2_p = torch.zeros(
                    (self.local_num_experts, self.hidden_size, exp_ipr // 2),
                    dtype=torch.uint8,
                    device=self.device,
                )
                w2_s = torch.zeros(
                    (self.local_num_experts, self.hidden_size, exp_ipr // 32),
                    dtype=torch.uint8,
                    device=self.device,
                )
                exp_row_sl = None if full_ep_experts else (r * exp_ipr, (r + 1) * exp_ipr)
                exp_w2_col_sl = (
                    None if full_ep_experts else (r * (exp_ipr // 2), (r + 1) * (exp_ipr // 2))
                )
                exp_w2s_col_sl = (
                    None if full_ep_experts else (r * (exp_ipr // 32), (r + 1) * (exp_ipr // 32))
                )
                for local_eid in range(self.local_num_experts):
                    global_eid = self.expert_start_id + local_eid
                    ep = f"{p}.ffn.experts.{global_eid}"
                    if f"{ep}.w1.weight" in weight_map:
                        w1_p = _get_tensor(f"{ep}.w1.weight", row_slice=exp_row_sl)
                        w3_p = _get_tensor(f"{ep}.w3.weight", row_slice=exp_row_sl)
                        w13_p[local_eid, :exp_ipr].copy_(w1_p.view(torch.uint8).to(self.device))
                        w13_p[local_eid, exp_ipr:].copy_(w3_p.view(torch.uint8).to(self.device))
                        if f"{ep}.w1.scale" in weight_map:
                            w1_s = _get_tensor(f"{ep}.w1.scale", row_slice=exp_row_sl)
                            w3_s = _get_tensor(f"{ep}.w3.scale", row_slice=exp_row_sl)
                            w13_s[local_eid, :exp_ipr].copy_(w1_s.view(torch.uint8).to(self.device))
                            w13_s[local_eid, exp_ipr:].copy_(w3_s.view(torch.uint8).to(self.device))
                        w2_t = _get_tensor(f"{ep}.w2.weight", col_slice=exp_w2_col_sl)
                        w2_p[local_eid].copy_(w2_t.view(torch.uint8).to(self.device))
                        if f"{ep}.w2.scale" in weight_map:
                            w2_st = _get_tensor(f"{ep}.w2.scale", col_slice=exp_w2s_col_sl)
                            w2_s[local_eid].copy_(w2_st.view(torch.uint8).to(self.device))

            # On 16-die (TP=8 Attn + EP=16 MoE), convert 24 full local MXFP4 experts to
            # per-channel W8A16 int8 (cos_sim >= 0.99993 vs MXFP4) so runtime executes on
            # native CANN Cube npu_grouped_matmul (~52.9ms/40L at B=64, 100% NPUGraph-safe!).
            w13_i8: torch.Tensor | None = None
            w13_i8_sc: torch.Tensor | None = None
            w13_i8_sc_f32: torch.Tensor | None = None
            w13_i8_off: torch.Tensor | None = None
            w2_i8: torch.Tensor | None = None
            w2_i8_sc: torch.Tensor | None = None
            w2_i8_off: torch.Tensor | None = None
            w13_mxfp4_nz: torch.Tensor | None = None
            w13_mxfp4_sf: torch.Tensor | None = None
            w2_mxfp4_nz: torch.Tensor | None = None
            w2_mxfp4_sf: torch.Tensor | None = None
            mm_w13_list: list[torch.Tensor] | None = None
            mm_w2_list: list[torch.Tensor] | None = None
            mm_w13_sc_i64: list[torch.Tensor] | None = None
            mm_w2_sc_i64: list[torch.Tensor] | None = None
            mm_b13_list: list[torch.Tensor] | None = None
            mm_b2_list: list[torch.Tensor] | None = None
            cube_w13_nz: torch.Tensor | None = None
            cube_w2_nz: torch.Tensor | None = None
            cube_w13_sc_f32: torch.Tensor | None = None
            cube_w2_sc_f32: torch.Tensor | None = None
            keep_w13_p: torch.Tensor | None = w13_p
            keep_w13_s: torch.Tensor | None = w13_s
            keep_w2_p: torch.Tensor | None = w2_p
            keep_w2_s: torch.Tensor | None = w2_s
            if modelslim:
                cube_w13_nz, cube_w13_sc_f32, cube_w2_nz, cube_w2_sc_f32 = slim.load_experts(
                    _get_tensor, p, self.expert_start_id, self.local_num_experts, self.device
                )
            elif self.moe_ep_size >= 2 and self._mega_mxfp4_enabled:
                n_loc = self.local_num_experts
                mm_w13_list = []
                mm_w2_list = []
                mm_w13_sc_i64 = []
                mm_w2_sc_i64 = []
                for e in range(n_loc):
                    w13_nz, sf13 = ascend_ops.pack_mega_moe_mxfp4_expert(w13_p[e], w13_s[e])
                    w2_nz, sf2 = ascend_ops.pack_mega_moe_mxfp4_expert(w2_p[e], w2_s[e])
                    mm_w13_list.append(w13_nz)
                    mm_w13_sc_i64.append(sf13)
                    mm_w2_list.append(w2_nz)
                    mm_w2_sc_i64.append(sf2)
                del w13_p, w13_s, w2_p, w2_s
                keep_w13_p = keep_w13_s = keep_w2_p = keep_w2_s = None
            elif self.moe_ep_size >= 2 and self._gmm_mxfp4_enabled:
                w13_mxfp4_nz, w13_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(w13_p, w13_s)
                w2_mxfp4_nz, w2_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(w2_p, w2_s)
                del w13_p, w13_s, w2_p, w2_s
                keep_w13_p = keep_w13_s = keep_w2_p = keep_w2_s = None
            elif self.moe_ep_size >= 2:
                ext = (
                    ascend_ops.get_ascend_ops_extension()
                    if self.ascend_cfg.enable_ascendc_ops
                    else None
                )
                n_loc = self.local_num_experts
                if self._cube_moe_enabled:
                    if self._cube_w4a8_enabled:
                        cube_w13_nz = torch.empty(
                            (
                                n_loc,
                                (2 * exp_ipr) // 256,
                                self.hidden_size // 256,
                                16,
                                4,
                                16,
                                32,
                            ),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        cube_w2_nz = torch.empty(
                            (n_loc, self.hidden_size // 256, exp_ipr // 256, 16, 4, 16, 32),
                            dtype=torch.int8,
                            device=self.device,
                        )
                    else:
                        cube_w13_nz = torch.empty(
                            (
                                n_loc,
                                (2 * exp_ipr) // 256,
                                self.hidden_size // 256,
                                4,
                                4,
                                8,
                                16,
                                32,
                            ),
                            dtype=torch.int8,
                            device=self.device,
                        )
                        cube_w2_nz = torch.empty(
                            (n_loc, self.hidden_size // 256, exp_ipr // 256, 4, 4, 8, 16, 32),
                            dtype=torch.int8,
                            device=self.device,
                        )
                    cube_w13_sc_f32 = torch.empty(
                        (n_loc, 2 * exp_ipr), dtype=torch.float32, device=self.device
                    )
                    cube_w2_sc_f32 = torch.empty(
                        (n_loc, self.hidden_size), dtype=torch.float32, device=self.device
                    )
                elif self._mega_w4a8_enabled:
                    mm_w13_list = []
                    mm_w2_list = []
                    mm_w13_sc_i64 = []
                    mm_w2_sc_i64 = []
                    mm_b13_list = []
                    mm_b2_list = []
                else:
                    w13_i8 = torch.empty(
                        (n_loc, self.hidden_size, 2 * exp_ipr),
                        dtype=torch.int8,
                        device=self.device,
                    )
                    w13_i8_sc = torch.empty(
                        (n_loc, 2 * exp_ipr), dtype=torch.bfloat16, device=self.device
                    )
                    w13_i8_sc_f32 = torch.empty(
                        (n_loc, 2 * exp_ipr), dtype=torch.float32, device=self.device
                    )
                    w13_i8_off = torch.zeros(
                        (n_loc, 2 * exp_ipr), dtype=torch.bfloat16, device=self.device
                    )
                    w2_i8 = torch.empty(
                        (n_loc, exp_ipr, self.hidden_size),
                        dtype=torch.int8,
                        device=self.device,
                    )
                    w2_i8_sc = torch.empty(
                        (n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                    )
                    w2_i8_sc_f32 = (
                        torch.empty(
                            (n_loc, self.hidden_size),
                            dtype=torch.float32,
                            device=self.device,
                        )
                        if self._mega_moe_enabled
                        else None
                    )
                    w2_i8_off = torch.zeros(
                        (n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                    )
                chunk_e = 4 if full_ep_experts else 16
                tmp13 = torch.empty(
                    (chunk_e, 2 * exp_ipr, self.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                tmp2 = torch.empty(
                    (chunk_e, self.hidden_size, exp_ipr),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for e0 in range(0, n_loc, chunk_e):
                    e1 = min(n_loc, e0 + chunk_e)
                    cnt = e1 - e0
                    eids_c = torch.arange(e0, e1, dtype=torch.int32, device=self.device)
                    if ext is not None:
                        ext.mxfp4_gather_dequant(w13_p, w13_s, eids_c, tmp13[:cnt])
                        ext.mxfp4_gather_dequant(w2_p, w2_s, eids_c, tmp2[:cnt])
                        d13 = tmp13[:cnt]
                        d2 = tmp2[:cnt]
                    else:
                        d13 = ascend_ops.dequant_mxfp4_to_bf16(w13_p[e0:e1], w13_s[e0:e1])
                        d2 = ascend_ops.dequant_mxfp4_to_bf16(w2_p[e0:e1], w2_s[e0:e1])
                    d13_f = d13.float()
                    sc13 = d13_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                    q13 = torch.round(d13_f / sc13).clamp(-127.0, 127.0).to(torch.int8)
                    sc13_2d = sc13.squeeze(-1)

                    d2_f = d2.float()
                    sc2 = d2_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
                    q2 = torch.round(d2_f / sc2).clamp(-127.0, 127.0).to(torch.int8)
                    sc2_2d = sc2.squeeze(-1)

                    if self._cube_moe_enabled:
                        assert (
                            cube_w13_nz is not None
                            and cube_w2_nz is not None
                            and cube_w13_sc_f32 is not None
                            and cube_w2_sc_f32 is not None
                        )
                        if self._cube_w4a8_enabled:
                            q13_s4, sc13_s4 = ascend_ops.quant_per_row_mse_s4(d13_f)
                            q2_s4, sc2_s4 = ascend_ops.quant_per_row_mse_s4(d2_f)
                            cube_w13_nz[e0:e1].copy_(ascend_ops.pack_cube_w4a8_nz(q13_s4))
                            cube_w13_sc_f32[e0:e1].copy_(sc13_s4)
                            cube_w2_nz[e0:e1].copy_(ascend_ops.pack_cube_w4a8_nz(q2_s4))
                            cube_w2_sc_f32[e0:e1].copy_(sc2_s4)
                        else:
                            cube_w13_nz[e0:e1].copy_(ascend_ops.pack_cube_w8a8_nz(q13))
                            cube_w13_sc_f32[e0:e1].copy_(sc13_2d)
                            cube_w2_nz[e0:e1].copy_(ascend_ops.pack_cube_w8a8_nz(q2))
                            cube_w2_sc_f32[e0:e1].copy_(sc2_2d)
                    elif self._mega_w4a8_enabled:
                        assert (
                            mm_w13_list is not None
                            and mm_w2_list is not None
                            and mm_w13_sc_i64 is not None
                            and mm_w2_sc_i64 is not None
                            and mm_b13_list is not None
                            and mm_b2_list is not None
                        )
                        q13_s4, sc13_s4 = ascend_ops.quant_per_row_mse_s4(d13_f)
                        q2_s4, sc2_s4 = ascend_ops.quant_per_row_mse_s4(d2_f)
                        for c_i in range(cnt):
                            w13_pk, sc13_i64, b13_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                q13_s4[c_i], sc13_s4[c_i]
                            )
                            mm_w13_list.append(w13_pk)
                            mm_w13_sc_i64.append(sc13_i64)
                            mm_b13_list.append(b13_f)

                            w2_pk, sc2_i64, b2_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                q2_s4[c_i], sc2_s4[c_i]
                            )
                            mm_w2_list.append(w2_pk)
                            mm_w2_sc_i64.append(sc2_i64)
                            mm_b2_list.append(b2_f)
                    else:
                        assert (
                            w13_i8 is not None
                            and w13_i8_sc is not None
                            and w13_i8_sc_f32 is not None
                            and w2_i8 is not None
                            and w2_i8_sc is not None
                        )
                        w13_i8[e0:e1].copy_(q13.transpose(1, 2).contiguous())
                        w13_i8_sc[e0:e1].copy_(sc13_2d.to(torch.bfloat16))
                        w13_i8_sc_f32[e0:e1].copy_(sc13_2d)
                        w2_i8[e0:e1].copy_(q2.transpose(1, 2).contiguous())
                        w2_i8_sc[e0:e1].copy_(sc2_2d.to(torch.bfloat16))
                        if w2_i8_sc_f32 is not None:
                            w2_i8_sc_f32[e0:e1].copy_(sc2_2d)
                if self._cube_moe_enabled or self._mega_w4a8_enabled:
                    pass
                elif self._mega_moe_enabled and w2_i8_sc_f32 is not None:
                    mm_w13_list = [
                        ascend_ops.cast_weight_nz(w13_i8[e].clone(), enable=True)
                        for e in range(n_loc)
                    ]
                    del w13_i8
                    w13_i8 = None
                    mm_w2_list = [
                        ascend_ops.cast_weight_nz(w2_i8[e].clone(), enable=True)
                        for e in range(n_loc)
                    ]
                    del w2_i8
                    w2_i8 = None
                    mm_w13_sc_i64 = [
                        w13_i8_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                        for e in range(n_loc)
                    ]
                    mm_w2_sc_i64 = [
                        w2_i8_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                        for e in range(n_loc)
                    ]
                    del w13_i8_sc, w2_i8_sc, w13_i8_sc_f32, w2_i8_sc_f32
                    del w13_i8_off, w2_i8_off
                    w13_i8_sc = w2_i8_sc = w13_i8_sc_f32 = None
                    w13_i8_off = w2_i8_off = None
                else:
                    w13_i8 = ascend_ops.cast_weight_nz(w13_i8, enable=nz)
                    w2_i8 = ascend_ops.cast_weight_nz(w2_i8, enable=nz)
                    if not nz:
                        w13_i8_sc_f32 = None
                del tmp13, tmp2, w13_p, w13_s, w2_p, w2_s
                keep_w13_p = keep_w13_s = keep_w2_p = keep_w2_s = None

            shared_w13_i8: torch.Tensor | None = None
            shared_w13_i8_sc: torch.Tensor | None = None
            shared_w2_i8: torch.Tensor | None = None
            shared_w2_i8_sc: torch.Tensor | None = None
            gate_w_raw = _get_tensor(f"{p}.ffn.gate.weight").to(torch.bfloat16).to(self.device)
            gate_w_nz = ascend_ops.cast_weight_nz(gate_w_raw.contiguous(), enable=nz).t()
            shared_w13_sp: torch.Tensor | None = None
            shared_w2_sp: torch.Tensor | None = None
            if modelslim:
                shared = f"{p}.ffn.shared_experts"
                w1, s1 = slim.read_channel(_get_tensor, shared + ".w1")
                w3, s3 = slim.read_channel(_get_tensor, shared + ".w3")
                w2, s2 = slim.read_channel(_get_tensor, shared + ".w2")
                shared_w13_i8 = torch.cat((w1, w3)).to(self.device).t()
                shared_w13_i8_sc = torch.cat((s1, s3)).to(self.device, torch.bfloat16)
                shared_w2_i8 = ascend_ops.cast_weight_nz(w2.to(self.device), enable=nz).t()
                shared_w2_i8_sc = s2.to(self.device, torch.bfloat16)
                shared_w13 = shared_w2 = torch.empty(0, dtype=torch.bfloat16, device=self.device)
            elif self._mega_moe_enabled or self._cube_moe_enabled:
                # Quantize unsharded native-FP8 shared_experts (w13, w2) to per-channel W8A8:
                # w13 as ND NT (50.5us vs 60.3us NZ), w2 as NZ.T (36.3/38.4us vs 37.7/40.4us NZ),
                # while keeping native-BF16 router gate.weight exact BF16 NZ.T (16.6us vs 18.3us)!
                sh_w1_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w1", use_nz=False)
                sh_w3_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w3", use_nz=False)
                sh_w13_f = torch.cat((sh_w1_full, sh_w3_full), dim=0).float()
                sc13_sh = sh_w13_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                q13_sh = (
                    torch.round(sh_w13_f / sc13_sh)
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                    .contiguous()
                )
                shared_w13_i8 = q13_sh.t()
                shared_w13_i8_sc = sc13_sh.squeeze(-1).to(torch.bfloat16).contiguous()
                del sh_w1_full, sh_w3_full, sh_w13_f, sc13_sh, q13_sh
                sh_w2_full = _load_linear_bf16(
                    f"{p}.ffn.shared_experts.w2", use_nz=False
                ).float()
                sc2_sh = sh_w2_full.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                q2_sh = (
                    torch.round(sh_w2_full / sc2_sh)
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                    .contiguous()
                )
                shared_w2_i8 = ascend_ops.cast_weight_nz(q2_sh, enable=nz).t()
                shared_w2_i8_sc = sc2_sh.squeeze(-1).to(torch.bfloat16).contiguous()
                del sh_w2_full, sc2_sh, q2_sh
                shared_w13 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                shared_w2 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
            elif self._ep8_sp_moe_enabled:
                sh_w1_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w1", use_nz=False)
                sh_w3_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w3", use_nz=False)
                sh_w2_full = _load_linear_bf16(f"{p}.ffn.shared_experts.w2", use_nz=False)
                shared_w13 = ascend_ops.cast_weight_nz(
                    torch.cat(
                        (
                            sh_w1_full[r * ipr : (r + 1) * ipr],
                            sh_w3_full[r * ipr : (r + 1) * ipr],
                        ),
                        dim=0,
                    )
                    .t()
                    .contiguous(),
                    enable=nz,
                )
                shared_w2 = ascend_ops.cast_weight_nz(
                    sh_w2_full[:, r * ipr : (r + 1) * ipr].t().contiguous(),
                    enable=nz,
                )
                shared_w13_sp = ascend_ops.cast_weight_nz(
                    torch.cat((sh_w1_full, sh_w3_full), dim=0).t().contiguous(),
                    enable=nz,
                )
                shared_w2_sp = ascend_ops.cast_weight_nz(
                    sh_w2_full.t().contiguous(),
                    enable=nz,
                )
                del sh_w1_full, sh_w3_full, sh_w2_full
            else:
                sh_w1 = _load_linear_bf16(
                    f"{p}.ffn.shared_experts.w1",
                    row_slice=(r * ipr, (r + 1) * ipr),
                    use_nz=False,
                )
                sh_w3 = _load_linear_bf16(
                    f"{p}.ffn.shared_experts.w3",
                    row_slice=(r * ipr, (r + 1) * ipr),
                    use_nz=False,
                )
                shared_w13 = ascend_ops.cast_weight_nz(
                    torch.cat((sh_w1, sh_w3), dim=0).t().contiguous(), enable=nz
                )
                shared_w2 = _load_linear_bf16(
                    f"{p}.ffn.shared_experts.w2",
                    col_slice=(r * ipr, (r + 1) * ipr),
                    pre_transpose=True,
                )
            del gate_w_raw

            empty_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
            wo_a_nz_groups: tuple[torch.Tensor, ...] | None = None
            wo_a_i8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
            wo_a_mxfp8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
            wo_b_mxfp8: torch.Tensor | None = None
            wo_b_mxfp8_sf: torch.Tensor | None = None
            if self.tp_size == self.o_groups:
                if can_w8a8_wo_a:
                    wo_a_raw = _load_linear_bf16(
                        f"{p}.attn.wo_a",
                        row_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                        use_nz=False,
                    )
                    wo_a_f = wo_a_raw.float()
                    sc_woa = wo_a_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    q_woa = (
                        torch.round(wo_a_f / sc_woa)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    wo_a_i8_groups = (
                        (
                            ascend_ops.cast_weight_nz(q_woa, enable=nz).t(),
                            sc_woa.squeeze(-1).to(torch.bfloat16).contiguous(),
                        ),
                    )
                    wo_a_w = empty_bf16
                    del wo_a_raw, wo_a_f, sc_woa, q_woa
                elif self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                    wo_a_raw = _load_linear_bf16(
                        f"{p}.attn.wo_a",
                        row_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                        use_nz=False,
                    )
                    wo_a_mxfp8_groups = (
                        ascend_ops.pack_mxfp8_dense_weight(wo_a_raw.contiguous()),
                    )
                    wo_a_w = empty_bf16
                    del wo_a_raw
                else:
                    wo_a_w = _load_linear_bf16(
                        f"{p}.attn.wo_a",
                        row_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                        pre_transpose=True,
                    )
                wo_b_raw = _load_linear_bf16(
                    f"{p}.attn.wo_b",
                    col_slice=(
                        r * (full_o_lora // self.tp_size),
                        (r + 1) * (full_o_lora // self.tp_size),
                    ),
                    full_rows=self.hidden_size,
                    full_cols=full_o_lora,
                    use_nz=False,
                )
                if self._mxfp8_dense_enabled and (wo_b_raw.shape[1] % 64) == 0:
                    wo_b_mxfp8, wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                        wo_b_raw.contiguous()
                    )
                    wo_b_w = empty_bf16
                else:
                    wo_b_w = wo_b_raw.t()
                del wo_b_raw
            elif self.tp_size < self.o_groups:
                local_og = self.o_groups // self.tp_size
                wo_a_raw = _load_linear_bf16(
                    f"{p}.attn.wo_a",
                    row_slice=(
                        r * (full_o_lora // self.tp_size),
                        (r + 1) * (full_o_lora // self.tp_size),
                    ),
                    full_rows=full_o_lora,
                    full_cols=o_group_dim,
                    use_nz=False,
                )
                wo_a_3d = wo_a_raw.view(local_og, self.o_lora_rank, o_group_dim)
                if can_w8a8_wo_a:
                    grp_i8: list[tuple[torch.Tensor, torch.Tensor]] = []
                    for g in range(local_og):
                        wf = wo_a_3d[g].float()
                        sc_g = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        q_g = (
                            torch.round(wf / sc_g)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .contiguous()
                        )
                        grp_i8.append(
                            (
                                ascend_ops.cast_weight_nz(q_g, enable=nz).t(),
                                sc_g.squeeze(-1).to(torch.bfloat16).contiguous(),
                            )
                        )
                        del wf, sc_g, q_g
                    wo_a_i8_groups = tuple(grp_i8)
                    wo_a_w = empty_bf16
                elif self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                    if local_og <= 2:
                        wo_a_bd = torch.zeros(
                            (local_og * self.o_lora_rank, local_og * o_group_dim),
                            dtype=wo_a_3d.dtype,
                            device=self.device,
                        )
                        for g in range(local_og):
                            r0 = g * self.o_lora_rank
                            c0 = g * o_group_dim
                            wo_a_bd[r0 : r0 + self.o_lora_rank, c0 : c0 + o_group_dim].copy_(
                                wo_a_3d[g]
                            )
                        wo_a_mxfp8_groups = (ascend_ops.pack_mxfp8_dense_weight(wo_a_bd),)
                        del wo_a_bd
                    else:
                        wo_a_mxfp8_groups = tuple(
                            ascend_ops.pack_mxfp8_dense_weight(wo_a_3d[g].contiguous())
                            for g in range(local_og)
                        )
                    wo_a_w = empty_bf16
                else:
                    wo_a_nz_groups = tuple(
                        ascend_ops.cast_weight_nz(wo_a_3d[g].t().contiguous(), enable=nz)
                        for g in range(local_og)
                    )
                    wo_a_w = wo_a_nz_groups[0]
                del wo_a_raw, wo_a_3d
                wo_b_raw = _load_linear_bf16(
                    f"{p}.attn.wo_b",
                    col_slice=(
                        r * (full_o_lora // self.tp_size),
                        (r + 1) * (full_o_lora // self.tp_size),
                    ),
                    full_rows=self.hidden_size,
                    full_cols=full_o_lora,
                    use_nz=False,
                )
                if self._mxfp8_dense_enabled and (wo_b_raw.shape[1] % 64) == 0:
                    wo_b_mxfp8, wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                        wo_b_raw.contiguous()
                    )
                    wo_b_w = empty_bf16
                else:
                    wo_b_w = wo_b_raw.t()
                del wo_b_raw
            else:
                sub_per_group = self.tp_size // self.o_groups
                og = r // sub_per_group
                osub = r % sub_per_group
                wo_a_full_g = _load_linear_bf16(
                    f"{p}.attn.wo_a",
                    row_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                    full_rows=full_o_lora,
                    full_cols=o_group_dim,
                )
                wo_a_w = ascend_ops.cast_weight_nz(
                    wo_a_full_g[:, osub * local_q_dim : (osub + 1) * local_q_dim]
                    .t()
                    .contiguous(),
                    enable=nz,
                )
                wo_b_w = _load_linear_bf16(
                    f"{p}.attn.wo_b",
                    col_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                    full_rows=self.hidden_size,
                    full_cols=full_o_lora,
                    use_nz=False,
                ).t()

            can_w8a8_wq_kv = (
                can_w8a8_wq_kv_base and lid >= 1 and comp_w is None and eng_w is None
            )
            wq_a_raw = _load_linear_bf16(f"{p}.attn.wq_a", use_nz=False)
            wkv_raw = _load_linear_bf16(f"{p}.attn.wkv", use_nz=False)
            wq_kv_cat = torch.cat((wq_a_raw, wkv_raw), dim=0)
            del wq_a_raw, wkv_raw
            wq_kv_t: torch.Tensor | None = None
            wq_kv_i8: torch.Tensor | None = None
            wq_kv_i8_sc: torch.Tensor | None = None
            wq_kv_mxfp8: torch.Tensor | None = None
            wq_kv_mxfp8_sf: torch.Tensor | None = None
            if can_w8a8_wq_kv:
                wq_kv_f = wq_kv_cat.float()
                sc_qkv = wq_kv_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                q_qkv = (
                    torch.round(wq_kv_f / sc_qkv)
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                    .contiguous()
                )
                wq_kv_i8 = q_qkv.t()
                wq_kv_i8_sc = sc_qkv.squeeze(-1).to(torch.bfloat16).contiguous()
                del wq_kv_f, sc_qkv, q_qkv
            elif self._mxfp8_dense_enabled and (self.hidden_size % 64) == 0:
                wq_kv_mxfp8, wq_kv_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(wq_kv_cat)
            else:
                wq_kv_t = ascend_ops.cast_weight_nz(
                    wq_kv_cat.t().contiguous(),
                    enable=nz,
                )
            del wq_kv_cat
            wq_b_i8: torch.Tensor | None = None
            wq_b_i8_sc: torch.Tensor | None = None
            wq_b_mxfp8: torch.Tensor | None = None
            wq_b_mxfp8_sf: torch.Tensor | None = None
            if modelslim:
                q, scale = slim.read_channel(
                    _get_tensor, f"{p}.attn.wq_b", (r * local_q_dim, (r + 1) * local_q_dim)
                )
                wq_b_i8 = ascend_ops.cast_weight_nz(q.to(self.device), enable=nz).t()
                wq_b_i8_sc = scale.to(self.device, torch.bfloat16)
                wq_b_w = empty_bf16
            elif can_w8a8_wq_b:
                wq_b_raw = _load_linear_bf16(
                    f"{p}.attn.wq_b",
                    row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                    full_rows=full_q_dim,
                    full_cols=self.q_lora_rank,
                    use_nz=False,
                )
                wq_b_f = wq_b_raw.float()
                sc_wqb = wq_b_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                q_wqb = (
                    torch.round(wq_b_f / sc_wqb)
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                    .contiguous()
                )
                wq_b_i8 = ascend_ops.cast_weight_nz(q_wqb, enable=nz).t()
                wq_b_i8_sc = sc_wqb.squeeze(-1).to(torch.bfloat16).contiguous()
                wq_b_w = empty_bf16
                del wq_b_raw, wq_b_f, sc_wqb, q_wqb
            elif self._mxfp8_dense_enabled and (self.q_lora_rank % 64) == 0:
                wq_b_raw = _load_linear_bf16(
                    f"{p}.attn.wq_b",
                    row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                    full_rows=full_q_dim,
                    full_cols=self.q_lora_rank,
                    use_nz=False,
                )
                wq_b_mxfp8, wq_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(wq_b_raw)
                wq_b_w = empty_bf16
                del wq_b_raw
            else:
                wq_b_w = _load_linear_bf16(
                    f"{p}.attn.wq_b",
                    row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                    full_rows=full_q_dim,
                    full_cols=self.q_lora_rank,
                    pre_transpose=True,
                )

            self.layers.append(
                _AscendLayerWeights(
                    layer_id=lid,
                    arena_swa_layer_idx=lid,
                    compress_ratio=cr,
                    kv_src_idx=cur_kv_src,
                    attn_norm_weight=_get_tensor(f"{p}.attn_norm.weight")
                    .to(torch.bfloat16)
                    .to(self.device),
                    ffn_norm_weight=_get_tensor(f"{p}.ffn_norm.weight")
                    .to(torch.bfloat16)
                    .to(self.device),
                    hc_attn_fn_f32=(
                        _get_tensor(f"{p}.hc_attn_fn")
                        .to(torch.bfloat16)
                        .contiguous()
                        .to(self.device)
                        if (
                            self.ascend_cfg.enable_ascendc_ops
                            and (self.hc_mult * self.hidden_size) % 1024 == 0
                        )
                        else F.pad(
                            _get_tensor(f"{p}.hc_attn_fn").to(torch.bfloat16).t(),
                            (0, 8),
                        )
                        .contiguous()
                        .to(self.device)
                    ),
                    hc_attn_base_f32=_get_tensor(f"{p}.hc_attn_base")
                    .to(torch.float32)
                    .to(self.device),
                    hc_attn_scale_f32=_get_tensor(f"{p}.hc_attn_scale")
                    .to(torch.float32)
                    .to(self.device),
                    hc_ffn_fn_f32=(
                        _get_tensor(f"{p}.hc_ffn_fn")
                        .to(torch.bfloat16)
                        .contiguous()
                        .to(self.device)
                        if (
                            self.ascend_cfg.enable_ascendc_ops
                            and (self.hc_mult * self.hidden_size) % 1024 == 0
                        )
                        else F.pad(
                            _get_tensor(f"{p}.hc_ffn_fn").to(torch.bfloat16).t(),
                            (0, 8),
                        )
                        .contiguous()
                        .to(self.device)
                    ),
                    hc_ffn_base_f32=_get_tensor(f"{p}.hc_ffn_base")
                    .to(torch.float32)
                    .to(self.device),
                    hc_ffn_scale_f32=_get_tensor(f"{p}.hc_ffn_scale")
                    .to(torch.float32)
                    .to(self.device),
                    hc_attn_fn_kn_nd=F.pad(
                        _get_tensor(f"{p}.hc_attn_fn").to(torch.bfloat16).t(),
                        (0, 8),
                    )
                    .contiguous()
                    .to(self.device),
                    hc_ffn_fn_kn_nd=F.pad(
                        _get_tensor(f"{p}.hc_ffn_fn").to(torch.bfloat16).t(),
                        (0, 8),
                    )
                    .contiguous()
                    .to(self.device),
                    attn_sink_f32=_get_tensor(
                        f"{p}.attn.attn_sink",
                        row_slice=(r * self.local_heads, (r + 1) * self.local_heads),
                    )
                    .to(torch.float32)
                    .to(self.device),
                    wq_a_bf16=empty_bf16,
                    q_norm_weight=_get_tensor(f"{p}.attn.q_norm.weight")
                    .to(torch.bfloat16)
                    .to(self.device),
                    wq_b_bf16=wq_b_w,
                    wq_b_i8=wq_b_i8,
                    wq_b_i8_scale=wq_b_i8_sc,
                    wq_b_mxfp8=wq_b_mxfp8,
                    wq_b_mxfp8_sf=wq_b_mxfp8_sf,
                    wkv_bf16=empty_bf16,
                    wq_kv_t_bf16=wq_kv_t,
                    wq_kv_i8=wq_kv_i8,
                    wq_kv_i8_scale=wq_kv_i8_sc,
                    wq_kv_mxfp8=wq_kv_mxfp8,
                    wq_kv_mxfp8_sf=wq_kv_mxfp8_sf,
                    kv_norm_weight=_get_tensor(f"{p}.attn.kv_norm.weight")
                    .to(torch.bfloat16)
                    .to(self.device),
                    wo_a_bf16=wo_a_w,
                    wo_b_bf16=wo_b_w,
                    wo_a_i8_groups=wo_a_i8_groups,
                    wo_a_mxfp8_groups=wo_a_mxfp8_groups,
                    wo_b_mxfp8=wo_b_mxfp8,
                    wo_b_mxfp8_sf=wo_b_mxfp8_sf,
                    wo_a_nz_groups=wo_a_nz_groups,
                    gate_weight_f32=gate_w_nz,
                    gate_bias_f32=_get_tensor(f"{p}.ffn.gate.bias")
                    .to(torch.float32)
                    .to(self.device),
                    gate_bias_vl_f32=(
                        _get_tensor(f"{p}.ffn.gate.bias_vl").to(torch.float32).to(self.device)
                        if f"{p}.ffn.gate.bias_vl" in weight_map
                        else None
                    ),
                    shared_w13_bf16=shared_w13,
                    shared_w2_bf16=shared_w2,
                    shared_w13_sp_bf16=shared_w13_sp,
                    shared_w2_sp_bf16=shared_w2_sp,
                    experts_w13_bf16=None,
                    experts_w2_bf16=None,
                    experts_w13_packed=keep_w13_p,
                    experts_w13_scale=keep_w13_s,
                    experts_w2_packed=keep_w2_p,
                    experts_w2_scale=keep_w2_s,
                    top_k=self.num_experts_per_tok,
                    experts_w13_i8=w13_i8,
                    experts_w13_i8_scale=w13_i8_sc,
                    experts_w13_i8_scale_f32=w13_i8_sc_f32,
                    experts_w13_i8_offset=w13_i8_off,
                    experts_w2_i8=w2_i8,
                    experts_w2_i8_scale=w2_i8_sc,
                    experts_w2_i8_offset=w2_i8_off,
                    experts_w13_mxfp4_nz=w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=w2_mxfp4_sf,
                    mega_moe_w13_list=mm_w13_list,
                    mega_moe_w2_list=mm_w2_list,
                    mega_moe_w13_sc_i64_list=mm_w13_sc_i64,
                    mega_moe_w2_sc_i64_list=mm_w2_sc_i64,
                    mega_moe_b13_list=mm_b13_list,
                    mega_moe_b2_list=mm_b2_list,
                    cube_moe_w13_nz=cube_w13_nz,
                    cube_moe_w2_nz=cube_w2_nz,
                    cube_moe_w13_sc_f32=cube_w13_sc_f32,
                    cube_moe_w2_sc_f32=cube_w2_sc_f32,
                    shared_w13_i8=shared_w13_i8,
                    shared_w13_i8_scale=shared_w13_i8_sc,
                    shared_w2_i8=shared_w2_i8,
                    shared_w2_i8_scale=shared_w2_i8_sc,
                    compressor=comp_w,
                    indexer=idx_w,
                    engram=eng_w,
                )
            )

        if self.dspark_enabled and "mtp.0.main_proj.weight" in weight_map:
            d_exp_lo = self.dspark_expert_start_id
            d_exp_hi = self.dspark_expert_end_id
            d_n_loc = d_exp_hi - d_exp_lo
            d_exp_ipr = exp_ipr
            for stg in range(self.num_mtp_layers):
                mp = f"mtp.{stg}"
                draft13 = draft2 = None
                if modelslim:

                    def load_draft(mp: str, names: tuple[str, ...]) -> torch.Tensor:
                        weights = [
                            _get_tensor(f"{mp}.ffn.experts.{eid}.{name}.weight")
                            for eid in range(d_exp_lo, d_exp_hi)
                            for name in names
                        ]
                        if any(w.dtype != torch.bfloat16 for w in weights):
                            raise ValueError("ModelSlim DSpark experts must be BF16")
                        return (
                            torch.stack(weights)
                            .view(d_n_loc, -1, weights[0].shape[-1])
                            .to(self.device)
                        )

                    draft13 = load_draft(mp, ("w1", "w3"))
                    draft2 = load_draft(mp, ("w2",))
                else:
                    ew13_p_list = []
                    ew13_s_list = []
                    ew2_p_list = []
                    ew2_s_list = []
                    for eid in range(d_exp_lo, d_exp_hi):
                        ep = f"{mp}.ffn.experts.{eid}"
                        if full_ep_experts:
                            ew1_w = _get_tensor(f"{ep}.w1.weight")
                            ew1_s = _get_tensor(f"{ep}.w1.scale")
                            ew3_w = _get_tensor(f"{ep}.w3.weight")
                            ew3_s = _get_tensor(f"{ep}.w3.scale")
                            ew2_w = _get_tensor(f"{ep}.w2.weight")
                            ew2_s = _get_tensor(f"{ep}.w2.scale")
                        else:
                            ew1_w = _get_tensor(
                                f"{ep}.w1.weight", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew1_s = _get_tensor(
                                f"{ep}.w1.scale", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew3_w = _get_tensor(
                                f"{ep}.w3.weight", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew3_s = _get_tensor(
                                f"{ep}.w3.scale", row_slice=(r * ipr, (r + 1) * ipr)
                            )
                            ew2_w = _get_tensor(
                                f"{ep}.w2.weight", col_slice=(r * (ipr // 2), (r + 1) * (ipr // 2))
                            )
                            ew2_s = _get_tensor(
                                f"{ep}.w2.scale", col_slice=(r * (ipr // 32), (r + 1) * (ipr // 32))
                            )
                        ew13_p_list.append(torch.cat((ew1_w, ew3_w), dim=0))
                        ew13_s_list.append(torch.cat((ew1_s, ew3_s), dim=0))
                        ew2_p_list.append(ew2_w)
                        ew2_s_list.append(ew2_s)
                    dw13_p = torch.stack(ew13_p_list, dim=0).to(self.device)
                    dw13_s = torch.stack(ew13_s_list, dim=0).to(self.device)
                    dw2_p = torch.stack(ew2_p_list, dim=0).to(self.device)
                    dw2_s = torch.stack(ew2_s_list, dim=0).to(self.device)
                    dw13_p_u8 = dw13_p.view(torch.uint8).contiguous()
                    dw13_s_u8 = dw13_s.view(torch.uint8).contiguous()
                    dw2_p_u8 = dw2_p.view(torch.uint8).contiguous()
                    dw2_s_u8 = dw2_s.view(torch.uint8).contiguous()
                d_mm_w13_list: list[torch.Tensor] | None = None
                d_mm_w2_list: list[torch.Tensor] | None = None
                d_mm_w13_sc_i64: list[torch.Tensor] | None = None
                d_mm_w2_sc_i64: list[torch.Tensor] | None = None
                d_mm_b13_list: list[torch.Tensor] | None = None
                d_mm_b2_list: list[torch.Tensor] | None = None
                dw13_i8: torch.Tensor | None = None
                dw13_sc: torch.Tensor | None = None
                dw13_i8_sc_f32: torch.Tensor | None = None
                dw13_of: torch.Tensor | None = None
                dw2_i8: torch.Tensor | None = None
                dw2_sc: torch.Tensor | None = None
                dw2_of: torch.Tensor | None = None
                dw13_mxfp4_nz: torch.Tensor | None = None
                dw13_mxfp4_sf: torch.Tensor | None = None
                dw2_mxfp4_nz: torch.Tensor | None = None
                dw2_mxfp4_sf: torch.Tensor | None = None
                if modelslim:
                    if self._dspark_mega_moe_sym_buf is not None:
                        raise ValueError("ModelSlim BF16 draft experts require grouped matmul")
                elif self._dspark_mega_moe_sym_buf is not None and self._mega_mxfp4_enabled:
                    d_mm_w13_list = []
                    d_mm_w2_list = []
                    d_mm_w13_sc_i64 = []
                    d_mm_w2_sc_i64 = []
                    for e in range(d_n_loc):
                        w13_nz, sf13 = ascend_ops.pack_mega_moe_mxfp4_expert(
                            dw13_p_u8[e], dw13_s_u8[e]
                        )
                        w2_nz, sf2 = ascend_ops.pack_mega_moe_mxfp4_expert(
                            dw2_p_u8[e], dw2_s_u8[e]
                        )
                        d_mm_w13_list.append(w13_nz)
                        d_mm_w13_sc_i64.append(sf13)
                        d_mm_w2_list.append(w2_nz)
                        d_mm_w2_sc_i64.append(sf2)
                    del dw13_p, dw13_s, dw2_p, dw2_s, dw13_p_u8, dw13_s_u8, dw2_p_u8, dw2_s_u8
                elif self._gmm_mxfp4_enabled:
                    dw13_mxfp4_nz, dw13_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                        dw13_p_u8, dw13_s_u8
                    )
                    dw2_mxfp4_nz, dw2_mxfp4_sf = ascend_ops.pack_gmm_mxfp4_experts(
                        dw2_p_u8, dw2_s_u8
                    )
                    del dw13_p, dw13_s, dw2_p, dw2_s, dw13_p_u8, dw13_s_u8, dw2_p_u8, dw2_s_u8
                else:
                    dw13_i8 = torch.empty(
                        (d_n_loc, self.hidden_size, 2 * d_exp_ipr),
                        dtype=torch.int8,
                        device=self.device,
                    )
                    dw13_sc = torch.empty(
                        (d_n_loc, 2 * d_exp_ipr), dtype=torch.bfloat16, device=self.device
                    )
                    dw13_sc_f32 = torch.empty(
                        (d_n_loc, 2 * d_exp_ipr), dtype=torch.float32, device=self.device
                    )
                    dw13_of = torch.zeros(
                        (d_n_loc, 2 * d_exp_ipr), dtype=torch.bfloat16, device=self.device
                    )
                    dw2_i8 = torch.empty(
                        (d_n_loc, d_exp_ipr, self.hidden_size),
                        dtype=torch.int8,
                        device=self.device,
                    )
                    dw2_sc = torch.empty(
                        (d_n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                    )
                    dw2_of = torch.zeros(
                        (d_n_loc, self.hidden_size), dtype=torch.bfloat16, device=self.device
                    )
                    ext = (
                        ascend_ops.get_ascend_ops_extension()
                        if self.ascend_cfg.enable_ascendc_ops
                        else None
                    )
                    eids_all = torch.arange(d_n_loc, dtype=torch.int32, device=self.device)
                    if ext is not None:
                        tmp13 = torch.empty(
                            (d_n_loc, 2 * d_exp_ipr, self.hidden_size),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        tmp2 = torch.empty(
                            (d_n_loc, self.hidden_size, d_exp_ipr),
                            dtype=torch.bfloat16,
                            device=self.device,
                        )
                        ext.mxfp4_gather_dequant(dw13_p_u8, dw13_s_u8, eids_all, tmp13)
                        ext.mxfp4_gather_dequant(dw2_p_u8, dw2_s_u8, eids_all, tmp2)
                        d13 = tmp13.float()
                        d2 = tmp2.float()
                        del tmp13, tmp2
                    else:
                        d13 = ascend_ops.dequant_mxfp4_to_bf16(dw13_p_u8, dw13_s_u8).float()
                        d2 = ascend_ops.dequant_mxfp4_to_bf16(dw2_p_u8, dw2_s_u8).float()
                    dw13_i8_sc_f32 = dw13_sc_f32
                    if self._dspark_mega_moe_sym_buf is not None and self._mega_w4a8_enabled:
                        del dw13_i8, dw2_i8, dw13_sc, dw2_sc, dw13_sc_f32, dw13_of, dw2_of
                        dw13_i8 = dw2_i8 = dw13_sc = dw2_sc = dw13_i8_sc_f32 = None
                        dw13_of = dw2_of = None
                        dq13_s4, dsc13_s4 = ascend_ops.quant_per_row_mse_s4(d13)
                        dq2_s4, dsc2_s4 = ascend_ops.quant_per_row_mse_s4(d2)
                        d_mm_w13_list = []
                        d_mm_w2_list = []
                        d_mm_w13_sc_i64 = []
                        d_mm_w2_sc_i64 = []
                        d_mm_b13_list = []
                        d_mm_b2_list = []
                        for e in range(d_n_loc):
                            w13_pk, sc13_i64, b13_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                dq13_s4[e], dsc13_s4[e]
                            )
                            d_mm_w13_list.append(w13_pk)
                            d_mm_w13_sc_i64.append(sc13_i64)
                            d_mm_b13_list.append(b13_f)
                            w2_pk, sc2_i64, b2_f = ascend_ops.pack_mega_moe_w4a8_expert(
                                dq2_s4[e], dsc2_s4[e]
                            )
                            d_mm_w2_list.append(w2_pk)
                            d_mm_w2_sc_i64.append(sc2_i64)
                            d_mm_b2_list.append(b2_f)
                        del dq13_s4, dsc13_s4, dq2_s4, dsc2_s4
                    else:
                        sc13 = d13.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        dw13_i8.copy_(
                            torch.round(d13 / sc13)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .transpose(1, 2)
                            .contiguous()
                        )
                        dw13_sc.copy_(sc13.squeeze(-1).to(torch.bfloat16))
                        dw13_sc_f32.copy_(sc13.squeeze(-1))
                        sc2 = d2.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                        dw2_sc_f32: torch.Tensor | None = (
                            torch.empty(
                                (d_n_loc, self.hidden_size),
                                dtype=torch.float32,
                                device=self.device,
                            )
                            if self._dspark_mega_moe_sym_buf is not None
                            else None
                        )
                        dw2_i8.copy_(
                            torch.round(d2 / sc2)
                            .clamp(-127.0, 127.0)
                            .to(torch.int8)
                            .transpose(1, 2)
                            .contiguous()
                        )
                        dw2_sc.copy_(sc2.squeeze(-1).to(torch.bfloat16))
                        if dw2_sc_f32 is not None:
                            dw2_sc_f32.copy_(sc2.squeeze(-1))
                        if self._dspark_mega_moe_sym_buf is not None and dw2_sc_f32 is not None:
                            d_mm_w13_list = [
                                ascend_ops.cast_weight_nz(dw13_i8[e].clone(), enable=True)
                                for e in range(d_n_loc)
                            ]
                            d_mm_w2_list = [
                                ascend_ops.cast_weight_nz(dw2_i8[e].clone(), enable=True)
                                for e in range(d_n_loc)
                            ]
                            d_mm_w13_sc_i64 = [
                                dw13_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                                for e in range(d_n_loc)
                            ]
                            d_mm_w2_sc_i64 = [
                                dw2_sc_f32[e].clone().view(torch.int32).to(torch.int64)
                                for e in range(d_n_loc)
                            ]
                            del (
                                dw13_i8,
                                dw2_i8,
                                dw13_sc,
                                dw2_sc,
                                dw13_sc_f32,
                                dw2_sc_f32,
                                dw13_of,
                                dw2_of,
                            )
                            dw13_i8 = dw2_i8 = dw13_sc = dw2_sc = dw13_i8_sc_f32 = None
                            dw13_of = dw2_of = None
                        else:
                            dw13_i8 = ascend_ops.cast_weight_nz(dw13_i8, enable=nz)
                            dw2_i8 = ascend_ops.cast_weight_nz(dw2_i8, enable=nz)
                            if not nz or self._cube_moe_enabled:
                                dw13_i8_sc_f32 = None
                    del (
                        dw13_p,
                        dw13_s,
                        dw2_p,
                        dw2_s,
                        dw13_p_u8,
                        dw13_s_u8,
                        dw2_p_u8,
                        dw2_s_u8,
                        d13,
                        d2,
                    )

                m_sh_w13_i8: torch.Tensor | None = None
                m_sh_w13_i8_sc: torch.Tensor | None = None
                m_sh_w2_i8: torch.Tensor | None = None
                m_sh_w2_i8_sc: torch.Tensor | None = None
                m_gate_raw = (
                    _get_tensor(f"{mp}.ffn.gate.weight").to(torch.bfloat16).to(self.device)
                )
                m_gate_nz = ascend_ops.cast_weight_nz(m_gate_raw.contiguous(), enable=nz).t()
                m_sh_w13_sp: torch.Tensor | None = None
                m_sh_w2_sp: torch.Tensor | None = None
                if self._dspark_mega_moe_sym_buf is not None:
                    m_sh_w1_full = _load_linear_bf16(f"{mp}.ffn.shared_experts.w1", use_nz=False)
                    m_sh_w3_full = _load_linear_bf16(f"{mp}.ffn.shared_experts.w3", use_nz=False)
                    m_w13_f = torch.cat((m_sh_w1_full, m_sh_w3_full), dim=0).float()
                    m_sc13 = m_w13_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    m_q13 = (
                        torch.round(m_w13_f / m_sc13)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    m_sh_w13_i8 = m_q13.t()
                    m_sh_w13_i8_sc = m_sc13.squeeze(-1).to(torch.bfloat16).contiguous()
                    del m_sh_w1_full, m_sh_w3_full, m_w13_f, m_sc13, m_q13
                    m_sh_w2_f = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w2", use_nz=False
                    ).float()
                    m_sc2 = m_sh_w2_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    m_q2 = (
                        torch.round(m_sh_w2_f / m_sc2)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    m_sh_w2_i8 = ascend_ops.cast_weight_nz(m_q2, enable=nz).t()
                    m_sh_w2_i8_sc = m_sc2.squeeze(-1).to(torch.bfloat16).contiguous()
                    del m_sh_w2_f, m_sc2, m_q2
                    m_sh_w13 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    m_sh_w2 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                elif self._ep8_sp_moe_enabled:
                    m_sh_w1_full = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w1", use_nz=False
                    )
                    m_sh_w3_full = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w3", use_nz=False
                    )
                    m_sh_w2_full = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w2", use_nz=False
                    )
                    m_sh_w13 = ascend_ops.cast_weight_nz(
                        torch.cat(
                            (
                                m_sh_w1_full[r * ipr : (r + 1) * ipr],
                                m_sh_w3_full[r * ipr : (r + 1) * ipr],
                            ),
                            dim=0,
                        )
                        .t()
                        .contiguous(),
                        enable=nz,
                    )
                    m_sh_w2 = ascend_ops.cast_weight_nz(
                        m_sh_w2_full[:, r * ipr : (r + 1) * ipr].t().contiguous(),
                        enable=nz,
                    )
                    m_sh_w13_sp = ascend_ops.cast_weight_nz(
                        torch.cat((m_sh_w1_full, m_sh_w3_full), dim=0).t().contiguous(),
                        enable=nz,
                    )
                    m_sh_w2_sp = ascend_ops.cast_weight_nz(
                        m_sh_w2_full.t().contiguous(),
                        enable=nz,
                    )
                    del m_sh_w1_full, m_sh_w3_full, m_sh_w2_full
                else:
                    m_sh_w1 = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w1",
                        row_slice=(r * ipr, (r + 1) * ipr),
                        use_nz=False,
                    )
                    m_sh_w3 = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w3",
                        row_slice=(r * ipr, (r + 1) * ipr),
                        use_nz=False,
                    )
                    m_sh_w13 = ascend_ops.cast_weight_nz(
                        torch.cat((m_sh_w1, m_sh_w3), dim=0).t().contiguous(), enable=nz
                    )
                    m_sh_w2 = _load_linear_bf16(
                        f"{mp}.ffn.shared_experts.w2",
                        col_slice=(r * ipr, (r + 1) * ipr),
                        pre_transpose=True,
                    )
                # TP all-reduce must sum disjoint intermediate channels.
                if modelslim and (
                    m_sh_w13.shape != (self.hidden_size, 2 * ipr)
                    or m_sh_w2.shape != (ipr, self.hidden_size)
                ):
                    raise ValueError("ModelSlim DSpark shared expert must be TP-sharded")
                del m_gate_raw
                m_wo_a_nz_groups: tuple[torch.Tensor, ...] | None = None
                m_wo_a_i8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
                m_wo_a_mxfp8_groups: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
                m_wo_b_mxfp8: torch.Tensor | None = None
                m_wo_b_mxfp8_sf: torch.Tensor | None = None
                if self.tp_size == self.o_groups:
                    if self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                        m_wo_a_raw = _load_linear_bf16(
                            f"{mp}.attn.wo_a",
                            row_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                            use_nz=False,
                        )
                        m_wo_a_mxfp8_groups = (
                            ascend_ops.pack_mxfp8_dense_weight(m_wo_a_raw.contiguous()),
                        )
                        m_wo_a = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                        del m_wo_a_raw
                    else:
                        m_wo_a = _load_linear_bf16(
                            f"{mp}.attn.wo_a",
                            row_slice=(
                                r * (full_o_lora // self.tp_size),
                                (r + 1) * (full_o_lora // self.tp_size),
                            ),
                            full_rows=full_o_lora,
                            full_cols=o_group_dim,
                            pre_transpose=True,
                        )
                    m_wo_b_raw = _load_linear_bf16(
                        f"{mp}.attn.wo_b",
                        col_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=self.hidden_size,
                        full_cols=full_o_lora,
                        use_nz=False,
                    )
                    if self._mxfp8_dense_enabled and (m_wo_b_raw.shape[1] % 64) == 0:
                        m_wo_b_mxfp8, m_wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                            m_wo_b_raw.contiguous()
                        )
                        m_wo_b = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    else:
                        m_wo_b = m_wo_b_raw.t()
                    del m_wo_b_raw
                elif self.tp_size < self.o_groups:
                    local_og = self.o_groups // self.tp_size
                    m_wo_a_raw = _load_linear_bf16(
                        f"{mp}.attn.wo_a",
                        row_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                        use_nz=False,
                    )
                    m_wo_a_3d = m_wo_a_raw.view(local_og, self.o_lora_rank, o_group_dim)
                    if can_w8a8_wo_a:
                        m_grp_i8: list[tuple[torch.Tensor, torch.Tensor]] = []
                        for g in range(local_og):
                            m_wf = m_wo_a_3d[g].float()
                            m_scg = (
                                m_wf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                            )
                            m_qg = (
                                torch.round(m_wf / m_scg)
                                .clamp(-127.0, 127.0)
                                .to(torch.int8)
                                .contiguous()
                            )
                            m_grp_i8.append(
                                (
                                    ascend_ops.cast_weight_nz(m_qg, enable=nz).t(),
                                    m_scg.squeeze(-1).to(torch.bfloat16).contiguous(),
                                )
                            )
                            del m_wf, m_scg, m_qg
                        m_wo_a_i8_groups = tuple(m_grp_i8)
                        m_wo_a = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    elif self._mxfp8_dense_enabled and (o_group_dim % 64) == 0:
                        if local_og <= 2:
                            m_wo_a_bd = torch.zeros(
                                (local_og * self.o_lora_rank, local_og * o_group_dim),
                                dtype=m_wo_a_3d.dtype,
                                device=self.device,
                            )
                            for g in range(local_og):
                                r0 = g * self.o_lora_rank
                                c0 = g * o_group_dim
                                m_wo_a_bd[
                                    r0 : r0 + self.o_lora_rank, c0 : c0 + o_group_dim
                                ].copy_(m_wo_a_3d[g])
                            m_wo_a_mxfp8_groups = (
                                ascend_ops.pack_mxfp8_dense_weight(m_wo_a_bd),
                            )
                            del m_wo_a_bd
                        else:
                            m_wo_a_mxfp8_groups = tuple(
                                ascend_ops.pack_mxfp8_dense_weight(m_wo_a_3d[g].contiguous())
                                for g in range(local_og)
                            )
                        m_wo_a = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    else:
                        m_wo_a = m_wo_a_3d.transpose(1, 2).contiguous()
                        if nz:
                            m_wo_a_nz_groups = tuple(
                                ascend_ops.cast_weight_nz(m_wo_a[g].clone(), enable=True)
                                for g in range(local_og)
                            )
                    del m_wo_a_raw, m_wo_a_3d
                    m_wo_b_raw = _load_linear_bf16(
                        f"{mp}.attn.wo_b",
                        col_slice=(
                            r * (full_o_lora // self.tp_size),
                            (r + 1) * (full_o_lora // self.tp_size),
                        ),
                        full_rows=self.hidden_size,
                        full_cols=full_o_lora,
                        use_nz=False,
                    )
                    if self._mxfp8_dense_enabled and (m_wo_b_raw.shape[1] % 64) == 0:
                        m_wo_b_mxfp8, m_wo_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                            m_wo_b_raw.contiguous()
                        )
                        m_wo_b = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    else:
                        m_wo_b = m_wo_b_raw.t()
                    del m_wo_b_raw
                else:
                    sub_per_group = self.tp_size // self.o_groups
                    og = r // sub_per_group
                    osub = r % sub_per_group
                    m_wo_a_g = _load_linear_bf16(
                        f"{mp}.attn.wo_a",
                        row_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                        full_rows=full_o_lora,
                        full_cols=o_group_dim,
                    )
                    m_wo_a = ascend_ops.cast_weight_nz(
                        m_wo_a_g[:, osub * local_q_dim : (osub + 1) * local_q_dim]
                        .t()
                        .contiguous(),
                        enable=nz,
                    )
                    m_wo_b = _load_linear_bf16(
                        f"{mp}.attn.wo_b",
                        col_slice=(og * self.o_lora_rank, (og + 1) * self.o_lora_rank),
                        full_rows=self.hidden_size,
                        full_cols=full_o_lora,
                        use_nz=False,
                    ).t()
                m_wq_a_raw = _load_linear_bf16(f"{mp}.attn.wq_a", use_nz=False)
                m_wkv_raw = _load_linear_bf16(f"{mp}.attn.wkv", use_nz=False)
                m_wq_kv_cat = torch.cat((m_wq_a_raw, m_wkv_raw), dim=0)
                m_wq_kv_t: torch.Tensor | None = None
                m_wq_kv_i8: torch.Tensor | None = None
                m_wq_kv_i8_sc: torch.Tensor | None = None
                m_wq_kv_mxfp8: torch.Tensor | None = None
                m_wq_kv_mxfp8_sf: torch.Tensor | None = None
                if stg >= 1 and can_w8a8_wq_kv_base:
                    m_qkv_f = m_wq_kv_cat.float()
                    m_sc_qkv = (
                        m_qkv_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    )
                    m_q_qkv = (
                        torch.round(m_qkv_f / m_sc_qkv)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    m_wq_kv_i8 = m_q_qkv.t()
                    m_wq_kv_i8_sc = m_sc_qkv.squeeze(-1).to(torch.bfloat16).contiguous()
                    del m_qkv_f, m_sc_qkv, m_q_qkv
                elif self._mxfp8_dense_enabled and (self.hidden_size % 64) == 0:
                    m_wq_kv_mxfp8, m_wq_kv_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                        m_wq_kv_cat.contiguous()
                    )
                else:
                    m_wq_kv_t = ascend_ops.cast_weight_nz(
                        m_wq_kv_cat.t().contiguous(),
                        enable=nz,
                    )
                m_wkv_t = ascend_ops.cast_weight_nz(m_wkv_raw.t().contiguous(), enable=nz)
                del m_wq_a_raw, m_wkv_raw, m_wq_kv_cat
                m_wq_b_i8: torch.Tensor | None = None
                m_wq_b_i8_sc: torch.Tensor | None = None
                m_wq_b_mxfp8: torch.Tensor | None = None
                m_wq_b_mxfp8_sf: torch.Tensor | None = None
                if can_w8a8_wq_b:
                    m_wqb_raw = _load_linear_bf16(
                        f"{mp}.attn.wq_b",
                        row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                        full_rows=full_q_dim,
                        full_cols=self.q_lora_rank,
                        use_nz=False,
                    )
                    m_wqb_f = m_wqb_raw.float()
                    m_sc_wqb = (
                        m_wqb_f.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8) / 127.0
                    )
                    m_q_wqb = (
                        torch.round(m_wqb_f / m_sc_wqb)
                        .clamp(-127.0, 127.0)
                        .to(torch.int8)
                        .contiguous()
                    )
                    m_wq_b_i8 = ascend_ops.cast_weight_nz(m_q_wqb, enable=nz).t()
                    m_wq_b_i8_sc = m_sc_wqb.squeeze(-1).to(torch.bfloat16).contiguous()
                    m_wq_b_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    del m_wqb_raw, m_wqb_f, m_sc_wqb, m_q_wqb
                elif self._mxfp8_dense_enabled and (self.q_lora_rank % 64) == 0:
                    m_wqb_raw = _load_linear_bf16(
                        f"{mp}.attn.wq_b",
                        row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                        full_rows=full_q_dim,
                        full_cols=self.q_lora_rank,
                        use_nz=False,
                    )
                    m_wq_b_mxfp8, m_wq_b_mxfp8_sf = ascend_ops.pack_mxfp8_dense_weight(
                        m_wqb_raw.contiguous()
                    )
                    m_wq_b_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
                    del m_wqb_raw
                else:
                    m_wq_b_bf16 = _load_linear_bf16(
                        f"{mp}.attn.wq_b",
                        row_slice=(r * local_q_dim, (r + 1) * local_q_dim),
                        full_rows=full_q_dim,
                        full_cols=self.q_lora_rank,
                        pre_transpose=True,
                    )
                self.mtp_layers.append(
                    _AscendLayerWeights(
                        layer_id=self.num_layers + stg,
                        arena_swa_layer_idx=self.num_layers + stg,
                        compress_ratio=0,
                        kv_src_idx=-1,
                        attn_norm_weight=_get_tensor(f"{mp}.attn_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        ffn_norm_weight=_get_tensor(f"{mp}.ffn_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        hc_attn_fn_f32=(
                            _get_tensor(f"{mp}.hc_attn_fn")
                            .to(torch.bfloat16)
                            .contiguous()
                            .to(self.device)
                            if (
                                self.ascend_cfg.enable_ascendc_ops
                                and (self.hc_mult * self.hidden_size) % 1024 == 0
                            )
                            else F.pad(
                                _get_tensor(f"{mp}.hc_attn_fn").to(torch.bfloat16).t(),
                                (0, 8),
                            )
                            .contiguous()
                            .to(self.device)
                        ),
                        hc_attn_base_f32=_get_tensor(f"{mp}.hc_attn_base")
                        .to(torch.float32)
                        .to(self.device),
                        hc_attn_scale_f32=_get_tensor(f"{mp}.hc_attn_scale")
                        .to(torch.float32)
                        .to(self.device),
                        hc_ffn_fn_f32=(
                            _get_tensor(f"{mp}.hc_ffn_fn")
                            .to(torch.bfloat16)
                            .contiguous()
                            .to(self.device)
                            if (
                                self.ascend_cfg.enable_ascendc_ops
                                and (self.hc_mult * self.hidden_size) % 1024 == 0
                            )
                            else F.pad(
                                _get_tensor(f"{mp}.hc_ffn_fn").to(torch.bfloat16).t(),
                                (0, 8),
                            )
                            .contiguous()
                            .to(self.device)
                        ),
                        hc_ffn_base_f32=_get_tensor(f"{mp}.hc_ffn_base")
                        .to(torch.float32)
                        .to(self.device),
                        hc_ffn_scale_f32=_get_tensor(f"{mp}.hc_ffn_scale")
                        .to(torch.float32)
                        .to(self.device),
                        hc_attn_fn_kn_nd=F.pad(
                            _get_tensor(f"{mp}.hc_attn_fn").to(torch.bfloat16).t(),
                            (0, 8),
                        )
                        .contiguous()
                        .to(self.device),
                        hc_ffn_fn_kn_nd=F.pad(
                            _get_tensor(f"{mp}.hc_ffn_fn").to(torch.bfloat16).t(),
                            (0, 8),
                        )
                        .contiguous()
                        .to(self.device),
                        attn_sink_f32=_get_tensor(
                            f"{mp}.attn.attn_sink",
                            row_slice=(r * self.local_heads, (r + 1) * self.local_heads),
                        )
                        .to(torch.float32)
                        .to(self.device),
                        wq_a_bf16=torch.empty((0,), dtype=torch.bfloat16, device=self.device),
                        q_norm_weight=_get_tensor(f"{mp}.attn.q_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        wq_b_bf16=m_wq_b_bf16,
                        wkv_bf16=m_wkv_t,
                        kv_norm_weight=_get_tensor(f"{mp}.attn.kv_norm.weight")
                        .to(torch.bfloat16)
                        .to(self.device),
                        wo_a_bf16=m_wo_a,
                        wo_b_bf16=m_wo_b,
                        wq_kv_t_bf16=m_wq_kv_t,
                        wq_kv_i8=m_wq_kv_i8,
                        wq_kv_i8_scale=m_wq_kv_i8_sc,
                        wq_kv_mxfp8=m_wq_kv_mxfp8,
                        wq_kv_mxfp8_sf=m_wq_kv_mxfp8_sf,
                        wq_b_i8=m_wq_b_i8,
                        wq_b_i8_scale=m_wq_b_i8_sc,
                        wq_b_mxfp8=m_wq_b_mxfp8,
                        wq_b_mxfp8_sf=m_wq_b_mxfp8_sf,
                        wo_a_i8_groups=m_wo_a_i8_groups,
                        wo_a_mxfp8_groups=m_wo_a_mxfp8_groups,
                        wo_b_mxfp8=m_wo_b_mxfp8,
                        wo_b_mxfp8_sf=m_wo_b_mxfp8_sf,
                        wo_a_nz_groups=m_wo_a_nz_groups,
                        gate_weight_f32=m_gate_nz,
                        gate_bias_f32=_get_tensor(f"{mp}.ffn.gate.bias")
                        .to(torch.float32)
                        .to(self.device),
                        shared_w13_bf16=m_sh_w13,
                        shared_w2_bf16=m_sh_w2,
                        shared_w13_sp_bf16=m_sh_w13_sp,
                        shared_w2_sp_bf16=m_sh_w2_sp,
                        shared_w13_i8=m_sh_w13_i8,
                        shared_w13_i8_scale=m_sh_w13_i8_sc,
                        shared_w2_i8=m_sh_w2_i8,
                        shared_w2_i8_scale=m_sh_w2_i8_sc,
                        experts_w13_bf16=draft13,
                        experts_w2_bf16=draft2,
                        experts_w13_packed=None,
                        experts_w13_scale=None,
                        experts_w2_packed=None,
                        experts_w2_scale=None,
                        top_k=self.dspark_top_k,
                        experts_w13_i8=dw13_i8,
                        experts_w13_i8_scale=dw13_sc,
                        experts_w13_i8_scale_f32=dw13_i8_sc_f32,
                        experts_w13_i8_offset=dw13_of,
                        experts_w2_i8=dw2_i8,
                        experts_w2_i8_scale=dw2_sc,
                        experts_w2_i8_offset=dw2_of,
                        experts_w13_mxfp4_nz=dw13_mxfp4_nz,
                        experts_w13_mxfp4_sf=dw13_mxfp4_sf,
                        experts_w2_mxfp4_nz=dw2_mxfp4_nz,
                        experts_w2_mxfp4_sf=dw2_mxfp4_sf,
                        mega_moe_w13_list=d_mm_w13_list,
                        mega_moe_w2_list=d_mm_w2_list,
                        mega_moe_w13_sc_i64_list=d_mm_w13_sc_i64,
                        mega_moe_w2_sc_i64_list=d_mm_w2_sc_i64,
                        mega_moe_b13_list=d_mm_b13_list,
                        mega_moe_b2_list=d_mm_b2_list,
                    )
                )
            if self.mtp_layers:
                wkv_cat_nk = torch.cat(
                    [
                        _load_linear_bf16(f"mtp.{s}.attn.wkv", use_nz=False)
                        for s in range(len(self.mtp_layers))
                    ],
                    dim=0,
                )
                if (
                    self._mxfp8_dense_enabled
                    and (int(wkv_cat_nk.shape[0]) % 32) == 0
                    and (int(wkv_cat_nk.shape[1]) % 64) == 0
                ):
                    (
                        self.mtp_wkv_fused_mxfp8,
                        self.mtp_wkv_fused_mxfp8_sf,
                    ) = ascend_ops.pack_mxfp8_dense_weight(wkv_cat_nk)
                    self.mtp_wkv_fused_bf16 = None
                else:
                    self.mtp_wkv_fused_bf16 = ascend_ops.cast_weight_nz(
                        wkv_cat_nk.t().contiguous(),
                        enable=nz,
                    )
                del wkv_cat_nk
            if (
                self._mxfp8_dense_enabled
                and (self.hidden_size % 32) == 0
                and ((len(self.dspark_target_layers) * self.hidden_size) % 64) == 0
            ):
                main_proj_nk = _load_linear_bf16("mtp.0.main_proj", use_nz=False)
                (
                    self.dspark_main_proj_mxfp8,
                    self.dspark_main_proj_mxfp8_sf,
                ) = ascend_ops.pack_mxfp8_dense_weight(main_proj_nk)
                del main_proj_nk
                self.dspark_main_proj_bf16 = torch.empty(
                    (0, 0), dtype=torch.bfloat16, device=self.device
                )
            else:
                self.dspark_main_proj_bf16 = _load_linear_bf16(
                    "mtp.0.main_proj", pre_transpose=True
                )
            self.dspark_main_norm_weight = (
                _get_tensor("mtp.0.main_norm.weight").to(torch.bfloat16).to(self.device)
            )
            last_m = f"mtp.{self.num_mtp_layers - 1}"
            self.dspark_final_norm_weight = (
                _get_tensor(f"{last_m}.norm.weight").to(torch.bfloat16).to(self.device)
            )
            self.dspark_markov_embed_bf16 = (
                _get_tensor(f"{last_m}.markov_head.embed.weight")
                .to(torch.bfloat16)
                .to(self.device)
            )
            self.dspark_markov_head_bf16_t = (
                _get_tensor(
                    f"{last_m}.markov_head.head.weight",
                    row_slice=(r * self.vocab_per_rank, (r + 1) * self.vocab_per_rank),
                )
                .to(torch.bfloat16)
                .contiguous()
                .to(self.device)
                .t()
            )
    finally:
        shards.clear()
