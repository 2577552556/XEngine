# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Checkpoint-native `DFly2` block-parallel speculative drafter for `Hy4-flash` (`sm_120`).

Implements Tencent's AngelSpec `DFly2` (`model.dfly_layers.*`) with zero extra KV memory:
- Slot-0 `mtp_fusion` (`anchors + gate * eh_proj(cat(enorm(anchors), hnorm(target_hidden)))`)
- `5` single-stream dense FP8/BF16 MLA draft layers sharing target `indexed_kv_cache` and
  `CompressedIndexer` recalled token indices (`dfly_target_kv_layers = [25, 29, 33, 37, 41]`)
- Sequential `hidden_correction` (`hidden + down_proj(silu(gate(cat)) * up(cat))`) + shared
  TP-8 `lm_head` greedy token proposal, captured in bucketed CUDA Graphs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from evokernels.sm120.hy4_ops import (
    HY4_MLA_DECODE_SPLITS,
    hy4_apply_interleaved_rope_inplace,
    hy4_clamped_swiglu,
    hy4_dfly_mla_sink_forward,
    hy4_linear_fp8_or_bf16,
    hy4_rmsnorm,
)
from xengine_worker.shm_bridge import DECODE_GRAPH_BUCKETS, select_decode_bucket
from xengine_worker.spec_decode import VerifiedSequence


@dataclass
class Hy4DFly2FusionWeights:
    enorm_w: torch.Tensor
    hnorm_w: torch.Tensor
    eh_proj_w: torch.Tensor
    eh_proj_s: torch.Tensor | None
    gate: torch.Tensor


@dataclass
class Hy4DFly2CorrectionWeights:
    hidden_norm_w: torch.Tensor
    embed_norm_w: torch.Tensor
    fused_gate_up_w: torch.Tensor
    fused_gate_up_s: torch.Tensor | None
    down_proj_w: torch.Tensor
    down_proj_s: torch.Tensor | None
    inter_local: int


@dataclass
class Hy4DFly2LayerWeights:
    target_kv_pool_idx: int
    snapshot_slot: int
    local_heads: int
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    q_a_proj: torch.Tensor
    q_a_norm: torch.Tensor
    q_b_proj: torch.Tensor
    q_b_scale: torch.Tensor | None
    kv_a_proj: torch.Tensor
    kv_a_norm: torch.Tensor
    fused_qa_kva: torch.Tensor
    w_uk: torch.Tensor
    w_uv: torch.Tensor
    linear_gate: torch.Tensor
    linear_gate_scale: torch.Tensor | None
    o_proj: torch.Tensor
    o_proj_scale: torch.Tensor | None
    sinks: torch.Tensor
    post_proj_norm: torch.Tensor | None
    mlp_gate_up: torch.Tensor
    mlp_gate_up_scale: torch.Tensor | None
    mlp_down: torch.Tensor
    mlp_down_scale: torch.Tensor | None
    mlp_inter_local: int


class Hy4DFly2Drafter:
    """Zero-KV-overhead CUDA-Graphed `DFly2` drafter bound to `Hy4FlashStepRunner`."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.device: torch.device = runner.device
        self.cfg = runner.config
        self.num_draft_tokens: int = int(runner.num_spec_tokens)
        self.query_width: int = self.num_draft_tokens + 1
        self.mask_token_id: int = int(self.cfg.dfly_mask_token_id)

        if self.cfg.dfly_num_hidden_layers <= 0:
            raise ValueError(
                f"Checkpoint at {runner.model_dir} has dfly_num_hidden_layers=0; cannot run spec_method=dfly2"
            )

        self.fusion: Hy4DFly2FusionWeights
        self.correction: Hy4DFly2CorrectionWeights
        self.final_norm_w: torch.Tensor
        self.conf_proj_w: torch.Tensor | None = None
        self.conf_proj_b: torch.Tensor | None = None
        self.layers: list[Hy4DFly2LayerWeights] = []
        self._load_dfly_weights()

        max_draft_rows = min(max(256, runner.max_step_tokens), runner.max_workspace_rows)
        self.draft_buckets: list[int] = [
            b
            for b in DECODE_GRAPH_BUCKETS
            if b <= runner.max_graph_bucket and b * self.query_width <= max_draft_rows
        ]
        if not self.draft_buckets:
            self.draft_buckets = [1]
        self.max_draft_batch: int = self.draft_buckets[-1]
        max_b = self.max_draft_batch
        max_rows = max_b * self.query_width
        H = self.cfg.hidden_size
        max_lh = max(lw.local_heads for lw in self.layers)
        max_mlp_inter = max(lw.mlp_inter_local for lw in self.layers)

        # Pinned CPU -> GPU staging for per-step draft batch metadata:
        self.input_ids_cpu = torch.full((max_rows,), self.mask_token_id, dtype=torch.int32, pin_memory=True)
        self.positions_cpu = torch.zeros((max_rows,), dtype=torch.int64, pin_memory=True)
        self.anchors_cpu = torch.zeros((max_b,), dtype=torch.int32, pin_memory=True)
        self.slots_cpu = torch.full((max_b,), runner.dummy_slot, dtype=torch.int32, pin_memory=True)
        self.active_cpu = torch.zeros((max_b,), dtype=torch.int32, pin_memory=True)
        self.src_idx_cpu = torch.zeros((max_b,), dtype=torch.int64, pin_memory=True)

        self.input_ids_gpu = torch.full((max_rows,), self.mask_token_id, dtype=torch.int32, device=self.device)
        self.positions_gpu = torch.zeros((max_rows,), dtype=torch.int64, device=self.device)
        self.anchors_gpu = torch.zeros((max_b,), dtype=torch.int32, device=self.device)
        self.slots_gpu = torch.full((max_b,), runner.dummy_slot, dtype=torch.int32, device=self.device)
        self.active_gpu = torch.zeros((max_b,), dtype=torch.int32, device=self.device)
        self.src_idx_gpu = torch.zeros((max_b,), dtype=torch.int64, device=self.device)
        self.target_hidden_gpu = torch.zeros((max_b, H), dtype=torch.bfloat16, device=self.device)
        self.sparse_past_gpu = torch.full(
            (len(self.layers), max_b, self.cfg.index_topk), -1, dtype=torch.int32, device=self.device
        )

        # Static forward workspaces (zero allocations during CUDA Graph capture/replay):
        self.hidden_buf = torch.zeros((max_rows, H), dtype=torch.bfloat16, device=self.device)
        self.normed_buf = torch.zeros((max_rows, H), dtype=torch.bfloat16, device=self.device)
        self.fusion_cat_buf = torch.zeros((max_b, 2 * H), dtype=torch.bfloat16, device=self.device)
        self.fusion_out_buf = torch.zeros((max_b, H), dtype=torch.bfloat16, device=self.device)

        self.fused_qa_kva_buf = torch.zeros(
            (max_rows, self.cfg.q_lora_rank + self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.q_a_buf = torch.zeros((max_rows, self.cfg.q_lora_rank), dtype=torch.bfloat16, device=self.device)
        self.q_b_buf = torch.zeros(
            (max_rows, max_lh * (self.cfg.qk_nope_head_dim + self.cfg.qk_rope_head_dim)),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.kv_a_buf = torch.zeros(
            (max_rows, self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.draft_k_lat_buf = torch.zeros(
            (max_rows, self.cfg.kv_lora_rank), dtype=torch.bfloat16, device=self.device
        )
        self.draft_k_rot_buf = torch.zeros(
            (max_rows, 1, self.cfg.qk_rope_head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.gate_buf = torch.zeros(
            (max_rows, max_lh * self.cfg.v_head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.out_lat_buf = torch.zeros(
            (max_rows, max_lh, self.cfg.kv_lora_rank), dtype=torch.bfloat16, device=self.device
        )
        self.split_ml_buf = torch.zeros(
            (max_rows, max_lh, HY4_MLA_DECODE_SPLITS, 2), dtype=torch.float32, device=self.device
        )
        self.split_o_buf = torch.zeros(
            (max_rows, max_lh, HY4_MLA_DECODE_SPLITS, self.cfg.kv_lora_rank),
            dtype=torch.float32,
            device=self.device,
        )
        self.sub_local_buf = torch.zeros((max_rows, H), dtype=torch.bfloat16, device=self.device)
        self.sub_red_buf = torch.zeros((max_rows, H), dtype=torch.bfloat16, device=self.device)
        self.mlp_gu_buf = torch.zeros((max_rows, 2 * max_mlp_inter), dtype=torch.bfloat16, device=self.device)
        self.mlp_inter_buf = torch.zeros((max_rows, max_mlp_inter), dtype=torch.bfloat16, device=self.device)

        max_fp8_k = max(H, self.cfg.q_lora_rank, max_lh * self.cfg.v_head_dim, max_mlp_inter, 2 * H, 128)
        self.fp8_q_buf = torch.zeros((max_rows, max_fp8_k), dtype=torch.float8_e4m3fn, device=self.device)
        self.fp8_s_buf = torch.zeros((max_rows, (max_fp8_k + 127) // 128), dtype=torch.float32, device=self.device)

        self.corr_cat_buf = torch.zeros((max_b, 2 * H), dtype=torch.bfloat16, device=self.device)
        self.corr_gu_buf = torch.zeros(
            (max_b, 2 * self.correction.inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.corr_inter_buf = torch.zeros(
            (max_b, self.correction.inter_local), dtype=torch.bfloat16, device=self.device
        )
        self.corr_local_buf = torch.zeros((max_b, H), dtype=torch.bfloat16, device=self.device)
        self.corr_red_buf = torch.zeros((max_b, H), dtype=torch.bfloat16, device=self.device)
        self.corr_out_buf = torch.zeros((max_b, H), dtype=torch.bfloat16, device=self.device)

        self.step_logits_buf = torch.zeros(
            (max_b, runner.vocab_per_rank), dtype=torch.bfloat16, device=self.device
        )
        self.step_max_vals_buf = torch.zeros((max_b, 2), dtype=torch.float32, device=self.device)
        self.step_max_ids_buf = torch.zeros((max_b, 2), dtype=torch.int32, device=self.device)
        self.draft_out_tokens_gpu = torch.zeros(
            (self.num_draft_tokens, max_b, 2), dtype=torch.int32, device=self.device
        )
        self.draft_out_lps_gpu = torch.zeros(
            (self.num_draft_tokens, max_b, 2), dtype=torch.int32, device=self.device
        )
        self.draft_out_batch_gpu = torch.zeros(
            (max(runner.max_seqs, max_b), self.num_draft_tokens), dtype=torch.int32, device=self.device
        )
        self.draft_out_tokens_cpu = torch.zeros(
            (max(runner.max_seqs, max_b), self.num_draft_tokens), dtype=torch.int32, pin_memory=True
        )
        self.draft_done_event = torch.cuda.Event()

        self.dfly_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.dfly_sparse_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def _load_dfly_weights(self) -> None:
        from xengine_worker.models.hy4_flash_sm120 import _Hy4SafetensorReader

        reader = _Hy4SafetensorReader(self.runner.model_dir)
        try:
            cfg = self.cfg
            pfx = "model.dfly_layers"
            enorm_w = reader.get_slice(f"{pfx}.mtp_fusion.enorm.weight")[:].to(self.device, torch.bfloat16).contiguous()
            hnorm_w = reader.get_slice(f"{pfx}.mtp_fusion.hnorm.weight")[:].to(self.device, torch.bfloat16).contiguous()
            eh_w, eh_s = self.runner._load_linear_shard(
                reader, (f"{pfx}.mtp_fusion.eh_proj.weight",), shard_mode="rep"
            )
            gate_w = reader.get_slice(f"{pfx}.mtp_fusion.gate")[:].to(self.device, torch.bfloat16).contiguous()
            self.fusion = Hy4DFly2FusionWeights(
                enorm_w=enorm_w, hnorm_w=hnorm_w, eh_proj_w=eh_w, eh_proj_s=eh_s, gate=gate_w
            )

            self.final_norm_w = (
                reader.get_slice(f"{pfx}.final_norm.weight")[:].to(self.device, torch.bfloat16).contiguous()
            )
            hc_hn = (
                reader.get_slice(f"{pfx}.hidden_correction.hidden_norm.weight")[:]
                .to(self.device, torch.bfloat16)
                .contiguous()
            )
            hc_en = (
                reader.get_slice(f"{pfx}.hidden_correction.embed_norm.weight")[:]
                .to(self.device, torch.bfloat16)
                .contiguous()
            )
            hc_g, hc_gs = self.runner._load_linear_shard(
                reader, (f"{pfx}.hidden_correction.gate_proj.weight",), shard_mode="col"
            )
            hc_u, hc_us = self.runner._load_linear_shard(
                reader, (f"{pfx}.hidden_correction.up_proj.weight",), shard_mode="col"
            )
            hc_d, hc_ds = self.runner._load_linear_shard(
                reader, (f"{pfx}.hidden_correction.down_proj.weight",), shard_mode="row"
            )
            hc_gu = torch.cat((hc_g, hc_u), dim=0).contiguous()
            hc_gus = (
                torch.cat((hc_gs, hc_us), dim=0).contiguous()
                if hc_gs is not None and hc_us is not None
                else None
            )
            self.correction = Hy4DFly2CorrectionWeights(
                hidden_norm_w=hc_hn,
                embed_norm_w=hc_en,
                fused_gate_up_w=hc_gu,
                fused_gate_up_s=hc_gus,
                down_proj_w=hc_d,
                down_proj_s=hc_ds,
                inter_local=hc_g.shape[0],
            )
            if reader.has_key(f"{pfx}.confidence_head.proj.weight"):
                self.conf_proj_w = (
                    reader.get_slice(f"{pfx}.confidence_head.proj.weight")[:]
                    .to(self.device, torch.bfloat16)
                    .contiguous()
                )
                if reader.has_key(f"{pfx}.confidence_head.proj.bias"):
                    self.conf_proj_b = (
                        reader.get_slice(f"{pfx}.confidence_head.proj.bias")[:]
                        .to(self.device, torch.bfloat16)
                        .contiguous()
                    )

            local_heads = cfg.num_attention_heads // self.runner.world_size
            h_lo = self.runner.rank * local_heads
            h_hi = (self.runner.rank + 1) * local_heads
            unique_idx_layers = list(dict.fromkeys(cfg.dfly_target_index_layers))

            for d in range(cfg.dfly_num_hidden_layers):
                lp = f"{pfx}.{d}"
                target_kv_l = cfg.dfly_target_kv_layers[d]
                target_idx_l = cfg.dfly_target_index_layers[d]
                target_aw = self.runner.layers[target_kv_l].attn
                if not target_aw.is_indexed:
                    raise ValueError(f"DFly2 target KV layer {target_kv_l} must be indexed_attention")
                snap_slot = unique_idx_layers.index(target_idx_l)

                in_norm = reader.get_slice(f"{lp}.input_layernorm.weight")[:].to(self.device, torch.bfloat16).contiguous()
                pa_norm = (
                    reader.get_slice(f"{lp}.post_attention_layernorm.weight")[:]
                    .to(self.device, torch.bfloat16)
                    .contiguous()
                )
                q_a, _ = self.runner._load_linear_shard(reader, (f"{lp}.self_attn.q_a_proj.weight",), shard_mode="rep")
                q_a_n = (
                    reader.get_slice(f"{lp}.self_attn.q_a_layernorm.weight")[:]
                    .to(self.device, torch.bfloat16)
                    .contiguous()
                )
                q_b, q_b_s = self.runner._load_linear_shard(
                    reader, (f"{lp}.self_attn.q_b_proj.weight",), shard_mode="col"
                )
                kv_a, _ = self.runner._load_linear_shard(
                    reader, (f"{lp}.self_attn.kv_a_proj_with_mqa.weight",), shard_mode="rep"
                )
                kv_a_n = (
                    reader.get_slice(f"{lp}.self_attn.kv_a_layernorm.weight")[:]
                    .to(self.device, torch.bfloat16)
                    .contiguous()
                )
                kv_b_local, _ = self.runner._load_linear_shard(
                    reader, (f"{lp}.self_attn.kv_b_proj.weight",), shard_mode="col"
                )
                kv_b_heads = kv_b_local.view(
                    local_heads, cfg.qk_nope_head_dim + cfg.v_head_dim, cfg.kv_lora_rank
                )
                w_uk = kv_b_heads[:, : cfg.qk_nope_head_dim, :].contiguous()
                w_uv = kv_b_heads[:, cfg.qk_nope_head_dim :, :].contiguous()

                lg_w, lg_s = self.runner._load_linear_shard(
                    reader,
                    (f"{lp}.self_attn.linear_gate.weight", f"{lp}.self_attn.gate_proj.weight"),
                    shard_mode="col",
                )
                o_w, o_s = self.runner._load_linear_shard(
                    reader, (f"{lp}.self_attn.o_proj.weight",), shard_mode="row"
                )
                sinks_sl = reader.get_slice(
                    f"{lp}.self_attn.learnable_sink_param", f"{lp}.self_attn.sinks"
                )
                sinks = sinks_sl[h_lo:h_hi].to(self.device, torch.float32).contiguous()
                pp_norm = (
                    reader.get_slice(f"{lp}.self_attn.post_proj_norm.weight")[:]
                    .to(self.device, torch.bfloat16)
                    .contiguous()
                    if reader.has_key(f"{lp}.self_attn.post_proj_norm.weight")
                    else None
                )

                mg_w, mg_s = self.runner._load_linear_shard(
                    reader, (f"{lp}.mlp.gate_proj.weight",), shard_mode="col"
                )
                mu_w, mu_s = self.runner._load_linear_shard(
                    reader, (f"{lp}.mlp.up_proj.weight",), shard_mode="col"
                )
                md_w, md_s = self.runner._load_linear_shard(
                    reader, (f"{lp}.mlp.down_proj.weight",), shard_mode="row"
                )
                m_gu = torch.cat((mg_w, mu_w), dim=0).contiguous()
                m_gus = (
                    torch.cat((mg_s, mu_s), dim=0).contiguous()
                    if mg_s is not None and mu_s is not None
                    else None
                )

                self.layers.append(
                    Hy4DFly2LayerWeights(
                        target_kv_pool_idx=target_aw.pool_idx,
                        snapshot_slot=snap_slot,
                        local_heads=local_heads,
                        input_norm=in_norm,
                        post_attn_norm=pa_norm,
                        q_a_proj=q_a,
                        q_a_norm=q_a_n,
                        q_b_proj=q_b,
                        q_b_scale=q_b_s,
                        kv_a_proj=kv_a,
                        kv_a_norm=kv_a_n,
                        fused_qa_kva=torch.cat((q_a, kv_a), dim=0).contiguous(),
                        w_uk=w_uk,
                        w_uv=w_uv,
                        linear_gate=lg_w,
                        linear_gate_scale=lg_s,
                        o_proj=o_w,
                        o_proj_scale=o_s,
                        sinks=sinks,
                        post_proj_norm=pp_norm,
                        mlp_gate_up=m_gu,
                        mlp_gate_up_scale=m_gus,
                        mlp_down=md_w,
                        mlp_down_scale=md_s,
                        mlp_inter_local=mg_w.shape[0],
                    )
                )
        finally:
            reader.close()

    def _run_draft_bucket_forward(self, bucket: int, *, use_sparse_past: bool = False) -> None:
        cfg = self.cfg
        eps = cfg.rms_norm_eps
        H = cfg.hidden_size
        W = self.query_width
        rows = bucket * W
        sm_scale = (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) ** (-0.5)

        tok_ids = self.input_ids_gpu[:rows].long()
        pos_i64 = self.positions_gpu[:rows]
        hidden = self.hidden_buf[:rows]
        hidden.copy_(self.runner.embed_weight[tok_ids])

        # Slot-0 MTP Fusion (`anchors + gate * eh_proj(cat(enorm(anchors), hnorm(target_hidden)))`):
        anchors_emb = hidden.view(bucket, W, H)[:, 0].contiguous()
        f_cat = self.fusion_cat_buf[:bucket]
        hy4_rmsnorm(anchors_emb, self.fusion.enorm_w, eps=eps, out=f_cat[:, :H], num_valid_rows=bucket)
        hy4_rmsnorm(
            self.target_hidden_gpu[:bucket],
            self.fusion.hnorm_w,
            eps=eps,
            out=f_cat[:, H:],
            num_valid_rows=bucket,
        )
        fused_eh = hy4_linear_fp8_or_bf16(
            f_cat,
            self.fusion.eh_proj_w,
            self.fusion.eh_proj_s,
            out=self.fusion_out_buf[:bucket],
            num_valid_rows=bucket,
            act_q_buf=self.fp8_q_buf,
            act_s_buf=self.fp8_s_buf,
        )
        hidden.view(bucket, W, H)[:, 0].copy_(anchors_emb + self.fusion.gate * fused_eh)

        normed = self.normed_buf[:rows]
        for d_idx, lw in enumerate(self.layers):
            lh = lw.local_heads
            hy4_rmsnorm(hidden, lw.input_norm, eps=eps, out=normed, num_valid_rows=rows)

            gate_flat = hy4_linear_fp8_or_bf16(
                normed,
                lw.linear_gate,
                lw.linear_gate_scale,
                out=self.gate_buf[:rows, : lh * cfg.v_head_dim],
                num_valid_rows=rows,
                act_q_buf=self.fp8_q_buf,
                act_s_buf=self.fp8_s_buf,
            )
            q_kv_a = hy4_linear_fp8_or_bf16(
                normed,
                lw.fused_qa_kva,
                out=self.fused_qa_kva_buf[:rows],
                num_valid_rows=rows,
            )
            q_a_raw = q_kv_a[:, : cfg.q_lora_rank].contiguous()
            kv_a = q_kv_a[:, cfg.q_lora_rank :]
            q_resid = hy4_rmsnorm(
                q_a_raw, lw.q_a_norm, eps=eps, out=self.q_a_buf[:rows], num_valid_rows=rows
            )
            q_b_flat = hy4_linear_fp8_or_bf16(
                q_resid,
                lw.q_b_proj,
                lw.q_b_scale,
                out=self.q_b_buf[:rows, : lh * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)],
                num_valid_rows=rows,
                act_q_buf=self.fp8_q_buf,
                act_s_buf=self.fp8_s_buf,
            )
            q_heads = q_b_flat.view(rows, lh, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
            q_nope = q_heads[:, :, : cfg.qk_nope_head_dim]
            q_rot = q_heads[:, :, cfg.qk_nope_head_dim :].contiguous()

            dk_lat = hy4_rmsnorm(
                kv_a[:, : cfg.kv_lora_rank].contiguous(),
                lw.kv_a_norm,
                eps=eps,
                out=self.draft_k_lat_buf[:rows],
                num_valid_rows=rows,
            )
            dk_rot = self.draft_k_rot_buf[:rows]
            dk_rot.copy_(kv_a[:, cfg.kv_lora_rank :].view(rows, 1, cfg.qk_rope_head_dim))

            hy4_apply_interleaved_rope_inplace(q_rot, pos_i64, self.runner.indexed_inv_freq, num_valid_rows=rows)
            hy4_apply_interleaved_rope_inplace(dk_rot, pos_i64, self.runner.indexed_inv_freq, num_valid_rows=rows)

            q_lat = torch.einsum("thd,hdk->thk", q_nope, lw.w_uk)
            out_lat = hy4_dfly_mla_sink_forward(
                q_lat,
                q_rot,
                self.runner.indexed_kv_cache[lw.target_kv_pool_idx],
                dk_lat,
                dk_rot,
                self.runner.page_table_gpu,
                lw.sinks,
                self.anchors_gpu[:bucket],
                self.slots_gpu[:bucket],
                self.active_gpu[:bucket],
                sparse_past=self.sparse_past_gpu[d_idx, :bucket] if use_sparse_past else None,
                split_ml_buf=self.split_ml_buf,
                split_o_buf=self.split_o_buf,
                out_lat=self.out_lat_buf[:rows, :lh],
                query_width=W,
                num_valid_rows=rows,
                sm_scale=sm_scale,
                index_topk=cfg.index_topk,
                page_size=self.runner.page_block_tokens,
            )
            o_v = torch.einsum("thk,hvk->thv", out_lat, lw.w_uv)
            gated_ov = (o_v * torch.sigmoid(gate_flat.view(rows, lh, cfg.v_head_dim))).reshape(
                rows, lh * cfg.v_head_dim
            )
            attn_local = hy4_linear_fp8_or_bf16(
                gated_ov,
                lw.o_proj,
                lw.o_proj_scale,
                out=self.sub_local_buf[:rows],
                num_valid_rows=rows,
                act_q_buf=self.fp8_q_buf,
                act_s_buf=self.fp8_s_buf,
            )
            attn_red = self.runner._all_reduce_inplace(attn_local, out=self.sub_red_buf[:rows])
            if lw.post_proj_norm is not None:
                hy4_rmsnorm(attn_red, lw.post_proj_norm, eps=eps, out=attn_red, num_valid_rows=rows)
            hidden.add_(attn_red)

            hy4_rmsnorm(hidden, lw.post_attn_norm, eps=eps, out=normed, num_valid_rows=rows)
            gu_out = hy4_linear_fp8_or_bf16(
                normed,
                lw.mlp_gate_up,
                lw.mlp_gate_up_scale,
                out=self.mlp_gu_buf[:rows, : 2 * lw.mlp_inter_local],
                num_valid_rows=rows,
                act_q_buf=self.fp8_q_buf,
                act_s_buf=self.fp8_s_buf,
            )
            mlp_inter = hy4_clamped_swiglu(
                gu_out,
                apply_clamp=False,
                out=self.mlp_inter_buf[:rows, : lw.mlp_inter_local],
                num_valid_rows=rows,
            )
            mlp_local = hy4_linear_fp8_or_bf16(
                mlp_inter,
                lw.mlp_down,
                lw.mlp_down_scale,
                out=self.sub_local_buf[:rows],
                num_valid_rows=rows,
                act_q_buf=self.fp8_q_buf,
                act_s_buf=self.fp8_s_buf,
            )
            mlp_red = self.runner._all_reduce_inplace(mlp_local, out=self.sub_red_buf[:rows])
            hidden.add_(mlp_red)

        hy4_rmsnorm(hidden, self.final_norm_w, eps=eps, out=normed, num_valid_rows=rows)
        block_hidden = normed.view(bucket, W, H)

        # Sequential `hidden_correction` + shared `lm_head` greedy token proposal (`step = 0 .. K-1`):
        prev_ids = self.input_ids_gpu[:rows].view(bucket, W)[:, 0].long()
        cw = self.correction
        for step in range(self.num_draft_tokens):
            slot_h = block_hidden[:, step + 1].contiguous()
            if cfg.dfly_enable_hidden_correction:
                prev_emb = self.runner.embed_weight[prev_ids]
                c_cat = self.corr_cat_buf[:bucket]
                hy4_rmsnorm(slot_h, cw.hidden_norm_w, eps=eps, out=c_cat[:, :H], num_valid_rows=bucket)
                hy4_rmsnorm(prev_emb, cw.embed_norm_w, eps=eps, out=c_cat[:, H:], num_valid_rows=bucket)
                c_gu = hy4_linear_fp8_or_bf16(
                    c_cat,
                    cw.fused_gate_up_w,
                    cw.fused_gate_up_s,
                    out=self.corr_gu_buf[:bucket],
                    num_valid_rows=bucket,
                    act_q_buf=self.fp8_q_buf,
                    act_s_buf=self.fp8_s_buf,
                )
                c_inter = hy4_clamped_swiglu(
                    c_gu, apply_clamp=False, out=self.corr_inter_buf[:bucket], num_valid_rows=bucket
                )
                c_loc = hy4_linear_fp8_or_bf16(
                    c_inter,
                    cw.down_proj_w,
                    cw.down_proj_s,
                    out=self.corr_local_buf[:bucket],
                    num_valid_rows=bucket,
                    act_q_buf=self.fp8_q_buf,
                    act_s_buf=self.fp8_s_buf,
                )
                c_red = self.runner._all_reduce_inplace(c_loc, out=self.corr_red_buf[:bucket])
                corr_h = self.corr_out_buf[:bucket]
                corr_h.copy_(slot_h + c_red)
            else:
                corr_h = slot_h

            logits = self.step_logits_buf[:bucket]
            hy4_linear_fp8_or_bf16(corr_h, self.runner.lm_head_weight, out=logits, num_valid_rows=bucket)
            if self.runner.argmax_channel is not None:
                self.runner.argmax_channel.gather_argmax(
                    logits,
                    local_top2_vals=self.step_max_vals_buf[:bucket],
                    local_top2_ids=self.step_max_ids_buf[:bucket],
                    out_tokens=self.draft_out_tokens_gpu[step, :bucket],
                    out_logprob_bits=self.draft_out_lps_gpu[step, :bucket],
                    vocab_per_rank=self.runner.vocab_per_rank,
                )
            else:
                top2_v, top2_i = torch.topk(logits.float(), k=2, dim=-1)
                self.draft_out_tokens_gpu[step, :bucket].copy_(top2_i.to(torch.int32))
                self.draft_out_lps_gpu[step, :bucket].copy_(top2_v.view(torch.int32))
            prev_ids = self.draft_out_tokens_gpu[step, :bucket, 0].long()

    def capture_graphs(self, graph_pool: Any, capture_stream: torch.cuda.Stream) -> None:
        self.input_ids_gpu.fill_(self.mask_token_id)
        self.positions_gpu.zero_()
        self.anchors_gpu.zero_()
        self.slots_gpu.fill_(self.runner.dummy_slot)
        self.active_gpu.zero_()
        self.target_hidden_gpu.zero_()
        self.sparse_past_gpu.fill_(-1)

        for b in self.draft_buckets:
            capture_stream.wait_stream(torch.cuda.current_stream(self.runner.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_draft_bucket_forward(b, use_sparse_past=False)
            capture_stream.synchronize()
            if self.runner.exchange_group is not None:
                dist.barrier(group=self.runner.exchange_group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_draft_bucket_forward(b, use_sparse_past=False)
            capture_stream.synchronize()
            if self.runner.exchange_group is not None:
                dist.barrier(group=self.runner.exchange_group)
            self.dfly_graphs[b] = g

            capture_stream.wait_stream(torch.cuda.current_stream(self.runner.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_draft_bucket_forward(b, use_sparse_past=True)
            capture_stream.synchronize()
            if self.runner.exchange_group is not None:
                dist.barrier(group=self.runner.exchange_group)

            g_sp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_sp, pool=graph_pool, stream=capture_stream):
                self._run_draft_bucket_forward(b, use_sparse_past=True)
            capture_stream.synchronize()
            if self.runner.exchange_group is not None:
                dist.barrier(group=self.runner.exchange_group)
            self.dfly_sparse_graphs[b] = g_sp

    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        positions: np.ndarray,
        target_hidden: torch.Tensor,
    ) -> dict[int, list[int]]:
        """Propose up to `K` draft tokens in parallel for all active verified sequences."""
        if not verified:
            return {}
        k = self.num_draft_tokens
        W = self.query_width
        max_ctx = min(
            int(self.runner.max_model_len),
            self.runner.max_pages_per_seq * self.runner.page_block_tokens,
        )

        # Collect eligible sequences (`anchor + k <= max_ctx`, leaving room for bonus + k drafts):
        eligible: list[tuple[int, int, int, int, int]] = []  # (req_slot, source_row, bonus_tok, anchor, avail_k)
        for seq in verified:
            m_acc = len(seq.accepted_tokens)
            if m_acc <= 0 or not seq.rows:
                continue
            source_row = int(seq.rows[m_acc - 1])
            bonus_tok = int(seq.accepted_tokens[-1])
            anchor = int(positions[source_row]) + 1
            avail_k = min(k, max_ctx - (anchor + 1))
            if avail_k <= 0:
                continue
            eligible.append((seq.req_slot, source_row, bonus_tok, anchor, avail_k))

        if not eligible:
            return {}

        out_cursor = 0
        for chunk_start in range(0, len(eligible), self.max_draft_batch):
            chunk = eligible[chunk_start : chunk_start + self.max_draft_batch]
            n_cur = len(chunk)
            bucket = select_decode_bucket(n_cur, self.max_draft_batch)
            rows = bucket * W

            ids_np = self.input_ids_cpu[:rows].numpy()
            pos_np = self.positions_cpu[:rows].numpy()
            anc_np = self.anchors_cpu[:bucket].numpy()
            slt_np = self.slots_cpu[:bucket].numpy()
            act_np = self.active_cpu[:bucket].numpy()

            ids_np.fill(self.mask_token_id)
            pos_np.fill(0)
            anc_np.fill(0)
            slt_np.fill(self.runner.dummy_slot)
            act_np.fill(0)

            src_np = self.src_idx_cpu[:n_cur].numpy()
            max_anc = 0
            for idx_b, (req_slot, src_row, bonus_tok, anchor, _) in enumerate(chunk):
                base = idx_b * W
                ids_np[base] = bonus_tok
                for off in range(W):
                    pos_np[base + off] = min(anchor + off, max(0, max_ctx - 1))
                anc_np[idx_b] = anchor
                slt_np[idx_b] = req_slot
                act_np[idx_b] = 1
                src_np[idx_b] = src_row
                if anchor > max_anc:
                    max_anc = anchor

            self.input_ids_gpu[:rows].copy_(self.input_ids_cpu[:rows], non_blocking=True)
            self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
            self.anchors_gpu[:bucket].copy_(self.anchors_cpu[:bucket], non_blocking=True)
            self.slots_gpu[:bucket].copy_(self.slots_cpu[:bucket], non_blocking=True)
            self.active_gpu[:bucket].copy_(self.active_cpu[:bucket], non_blocking=True)
            self.src_idx_gpu[:n_cur].copy_(self.src_idx_cpu[:n_cur], non_blocking=True)

            src_idx_slice = self.src_idx_gpu[:n_cur]
            self.target_hidden_gpu[:n_cur].copy_(target_hidden[src_idx_slice])
            if bucket > n_cur:
                self.target_hidden_gpu[n_cur:bucket].zero_()

            use_sp = max_anc > self.cfg.index_topk
            if use_sp and self.runner.dfly_topk_snapshots is not None:
                for d_idx, lw in enumerate(self.layers):
                    self.sparse_past_gpu[d_idx, :n_cur].copy_(
                        self.runner.dfly_topk_snapshots[lw.snapshot_slot, src_idx_slice]
                    )
                    if bucket > n_cur:
                        self.sparse_past_gpu[d_idx, n_cur:bucket].fill_(-1)

            g_dict = self.dfly_sparse_graphs if use_sp else self.dfly_graphs
            if bucket in g_dict:
                g_dict[bucket].replay()
            else:
                self._run_draft_bucket_forward(bucket, use_sparse_past=use_sp)

            # Transpose `[K, n_cur]` -> `[n_cur, K]` into batch output staging:
            self.draft_out_batch_gpu[out_cursor : out_cursor + n_cur].copy_(
                self.draft_out_tokens_gpu[:, :n_cur, 0].transpose(0, 1)
            )
            out_cursor += n_cur

        if self.runner.rank != 0:
            return {}
        self.draft_out_tokens_cpu[:out_cursor].copy_(
            self.draft_out_batch_gpu[:out_cursor], non_blocking=True
        )
        self.draft_done_event.record()
        self.draft_done_event.synchronize()
        raw = self.draft_out_tokens_cpu[:out_cursor].tolist()
        return {
            req_slot: [int(tok) for tok in raw[i][:avail_k]]
            for i, (req_slot, _, _, _, avail_k) in enumerate(eligible)
        }

    def close(self) -> None:
        self.dfly_graphs.clear()
        self.dfly_sparse_graphs.clear()
