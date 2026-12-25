# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Qwen4 (`qwen4_moe` / `qwen4_exp`) 1-layer QSA+MoE Multi-Token Predictor on SAIL.

Matches `Qwen4ExpMultiTokenPredictor` (`residual_linear_shared` fusion):
  1. `e_norm = GemmaRMSNorm(embed(input_ids), pre_fc_norm_embedding)` (`[T, H]`)
  2. `h_norm = GemmaRMSNorm(multi_hidden, pre_fc_norm_hidden)` (`[T, hc_count * H]`)
  3. `fc_emb = F.linear(e_norm, fc_embedding_w)` (`[T, H]`)
  4. `fc_hid = F.linear(h_norm.view(T, hc_count, H), fc_hidden_w)` (`[T, hc_count, H]`)
  5. `hyper = (fc_hid + fc_emb.unsqueeze(1)).reshape(T, hc_count * H)`
  6. `mtp.layers.0`: full QSA (short-ctx dense & long-ctx Block-4 sparse) + EP MoE + HC
  7. `mtp.hyper_connection_mixer` (`use_combine=False`) -> `(sample_hidden [T, H], multi_hidden [T, hc_count * H])`
  8. Shared target `lm_head` -> next draft token; `multi_hidden` feeds the next autoregressive draft step.

Supports CUDA Graph capture for both short-context (`<= 2048`) and long-context (`> 2048`)
paths across single-sequence accept-update (`m = 1..K+1`) and batched multi-concurrency
(`B = 1..64`) fused `K-1` autoregressive tail drafting.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from xengine_worker.kernels_sail.qwen4_exp_ops import (
    gated_residual_inject_and_rmsnorm,
    group_zero_centered_rmsnorm,
    qwen4_attn_prologue,
    qwen4_attn_prologue_with_idx_decode,
    qwen4_bf16_moe_ep8_forward,
    qwen4_paged_gqa_decode_gated,
    qwen4_paged_gqa_decode_sparse_gated,
    qwen4_paged_gqa_prefill_sparse_varlen_gated,
    qwen4_paged_gqa_prefill_varlen_gated,
    qwen4_qsa_idx_compress_prefill,
)
from xengine_worker.models._qwen4_sail_mtp_policy import (
    QWEN4_MTP_TAIL_BUCKETS as MTP_TAIL_BUCKETS,
)
from xengine_worker.models._qwen4_sail_mtp_policy import (
    qwen4_longctx_tier_max_batch,
    resolve_qwen4_longctx_seq_tiers,
    select_qwen4_longctx_graph,
    select_qwen4_mtp_full_bucket,
    select_qwen4_mtp_tail_bucket,
    update_qwen4_mtp_bypass_state,
)
from xengine_worker.spec_decode import VerifiedSequence


class Qwen4MtpSailDrafter:
    """1-layer QSA+MoE Multi-Token Predictor for Qwen4-35B-A3B on PPU-ZW810E (TP=2/4/8)."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.cfg = runner.cfg
        self.device = runner.device
        self.rank: int = runner.rank
        self.world_size: int = runner.world_size
        self.num_draft_tokens: int = int(runner.num_spec_tokens)
        self.eps: float = float(self.cfg.rms_norm_eps)
        self.sm_scale: float = 1.0 / math.sqrt(self.cfg.head_dim)
        self.idx_sm_scale: float = 1.0 / math.sqrt(self.cfg.indexer_head_dim)

        # Dedicated 1-layer KV + QSA indexer caches for MTP (+1 dummy page for graph padding)
        self.dummy_kv_page: int = int(getattr(runner, "dummy_kv_page", runner.num_kv_pages))
        num_pages = self.dummy_kv_page + 1
        blk = runner.page_block_tokens
        hd = self.cfg.head_dim
        state_slots = runner.max_seqs + 1  # +1 for dummy_slot padding
        self.max_batch_size: int = int(getattr(runner, "mtp_max_batch_size", runner.max_seqs))
        self._bypassed_slots: set[int] = set()
        self.k_cache = torch.zeros((num_pages, blk, hd), dtype=torch.bfloat16, device=self.device)
        self.v_cache = torch.zeros((num_pages, blk, hd), dtype=torch.bfloat16, device=self.device)
        self.idx_k_comp_cache = torch.zeros(
            (num_pages, blk // self.cfg.indexer_compress_ratio, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.idx_k_raw_tail = torch.zeros(
            (state_slots, self.cfg.indexer_compress_ratio - 1, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )

        self._load_weights()

        # Pre-allocated staging & workspace buffers (sized for batched B <= max_seqs)
        mt = runner.max_step_tokens
        max_b = runner.max_seqs
        k = self.num_draft_tokens
        h = self.cfg.hidden_size
        hc = self.cfg.hc_count

        self.tokens_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.rope_positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.req_slots_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.slot_mapping_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.block_table_cpu = torch.full(
            (max_b, runner.max_pages_per_seq),
            self.dummy_kv_page,
            dtype=torch.int32,
            pin_memory=True,
        )
        self._block_table_np = self.block_table_cpu.numpy()
        self.row_seq_ids_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)

        self.tokens_gpu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.positions_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.rope_positions_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.req_slots_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.slot_mapping_gpu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.block_table_gpu = torch.full(
            (max_b, runner.max_pages_per_seq),
            self.dummy_kv_page,
            dtype=torch.int32,
            device=self.device,
        )
        self.row_seq_ids_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)

        max_full_rows = min(mt, max_b * (k + 1))
        tail_n = max(1, k - 1)
        from xengine_worker.models.qwen4_exp_sail import _PackedH2DSlab

        self._full_slab = _PackedH2DSlab(
            [
                ("tokens", (max_full_rows,), torch.int64),
                ("positions", (max_full_rows,), torch.int32),
                ("rope_positions", (max_full_rows,), torch.int32),
                ("req_slots", (max_full_rows,), torch.int32),
                ("slot_mapping", (max_full_rows,), torch.int64),
                ("row_seq_ids", (max_full_rows,), torch.int32),
                ("accept_src_rows", (max_full_rows,), torch.int64),
                ("qsl", (max_b + 1,), torch.int32),
                ("seq_lens", (max_b,), torch.int32),
                ("batch_last_rows", (max_b,), torch.int64),
                ("tail_req_slots", (max_b,), torch.int32),
                ("tail_positions", (tail_n, max_b), torch.int32),
                ("tail_rope_positions", (tail_n, max_b), torch.int32),
                ("tail_slot_mapping", (tail_n, max_b), torch.int64),
                ("tail_seq_lens", (tail_n, max_b), torch.int32),
            ],
            device=self.device,
        )
        self.accept_src_rows_cpu = self._full_slab.cpu["accept_src_rows"]
        self.accept_src_rows_gpu = self._full_slab.gpu["accept_src_rows"]
        self.qsl_cpu = self._full_slab.cpu["qsl"]
        self.qsl_gpu = self._full_slab.gpu["qsl"]
        self.seq_lens_cpu = self._full_slab.cpu["seq_lens"]
        self.seq_lens_gpu = self._full_slab.gpu["seq_lens"]
        self.batch_last_rows_cpu = self._full_slab.cpu["batch_last_rows"]
        self.batch_last_rows_gpu = self._full_slab.gpu["batch_last_rows"]

        self.hyper_buf = torch.empty((mt, hc * h), dtype=torch.bfloat16, device=self.device)
        self.hc_norm_buf = torch.empty((mt, hc * h), dtype=torch.bfloat16, device=self.device)
        self.accept_multi_h_buf = torch.empty(
            (max_full_rows, hc * h), dtype=torch.bfloat16, device=self.device
        )
        self.step_multi_h_buf = torch.empty(
            (max_b, hc * h), dtype=torch.bfloat16, device=self.device
        )

        self.tail_tokens_gpu = torch.zeros(max_b, dtype=torch.int64, device=self.device)
        self.tail_qsl_gpu = torch.arange(0, max_b + 1, dtype=torch.int32, device=self.device)
        self.tail_row_seq_ids_gpu = torch.arange(0, max_b, dtype=torch.int32, device=self.device)
        self.tail_req_slots_cpu = self._full_slab.cpu["tail_req_slots"]
        self.tail_req_slots_gpu = self._full_slab.gpu["tail_req_slots"]
        self.tail_positions_cpu = self._full_slab.cpu["tail_positions"]
        self.tail_positions_gpu = self._full_slab.gpu["tail_positions"]
        self.tail_rope_positions_cpu = self._full_slab.cpu["tail_rope_positions"]
        self.tail_rope_positions_gpu = self._full_slab.gpu["tail_rope_positions"]
        self.tail_slot_mapping_cpu = self._full_slab.cpu["tail_slot_mapping"]
        self.tail_slot_mapping_gpu = self._full_slab.gpu["tail_slot_mapping"]
        self.tail_seq_lens_cpu = self._full_slab.cpu["tail_seq_lens"]
        self.tail_seq_lens_gpu = self._full_slab.gpu["tail_seq_lens"]
        self.tail_draft_out_gpu = torch.zeros((max_b, k), dtype=torch.int32, device=self.device)
        self.draft_tokens_gpu = torch.zeros((max_b, k), dtype=torch.int32, device=self.device)
        self.draft_tokens_cpu = torch.zeros((max_b, k), dtype=torch.int32, pin_memory=True)
        self._draft_tokens_np = self.draft_tokens_cpu.numpy()
        self._draft_done_event = torch.cuda.Event()
        self._cpu_stage_event = torch.cuda.Event()
        self._cpu_stage_dirty: bool = False
        self._pending_chunk_tail: dict[int, tuple[int, torch.Tensor]] = {}

        self.mtp_full_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.longctx_mtp_full_graphs: dict[int, dict[int, torch.cuda.CUDAGraph]] = {}
        self.mtp_tail_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.longctx_mtp_tail_graphs: dict[int, dict[int, torch.cuda.CUDAGraph]] = {}

        if self.rank == 0:
            print(
                f"[MTP] Qwen4MtpSailDrafter loaded (k={self.num_draft_tokens}, "
                f"kv_pages={num_pages}, max_batch={self.max_batch_size}, TP={self.world_size})",
                flush=True,
            )

    def _load_weights(self) -> None:
        from xengine_worker.models.qwen4_exp_sail import (
            _FullLayerWeights,
            _GatedResidualWeights,
            _MoeWeights,
        )

        runner = self.runner
        r = self.rank
        idx_path = Path(runner.model_dir) / "model.safetensors.index.json"
        weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        handles: dict[str, Any] = {}

        def get_slice(name: str) -> Any:
            fname = weight_map[name]
            h = handles.get(fname)
            if h is None:
                h = safe_open(str(Path(runner.model_dir) / fname), framework="pt", device="cpu")
                handles[fname] = h
            return h.get_slice(name)

        def load_full(name: str, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            return runner._pinned_to_gpu(get_slice(name)[:].to(dtype))

        def load_hc(prefix: str, *, use_combine: bool) -> _GatedResidualWeights:
            w_down_cpu = get_slice(f"{prefix}.input_mix_weight_down.weight")[:].to(torch.bfloat16)
            if use_combine:
                w_inj_cpu = get_slice(f"{prefix}.block_inject_weight.weight")[:].to(torch.bfloat16)
                w_down_inj = runner._pinned_to_gpu(torch.cat([w_down_cpu, w_inj_cpu], dim=0))
            else:
                w_down_inj = runner._pinned_to_gpu(w_down_cpu)
            return _GatedResidualWeights(
                hc_norm_w=load_full(f"{prefix}.hc_norm.weight"),
                w_down_inj=w_down_inj,
                w_up=load_full(f"{prefix}.input_mix_weight_up.weight"),
                has_inject=use_combine,
            )

        self.pre_fc_norm_embedding = load_full("mtp.pre_fc_norm_embedding.weight")
        self.pre_fc_norm_hidden = load_full("mtp.pre_fc_norm_hidden.weight")
        self.fc_embedding_w = load_full("mtp.fc_embedding.weight")
        self.fc_hidden_w = load_full("mtp.fc_hidden.weight")
        self.final_hc = load_hc("mtp.hyper_connection_mixer", use_combine=False)

        lpfx = "mtp.layers.0"
        attn_hc = load_hc(f"{lpfx}.attn_hyper_connection", use_combine=True)
        mlp_hc = load_hc(f"{lpfx}.mlp_hyper_connection", use_combine=True)

        # MoE weights (identical Zero-AllToAll EP sharding to backbone)
        mpfx = f"{lpfx}.mlp"
        shared_local = self.cfg.shared_expert_intermediate_size // self.world_size
        e_start = r * runner.experts_per_rank
        e_end = e_start + runner.experts_per_rank
        w_gate_cpu = get_slice(f"{mpfx}.gate.weight")[:].to(torch.bfloat16)
        w_sgate_cpu = get_slice(f"{mpfx}.shared_expert_gate.weight")[:].to(torch.bfloat16)
        s_g = get_slice(f"{mpfx}.shared_expert.gate_proj.weight")[
            r * shared_local : (r + 1) * shared_local
        ].to(torch.bfloat16)
        s_u = get_slice(f"{mpfx}.shared_expert.up_proj.weight")[
            r * shared_local : (r + 1) * shared_local
        ].to(torch.bfloat16)
        w_router_shared_gu = runner._pinned_to_gpu(
            torch.cat([w_gate_cpu, w_sgate_cpu, s_g, s_u], dim=0)
        )
        w_shared_down = runner._pinned_to_gpu(
            get_slice(f"{mpfx}.shared_expert.down_proj.weight")[
                :, r * shared_local : (r + 1) * shared_local
            ].to(torch.bfloat16)
        )
        w_experts_gu = runner._pinned_to_gpu(
            get_slice(f"{mpfx}.experts.gate_up_proj")[e_start:e_end].to(torch.bfloat16)
        )
        w_experts_down = runner._pinned_to_gpu(
            get_slice(f"{mpfx}.experts.down_proj")[e_start:e_end].to(torch.bfloat16)
        )
        e2l = torch.full((self.cfg.num_experts,), -1, dtype=torch.int32, device=self.device)
        e2l[e_start:e_end] = torch.arange(
            runner.experts_per_rank, dtype=torch.int32, device=self.device
        )
        moe = _MoeWeights(
            w_router_shared_gu=w_router_shared_gu,
            w_shared_down=w_shared_down,
            w_experts_gu=w_experts_gu,
            w_experts_down=w_experts_down,
            expert_to_local=e2l,
        )

        # QSA weights (identical TP sharding to backbone full_attention layers)
        apfx = f"{lpfx}.self_attn"
        qp_l = runner.q_proj_local_dim
        qo_l = runner.q_out_local_dim
        hd = self.cfg.head_dim
        kv_head_idx = (
            r // max(1, self.world_size // self.cfg.num_key_value_heads)
        ) % self.cfg.num_key_value_heads
        wq = get_slice(f"{apfx}.q_proj.weight")[r * qp_l : (r + 1) * qp_l]
        wk = get_slice(f"{apfx}.k_proj.weight")[kv_head_idx * hd : (kv_head_idx + 1) * hd]
        wv = get_slice(f"{apfx}.v_proj.weight")[kv_head_idx * hd : (kv_head_idx + 1) * hd]
        w_idx_qk = get_slice(f"{apfx}.indexer.index_qk_proj.weight")[:]
        w_qkv_idx = runner._pinned_to_gpu(
            torch.cat([wq, wk, wv, w_idx_qk], dim=0).to(torch.bfloat16)
        )
        self.layer = _FullLayerWeights(
            layer_idx=self.cfg.num_hidden_layers,
            kv_idx=0,
            attn_hc=attn_hc,
            mlp_hc=mlp_hc,
            w_qkv_idx=w_qkv_idx,
            q_norm_w=load_full(f"{apfx}.q_norm.weight"),
            k_norm_w=load_full(f"{apfx}.k_norm.weight"),
            idx_q_norm_w=load_full(f"{apfx}.indexer.q_layernorm.weight"),
            idx_k_norm_w=load_full(f"{apfx}.indexer.k_layernorm.weight"),
            w_o_proj=runner._pinned_to_gpu(
                get_slice(f"{apfx}.o_proj.weight")[:, r * qo_l : (r + 1) * qo_l].to(torch.bfloat16)
            ),
            moe=moe,
        )
        handles.clear()

    def reset_caches(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_k_comp_cache.zero_()
        self.idx_k_raw_tail.zero_()
        self._pending_chunk_tail.clear()
        self._bypassed_slots.clear()

    def capture_graphs(
        self, graph_pool: Any, capture_stream: torch.cuda.Stream
    ) -> None:
        """Capture fused batched MTP (Step 0 accept + Steps 1..K-1 tail) & post-prefill tail graphs."""
        runner = self.runner
        if runner.runtime_config.disable_draft_graphs:
            return
        k = self.num_draft_tokens
        width = k + 1
        capture_lc = (
            not runner._disable_sparse_indexer and runner.max_model_len > self.cfg.indexer_budget
        )
        lc_tiers = (
            resolve_qwen4_longctx_seq_tiers(
                runner.max_model_len, indexer_budget=self.cfg.indexer_budget
            )
            if capture_lc
            else ()
        )
        lc_pos_base = self.cfg.indexer_budget + 8
        dummy_slot_base = self.dummy_kv_page * runner.page_block_tokens
        max_tail_b = min(runner.max_seqs, self.max_batch_size)

        self.block_table_gpu.fill_(self.dummy_kv_page)
        self.accept_multi_h_buf.zero_()
        self.step_multi_h_buf.zero_()
        if runner.target_multi_hidden_buf is not None:
            runner.target_multi_hidden_buf[: min(runner.max_step_tokens, max_tail_b * width)].zero_()

        # 1. Fused batched MTP full graphs (Step 0 varlen accept + Steps 1..K-1 autoregressive tail)
        if runner.target_multi_hidden_buf is not None and max_tail_b > 0:
            fg = self._full_slab.gpu
            fg_tokens = fg["tokens"]
            fg_positions = fg["positions"]
            fg_rope_positions = fg["rope_positions"]
            fg_req_slots = fg["req_slots"]
            fg_slot_mapping = fg["slot_mapping"]
            fg_row_seq_ids = fg["row_seq_ids"]
            for b in MTP_TAIL_BUCKETS:
                max_rows = b * width
                if b > max_tail_b or max_rows > runner.max_step_tokens:
                    continue
                fg_tokens[:max_rows].zero_()
                fg_req_slots[:max_rows].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(width)
                )
                fg_row_seq_ids[:max_rows].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(width)
                )
                self.qsl_gpu[: b + 1].copy_(
                    torch.arange(0, max_rows + 1, width, dtype=torch.int32, device=self.device)
                )
                self.batch_last_rows_gpu[:b].copy_(
                    torch.arange(k, max_rows, width, dtype=torch.int64, device=self.device)
                )
                self.accept_src_rows_gpu[:max_rows].copy_(
                    torch.arange(max_rows, dtype=torch.int64, device=self.device)
                )
                self.tail_req_slots_gpu[:b].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device)
                )
                full_specs: list[tuple[int, int]] = [(0, width)] + [
                    (tier_len, tier_len)
                    for tier_len in lc_tiers
                    if b <= qwen4_longctx_tier_max_batch(tier_len, max_tail_b)
                ]
                for tier_len, max_sl in full_specs:
                    is_lc = tier_len > 0
                    pos_start = lc_pos_base if is_lc else 1
                    fg_positions[:max_rows].copy_(
                        torch.arange(
                            pos_start, pos_start + width, dtype=torch.int32, device=self.device
                        ).repeat(b)
                    )
                    fg_rope_positions[:max_rows].copy_(fg_positions[:max_rows])
                    fg_slot_mapping[:max_rows].copy_(
                        (
                            dummy_slot_base
                            + torch.arange(1, width + 1, dtype=torch.int64, device=self.device)
                        ).repeat(b)
                    )
                    self.seq_lens_gpu[:b].fill_(pos_start + width)
                    for step in range(1, k):
                        self.tail_positions_gpu[step - 1, :b].fill_(pos_start + k + step)
                        self.tail_rope_positions_gpu[step - 1, :b].fill_(pos_start + k + step)
                        self.tail_slot_mapping_gpu[step - 1, :b].fill_(
                            dummy_slot_base + width + step
                        )
                        self.tail_seq_lens_gpu[step - 1, :b].fill_(pos_start + width + step)

                    def _run_full(
                        b_val: int = b, rows_val: int = max_rows, sl_val: int = max_sl
                    ) -> None:
                        torch.index_select(
                            runner.target_multi_hidden_buf,
                            0,
                            self.accept_src_rows_gpu[:rows_val],
                            out=self.accept_multi_h_buf[:rows_val],
                        )
                        sh0, mh0 = self._forward_mtp(
                            tokens_gpu=fg_tokens[:rows_val],
                            positions_gpu=fg_positions[:rows_val],
                            rope_positions_gpu=fg_rope_positions[:rows_val],
                            req_slots_gpu=fg_req_slots[:rows_val],
                            slot_mapping_gpu=fg_slot_mapping[:rows_val],
                            block_table_gpu=self.block_table_gpu[:b_val],
                            seq_lens_gpu=self.seq_lens_gpu[:b_val],
                            query_start_loc_gpu=self.qsl_gpu[: b_val + 1],
                            row_seq_ids_gpu=fg_row_seq_ids[:rows_val],
                            multi_hidden_in=self.accept_multi_h_buf[:rows_val],
                            rows=rows_val,
                            num_seqs=b_val,
                            max_q_len=width,
                            is_decode=False,
                            max_seq_len=sl_val,
                        )
                        runner._sample_rows_into_argmax(
                            sh0, self.batch_last_rows_gpu[:b_val], b_val, all_ranks=True
                        )
                        self.tail_draft_out_gpu[:b_val, 0].copy_(runner.out_tokens_gpu[:b_val, 0])
                        torch.index_select(
                            mh0, 0, self.batch_last_rows_gpu[:b_val], out=self.step_multi_h_buf[:b_val]
                        )
                        for step in range(1, k):
                            self.tail_tokens_gpu[:b_val].copy_(
                                runner.out_tokens_gpu[:b_val, 0].to(torch.int64)
                            )
                            sh_s, mh_s = self._forward_mtp(
                                tokens_gpu=self.tail_tokens_gpu[:b_val],
                                positions_gpu=self.tail_positions_gpu[step - 1, :b_val],
                                rope_positions_gpu=self.tail_rope_positions_gpu[step - 1, :b_val],
                                req_slots_gpu=self.tail_req_slots_gpu[:b_val],
                                slot_mapping_gpu=self.tail_slot_mapping_gpu[step - 1, :b_val],
                                block_table_gpu=self.block_table_gpu[:b_val],
                                seq_lens_gpu=self.tail_seq_lens_gpu[step - 1, :b_val],
                                query_start_loc_gpu=self.tail_qsl_gpu[: b_val + 1],
                                row_seq_ids_gpu=self.tail_row_seq_ids_gpu[:b_val],
                                multi_hidden_in=self.step_multi_h_buf[:b_val],
                                rows=b_val,
                                num_seqs=b_val,
                                max_q_len=1,
                                is_decode=True,
                                max_seq_len=sl_val,
                            )
                            runner._sample_rows_into_argmax(sh_s, None, b_val, all_ranks=True)
                            self.tail_draft_out_gpu[:b_val, step].copy_(
                                runner.out_tokens_gpu[:b_val, 0]
                            )
                            if step + 1 < k:
                                self.step_multi_h_buf[:b_val].copy_(mh_s)

                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            _run_full()
                    capture_stream.synchronize()

                    g_full = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_full, pool=graph_pool, stream=capture_stream):
                        _run_full()
                    capture_stream.synchronize()
                    if is_lc:
                        self.longctx_mtp_full_graphs.setdefault(tier_len, {})[b] = g_full
                    else:
                        self.mtp_full_graphs[b] = g_full

        # 2. Standalone batched autoregressive tail graphs (for post-prefill steps with max_m > K+1)
        if k > 1 and max_tail_b > 0:
            for b in MTP_TAIL_BUCKETS:
                if b > max_tail_b:
                    continue
                self.tail_req_slots_gpu[:b].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device)
                )
                tail_specs: list[tuple[int, int]] = [(0, 1)] + [
                    (tier_len, tier_len)
                    for tier_len in lc_tiers
                    if b <= qwen4_longctx_tier_max_batch(tier_len, max_tail_b)
                ]
                for tier_len, max_sl in tail_specs:
                    is_lc = tier_len > 0
                    pos_base = lc_pos_base if is_lc else 2
                    for step in range(1, k):
                        self.tail_positions_gpu[step - 1, :b].fill_(pos_base + step - 1)
                        self.tail_rope_positions_gpu[step - 1, :b].fill_(pos_base + step - 1)
                        self.tail_slot_mapping_gpu[step - 1, :b].fill_(dummy_slot_base + step + 1)
                        self.tail_seq_lens_gpu[step - 1, :b].fill_(pos_base + step)

                    def _run_tail(b_val: int = b, sl_val: int = max_sl) -> None:
                        for step in range(1, k):
                            self.tail_tokens_gpu[:b_val].copy_(
                                runner.out_tokens_gpu[:b_val, 0].to(torch.int64)
                            )
                            sh_s, mh_s = self._forward_mtp(
                                tokens_gpu=self.tail_tokens_gpu[:b_val],
                                positions_gpu=self.tail_positions_gpu[step - 1, :b_val],
                                rope_positions_gpu=self.tail_rope_positions_gpu[step - 1, :b_val],
                                req_slots_gpu=self.tail_req_slots_gpu[:b_val],
                                slot_mapping_gpu=self.tail_slot_mapping_gpu[step - 1, :b_val],
                                block_table_gpu=self.block_table_gpu[:b_val],
                                seq_lens_gpu=self.tail_seq_lens_gpu[step - 1, :b_val],
                                query_start_loc_gpu=self.tail_qsl_gpu[: b_val + 1],
                                row_seq_ids_gpu=self.tail_row_seq_ids_gpu[:b_val],
                                multi_hidden_in=self.step_multi_h_buf[:b_val],
                                rows=b_val,
                                num_seqs=b_val,
                                max_q_len=1,
                                is_decode=True,
                                max_seq_len=sl_val,
                            )
                            runner._sample_rows_into_argmax(sh_s, None, b_val, all_ranks=True)
                            self.tail_draft_out_gpu[:b_val, step].copy_(
                                runner.out_tokens_gpu[:b_val, 0]
                            )
                            if step + 1 < k:
                                self.step_multi_h_buf[:b_val].copy_(mh_s)

                    with torch.cuda.stream(capture_stream):
                        for _ in range(2):
                            _run_tail()
                    capture_stream.synchronize()

                    g_tail = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_tail, pool=graph_pool, stream=capture_stream):
                        _run_tail()
                    capture_stream.synchronize()
                    if is_lc:
                        self.longctx_mtp_tail_graphs.setdefault(tier_len, {})[b] = g_tail
                    else:
                        self.mtp_tail_graphs[b] = g_tail

        self.reset_caches()
        if self.rank == 0:
            lc_full_summary = {
                tier: sorted(g_map.keys())
                for tier, g_map in sorted(self.longctx_mtp_full_graphs.items())
            }
            lc_tail_summary = {
                tier: sorted(g_map.keys())
                for tier, g_map in sorted(self.longctx_mtp_tail_graphs.items())
            }
            print(
                f"[MTP] captured full_graphs={sorted(self.mtp_full_graphs.keys())}, "
                f"longctx_full_graphs={lc_full_summary}, "
                f"tail_graphs={sorted(self.mtp_tail_graphs.keys())}, "
                f"longctx_tail_graphs={lc_tail_summary}",
                flush=True,
            )

    def _slot_mrope_delta(self, req_slot: int) -> int:
        deltas = getattr(self.runner, "_slot_mrope_deltas_np", None)
        if deltas is not None and 0 <= req_slot < len(deltas):
            return int(deltas[req_slot])
        return 0

    def _forward_mtp(
        self,
        *,
        tokens_gpu: torch.Tensor,
        positions_gpu: torch.Tensor,
        rope_positions_gpu: torch.Tensor | None = None,
        req_slots_gpu: torch.Tensor,
        slot_mapping_gpu: torch.Tensor,
        block_table_gpu: torch.Tensor,
        seq_lens_gpu: torch.Tensor,
        query_start_loc_gpu: torch.Tensor,
        row_seq_ids_gpu: torch.Tensor,
        multi_hidden_in: torch.Tensor,
        rows: int,
        is_decode: bool,
        max_seq_len: int,
        num_seqs: int = 1,
        max_q_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runner = self.runner
        h = self.cfg.hidden_size
        hc = self.cfg.hc_count
        layer = self.layer
        eff_max_q = max_q_len if max_q_len > 0 else rows

        # 1. Pre-FC norms + residual_linear_shared fusion
        embed = F.embedding(tokens_gpu, runner.embed_tokens_w)
        e_norm = group_zero_centered_rmsnorm(
            embed, self.pre_fc_norm_embedding, group_size=h, eps=self.eps
        )
        h_norm = group_zero_centered_rmsnorm(
            multi_hidden_in, self.pre_fc_norm_hidden, group_size=hc * h, eps=self.eps
        )
        fc_emb = F.linear(e_norm, self.fc_embedding_w)  # [rows, H]
        fc_hid = F.linear(h_norm.view(rows, hc, h), self.fc_hidden_w)  # [rows, hc, H]
        hyper = self.hyper_buf[:rows]
        hyper.copy_((fc_hid + fc_emb.unsqueeze(1)).reshape(rows, hc * h))

        # 2. Attention HC mix -> QSA -> O-proj -> AllReduce
        x_attn, attn_inj = runner._run_gated_residual_pre(hyper, layer.attn_hc, pre_normed=None)
        assert attn_inj is not None

        qkv_idx = F.linear(x_attn, layer.w_qkv_idx)
        eff_rope_pos = rope_positions_gpu if rope_positions_gpu is not None else positions_gpu
        is_longctx = (
            not runner._disable_sparse_indexer and max_seq_len > self.cfg.indexer_budget
        )
        if is_decode:
            q, gate, idx_q = qwen4_attn_prologue_with_idx_decode(
                qkv_idx,
                layer.q_norm_w,
                layer.k_norm_w,
                layer.idx_q_norm_w,
                layer.idx_k_norm_w,
                runner.cos_gpu,
                runner.sin_gpu,
                positions_gpu,
                req_slots_gpu,
                slot_mapping_gpu,
                self.k_cache,
                self.v_cache,
                self.idx_k_comp_cache,
                self.idx_k_raw_tail,
                num_active_rows=rows,
                q_out=runner.q_buf,
                gate_out=runner.gate_buf,
                idx_q_out=runner.idx_q_buf,
                write_idx_q=is_longctx,
                page_size=runner.page_block_tokens,
                eps=self.eps,
                n_q_heads=runner.n_q_heads_local,
                rope_positions=eff_rope_pos,
            )
            if is_longctx:
                attn_out = qwen4_paged_gqa_decode_sparse_gated(
                    q,
                    gate,
                    idx_q,
                    self.k_cache,
                    self.v_cache,
                    self.idx_k_comp_cache,
                    block_table_gpu,
                    seq_lens_gpu,
                    num_active_rows=rows,
                    max_seq_len=max_seq_len,
                    scores_buf=runner.idx_scores_buf,
                    partial_out_buf=runner.gqa_partial_out,
                    partial_lse_buf=runner.gqa_partial_lse,
                    out_buf=runner.attn_out_buf,
                    hist_buf=runner.idx_hist_buf,
                    meta_buf=runner.idx_meta_buf,
                    topk_buf=runner.idx_topk_buf,
                    topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                    budget=self.cfg.indexer_budget,
                    page_size=runner.page_block_tokens,
                    n_q_heads=runner.n_q_heads_local,
                )
            else:
                attn_out = qwen4_paged_gqa_decode_gated(
                    q,
                    gate,
                    self.k_cache,
                    self.v_cache,
                    block_table_gpu,
                    seq_lens_gpu,
                    num_active_rows=rows,
                    partial_out_buf=runner.gqa_partial_out,
                    partial_lse_buf=runner.gqa_partial_lse,
                    out_buf=runner.attn_out_buf,
                    page_size=runner.page_block_tokens,
                    n_q_heads=runner.n_q_heads_local,
                )
        else:
            q, gate = qwen4_attn_prologue(
                qkv_idx,
                layer.q_norm_w,
                layer.k_norm_w,
                runner.cos_gpu,
                runner.sin_gpu,
                eff_rope_pos,
                slot_mapping_gpu,
                self.k_cache,
                self.v_cache,
                num_active_rows=rows,
                q_out=runner.q_buf,
                gate_out=runner.gate_buf,
                page_size=runner.page_block_tokens,
                eps=self.eps,
                n_q_heads=runner.n_q_heads_local,
            )
            qwen4_qsa_idx_compress_prefill(
                qkv_idx,
                layer.idx_k_norm_w,
                runner.cos_gpu,
                runner.sin_gpu,
                query_start_loc_gpu,
                positions_gpu,
                req_slots_gpu,
                block_table_gpu,
                self.idx_k_comp_cache,
                self.idx_k_raw_tail,
                num_seqs=num_seqs,
                max_seq_len=eff_max_q,
                eps=self.eps,
                n_q_heads=runner.n_q_heads_local,
                rope_positions=eff_rope_pos,
            )
            if is_longctx:
                attn_out = qwen4_paged_gqa_prefill_sparse_varlen_gated(
                    q,
                    gate,
                    qkv_idx,
                    layer.idx_q_norm_w,
                    runner.cos_gpu,
                    runner.sin_gpu,
                    self.k_cache,
                    self.v_cache,
                    self.idx_k_comp_cache,
                    block_table_gpu,
                    query_start_loc_gpu,
                    positions_gpu,
                    num_seqs=num_seqs,
                    max_seq_len=eff_max_q,
                    max_kv_pos=max_seq_len - 1,
                    tile_q_buf=runner.idx_q_buf,
                    out_buf=runner.attn_out_buf,
                    scores_buf=runner.idx_scores_buf,
                    hist_buf=runner.idx_hist_buf,
                    meta_buf=runner.idx_meta_buf,
                    topk_buf=runner.idx_topk_buf,
                    partial_out_buf=runner.gqa_partial_out,
                    partial_lse_buf=runner.gqa_partial_lse,
                    topk_blocks=self.cfg.indexer_budget // self.cfg.indexer_compress_ratio,
                    budget=self.cfg.indexer_budget,
                    page_size=runner.page_block_tokens,
                    n_q_heads=runner.n_q_heads_local,
                    rope_positions=eff_rope_pos,
                )
            else:
                attn_out = qwen4_paged_gqa_prefill_varlen_gated(
                    q,
                    gate,
                    self.k_cache,
                    self.v_cache,
                    block_table_gpu,
                    row_seq_ids_gpu,
                    positions_gpu,
                    out_buf=runner.attn_out_buf,
                    partial_out_buf=runner.gqa_partial_out,
                    partial_lse_buf=runner.gqa_partial_lse,
                    page_size=runner.page_block_tokens,
                    query_start_loc=query_start_loc_gpu,
                    num_seqs=num_seqs,
                    max_seq_len=eff_max_q,
                    n_q_heads=runner.n_q_heads_local,
                )

        attn_partial = F.linear(
            attn_out.reshape(rows, runner.q_out_local_dim), layer.w_o_proj
        )
        attn_out = runner.icn_comm.all_reduce_bf16(attn_partial, output=runner.ar_out_buf[:rows])

        # 3. Inject attn_out + MLP HC mix -> MoE -> AllReduce
        hyper, mlp_normed = gated_residual_inject_and_rmsnorm(
            hyper,
            attn_out,
            attn_inj,
            layer.mlp_hc.hc_norm_w,
            eps=self.eps,
            normed_out=self.hc_norm_buf[:rows],
        )
        mx, mlp_inj = runner._run_gated_residual_pre(hyper, layer.mlp_hc, pre_normed=mlp_normed)
        assert mlp_inj is not None

        moe_partial = qwen4_bf16_moe_ep8_forward(
            mx,
            layer.moe.w_router_shared_gu,
            layer.moe.w_shared_down,
            layer.moe.w_experts_gu,
            layer.moe.w_experts_down,
            expert_to_local=layer.moe.expert_to_local,
            num_global_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
            mid_buf=runner.moe_mid_buf,
            out_buf=runner.moe_out_buf,
            moe_ws=runner.moe_ws,
        )
        moe_out = runner.icn_comm.all_reduce_bf16(moe_partial, output=runner.ar_out_buf[:rows])

        # 4. Inject mlp_out + final hyper_connection_mixer (use_combine=False)
        multi_hidden_out, final_normed = gated_residual_inject_and_rmsnorm(
            hyper,
            moe_out,
            mlp_inj,
            self.final_hc.hc_norm_w,
            eps=self.eps,
            normed_out=self.hc_norm_buf[:rows],
        )
        sample_hidden, _ = runner._run_gated_residual_pre(
            multi_hidden_out, self.final_hc, pre_normed=final_normed
        )
        return sample_hidden, multi_hidden_out

    def _stage_and_run_seq(
        self,
        *,
        tokens: np.ndarray,
        positions: np.ndarray,
        req_slot: int,
        page_table_row: np.ndarray,
        multi_hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._cpu_stage_dirty:
            self._cpu_stage_event.synchronize()
            self._cpu_stage_dirty = False
        rows = int(tokens.shape[0])
        runner = self.runner
        self.tokens_cpu[:rows].numpy()[:] = tokens.astype(np.int64, copy=False)
        pos_i32 = positions.astype(np.int32, copy=False)
        self.positions_cpu[:rows].numpy()[:] = pos_i32
        delta = self._slot_mrope_delta(req_slot)
        self.rope_positions_cpu[:rows].numpy()[:] = np.maximum(0, pos_i32 + delta)
        self.req_slots_cpu[:rows].fill_(req_slot)

        pos_i64 = positions.astype(np.int64, copy=False)
        pt_cols = int(page_table_row.shape[0])
        p_col = np.clip(pos_i64 // runner.page_block_tokens, 0, pt_cols - 1)
        phys_p = page_table_row[p_col].astype(np.int64)
        self.slot_mapping_cpu[:rows].numpy()[:] = (
            phys_p * runner.page_block_tokens + (pos_i64 % runner.page_block_tokens)
        )
        self.block_table_cpu[0, :pt_cols].numpy()[:] = page_table_row
        max_seq_len = int(pos_i64[-1]) + 1
        self.seq_lens_cpu[0] = max_seq_len
        self.qsl_cpu[0] = 0
        self.qsl_cpu[1] = rows
        self.row_seq_ids_cpu[:rows].zero_()

        self.tokens_gpu[:rows].copy_(self.tokens_cpu[:rows], non_blocking=True)
        self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
        self.rope_positions_gpu[:rows].copy_(self.rope_positions_cpu[:rows], non_blocking=True)
        self.req_slots_gpu[:rows].copy_(self.req_slots_cpu[:rows], non_blocking=True)
        self.slot_mapping_gpu[:rows].copy_(self.slot_mapping_cpu[:rows], non_blocking=True)
        self.block_table_gpu[0, :pt_cols].copy_(
            self.block_table_cpu[0, :pt_cols], non_blocking=True
        )
        self.seq_lens_gpu[:1].copy_(self.seq_lens_cpu[:1], non_blocking=True)
        self.qsl_gpu[:2].copy_(self.qsl_cpu[:2], non_blocking=True)
        self.row_seq_ids_gpu[:rows].copy_(self.row_seq_ids_cpu[:rows], non_blocking=True)
        self._cpu_stage_event.record()
        self._cpu_stage_dirty = True

        return self._forward_mtp(
            tokens_gpu=self.tokens_gpu[:rows],
            positions_gpu=self.positions_gpu[:rows],
            rope_positions_gpu=self.rope_positions_gpu[:rows],
            req_slots_gpu=self.req_slots_gpu[:rows],
            slot_mapping_gpu=self.slot_mapping_gpu[:rows],
            block_table_gpu=self.block_table_gpu[:1],
            seq_lens_gpu=self.seq_lens_gpu[:1],
            query_start_loc_gpu=self.qsl_gpu[:2],
            row_seq_ids_gpu=self.row_seq_ids_gpu[:rows],
            multi_hidden_in=multi_hidden,
            rows=rows,
            num_seqs=1,
            max_q_len=rows,
            is_decode=(rows == 1),
            max_seq_len=max_seq_len,
        )

    @torch.inference_mode()
    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        token_ids: np.ndarray,
        positions: np.ndarray,
        req_slot_ids: np.ndarray,
        query_start_loc: np.ndarray,
        page_table_np: np.ndarray,
        target_multi_hidden: torch.Tensor,
        apc_restored_seq_indices: set[int] | frozenset[int] | None = None,
    ) -> dict[int, list[int]]:
        """Update MTP KV cache for accepted tokens and draft K future tokens per sequence."""
        runner = self.runner
        by_seq = {seq.batch_index: seq for seq in verified}
        restored_seqs = apc_restored_seq_indices or ()
        k = self.num_draft_tokens
        max_ctx = min(
            int(runner.max_model_len),
            int(runner.max_pages_per_seq * runner.page_block_tokens),
        )
        # Collect active sequences that need draft tokens after handling chunked prefill tails
        step_slots: list[int] = []
        step_start_pos: list[int] = []
        restored_slots: list[int] = []
        for seq_idx in range(len(query_start_loc) - 1):
            begin = int(query_start_loc[seq_idx])
            end = int(query_start_loc[seq_idx + 1])
            if end <= begin:
                continue
            slot_i = int(req_slot_ids[begin])
            step_slots.append(slot_i)
            step_start_pos.append(int(positions[begin]))
            if seq_idx in restored_seqs:
                restored_slots.append(slot_i)

        step_bypassed = update_qwen4_mtp_bypass_state(
            step_slots=step_slots,
            start_positions=step_start_pos,
            verified_slots=(seq.req_slot for seq in verified),
            bypassed_slots=self._bypassed_slots,
            max_batch_size=self.max_batch_size,
            restored_slots=restored_slots,
        )
        for bypassed_slot in step_bypassed:
            self._pending_chunk_tail.pop(bypassed_slot, None)
        if len(step_bypassed) == len(step_slots):
            return {}

        active_items: list[
            tuple[int, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, np.ndarray]
        ] = []

        for seq_idx in range(len(query_start_loc) - 1):
            begin = int(query_start_loc[seq_idx])
            end = int(query_start_loc[seq_idx + 1])
            if end <= begin:
                continue
            sequence = by_seq.get(seq_idx)
            req_slot = int(req_slot_ids[begin])
            if req_slot in step_bypassed:
                continue
            pt_row = page_table_np[req_slot]
            start_pos = int(positions[begin])
            is_continuing_prefill = (
                start_pos > 0
                and seq_idx not in restored_seqs
                and (sequence is None or len(sequence.rows) == 1)
            )

            # Partial chunked prefill: shift tokens left by 1 against target_multi_hidden
            if sequence is None:
                prev_tail = self._pending_chunk_tail.pop(req_slot, None)
                if (
                    prev_tail is not None
                    and is_continuing_prefill
                    and prev_tail[0] + 1 == start_pos
                    and prev_tail[0] < max_ctx
                ):
                    prev_pos, prev_h = prev_tail
                    self._stage_and_run_seq(
                        tokens=np.array([token_ids[begin]], dtype=np.int64),
                        positions=np.array([prev_pos], dtype=np.int32),
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=prev_h,
                    )
                if end - begin > 1:
                    self._stage_and_run_seq(
                        tokens=token_ids[begin + 1 : end],
                        positions=positions[begin : end - 1],
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=target_multi_hidden[begin : end - 1],
                    )
                self._pending_chunk_tail[req_slot] = (
                    int(positions[end - 1]),
                    target_multi_hidden[end - 1 : end].clone(),
                )
                continue

            prev_tail = self._pending_chunk_tail.pop(req_slot, None)
            if (
                prev_tail is not None
                and is_continuing_prefill
                and prev_tail[0] + 1 == start_pos
                and prev_tail[0] < max_ctx
            ):
                prev_pos, prev_h = prev_tail
                self._stage_and_run_seq(
                    tokens=np.array([token_ids[begin]], dtype=np.int64),
                    positions=np.array([prev_pos], dtype=np.int32),
                    req_slot=req_slot,
                    page_table_row=pt_row,
                    multi_hidden=prev_h,
                )

            if len(sequence.rows) == 1 and end - begin > 1:
                mtp_tokens = np.empty(end - begin, dtype=np.int64)
                mtp_tokens[:-1] = token_ids[begin + 1 : end]
                mtp_tokens[-1] = sequence.accepted_tokens[0]
                mtp_positions = positions[begin:end].astype(np.int32, copy=False)
                mtp_hidden = target_multi_hidden[begin:end]
                src_rows_np = np.arange(begin, end, dtype=np.int64)
            else:
                m_acc = len(sequence.accepted_tokens)
                mtp_tokens = np.asarray(sequence.accepted_tokens, dtype=np.int64)
                acc_rows = sequence.rows[:m_acc]
                r0 = acc_rows[0]
                if acc_rows == tuple(range(r0, r0 + m_acc)):
                    mtp_positions = positions[r0 : r0 + m_acc].astype(np.int32, copy=False)
                    mtp_hidden = target_multi_hidden[r0 : r0 + m_acc]
                    src_rows_np = np.arange(r0, r0 + m_acc, dtype=np.int64)
                else:
                    row_list = list(acc_rows)
                    src_rows_np = np.asarray(row_list, dtype=np.int64)
                    mtp_positions = positions[row_list].astype(np.int32, copy=False)
                    mtp_hidden = target_multi_hidden[
                        torch.from_numpy(src_rows_np).to(self.device)
                    ]

            if not (int(mtp_positions[0]) >= 0 and int(mtp_positions[-1]) < max_ctx):
                valid_ctx = (mtp_positions >= 0) & (mtp_positions < max_ctx)
                if not bool(np.all(valid_ctx)):
                    if not bool(np.any(valid_ctx)):
                        continue
                    mtp_tokens = mtp_tokens[valid_ctx]
                    mtp_positions = mtp_positions[valid_ctx]
                    src_rows_np = src_rows_np[valid_ctx]
                    mtp_hidden = mtp_hidden[
                        torch.from_numpy(np.flatnonzero(valid_ctx)).to(self.device)
                    ]

            active_items.append(
                (req_slot, mtp_tokens, mtp_positions, pt_row, mtp_hidden, src_rows_np)
            )

        if not active_items:
            return {}

        n_active = len(active_items)
        pt_cols = int(page_table_np.shape[1])
        last_positions = [int(item[2][-1]) for item in active_items]
        max_last_pos = max(last_positions)
        max_m = max(int(item[1].shape[0]) for item in active_items)
        full_is_lc = (
            not runner._disable_sparse_indexer and max_last_pos + k > self.cfg.indexer_budget
        )
        full_bucket = 0
        active_full_graph: torch.cuda.CUDAGraph | None = None
        if target_multi_hidden is runner.target_multi_hidden_buf:
            if full_is_lc:
                if (
                    n_active > 0
                    and 0 < max_m <= k + 1
                    and k > 0
                    and max_last_pos + k <= max_ctx
                ):
                    sel_f = select_qwen4_longctx_graph(
                        n_active, max_last_pos + k, self.longctx_mtp_full_graphs
                    )
                    if sel_f is not None:
                        _, full_bucket, active_full_graph = sel_f
            else:
                cand_f = select_qwen4_mtp_full_bucket(
                    num_active=n_active,
                    max_m=max_m,
                    max_last_pos=max_last_pos,
                    num_draft_tokens=k,
                    max_ctx=max_ctx,
                    captured_buckets=self.mtp_full_graphs,
                )
                if cand_f > 0:
                    full_bucket = cand_f
                    active_full_graph = self.mtp_full_graphs[cand_f]

        # Fast path: single fused CUDA Graph replay covering Step 0 accept + Steps 1..K-1 tail
        if full_bucket > 0:
            if self._cpu_stage_dirty:
                self._cpu_stage_event.synchronize()
                self._cpu_stage_dirty = False
            b = full_bucket
            width = k + 1
            max_rows = b * width
            fnp = self._full_slab.np
            tok_c = fnp["tokens"]
            pos_c = fnp["positions"]
            rpos_c = fnp["rope_positions"]
            rs_c = fnp["req_slots"]
            sm_c = fnp["slot_mapping"]
            rseq_c = fnp["row_seq_ids"]
            src_r_c = fnp["accept_src_rows"]
            qsl_c = fnp["qsl"]
            sl_c = fnp["seq_lens"]
            bt_c = self._block_table_np[:b, :pt_cols]
            last_rows_c = fnp["batch_last_rows"]
            rs_t = fnp["tail_req_slots"]
            pos_t = fnp["tail_positions"]
            rpos_t = fnp["tail_rope_positions"]
            sm_t = fnp["tail_slot_mapping"]
            sl_t = fnp["tail_seq_lens"]

            cur = 0
            qsl_c[0] = 0
            blk = runner.page_block_tokens
            max_col = pt_cols - 1
            deltas_np = getattr(runner, "_slot_mrope_deltas_np", None)
            has_deltas = deltas_np is not None and bool(np.any(deltas_np))
            for idx_s, (req_slot, mtp_tokens, mtp_positions, pt_row, _, src_rows_np) in enumerate(
                active_items
            ):
                m_i = int(mtp_tokens.shape[0])
                delta = (
                    int(deltas_np[req_slot])
                    if (has_deltas and 0 <= req_slot < len(deltas_np))
                    else 0
                )
                pos_i32 = mtp_positions.astype(np.int32, copy=False)
                tok_c[cur : cur + m_i] = mtp_tokens.astype(np.int64, copy=False)
                pos_c[cur : cur + m_i] = pos_i32
                rpos_c[cur : cur + m_i] = (
                    np.maximum(0, pos_i32 + delta) if delta != 0 else pos_i32
                )
                rs_c[cur : cur + m_i] = req_slot
                rseq_c[cur : cur + m_i] = idx_s
                src_r_c[cur : cur + m_i] = src_rows_np
                pos_i64 = mtp_positions.astype(np.int64, copy=False)
                p_col = np.clip(pos_i64 // blk, 0, max_col)
                phys_p = pt_row[p_col].astype(np.int64)
                sm_c[cur : cur + m_i] = phys_p * blk + (pos_i64 % blk)
                bt_c[idx_s] = pt_row
                lp = last_positions[idx_s]
                sl_c[idx_s] = lp + 1
                last_rows_c[idx_s] = cur + m_i - 1
                cur += m_i
                qsl_c[idx_s + 1] = cur
                rs_t[idx_s] = req_slot

            if k > 1:
                lp_arr = np.asarray(last_positions, dtype=np.int64)
                steps = np.arange(1, k, dtype=np.int64)[:, None]
                np_pos = lp_arr[None, :] + steps
                pos_t[: k - 1, :n_active] = np_pos.astype(np.int32)
                if has_deltas:
                    d_arr = np.asarray(
                        [
                            int(deltas_np[rs]) if 0 <= rs < len(deltas_np) else 0
                            for rs in rs_t[:n_active]
                        ],
                        dtype=np.int64,
                    )
                    rpos_t[: k - 1, :n_active] = np.maximum(0, np_pos + d_arr[None, :]).astype(
                        np.int32
                    )
                else:
                    rpos_t[: k - 1, :n_active] = pos_t[: k - 1, :n_active]
                tp_col = np.minimum(np_pos // blk, max_col)
                seq_idx_arr = np.arange(n_active, dtype=np.int64)[None, :]
                t_phys = bt_c[seq_idx_arr, tp_col].astype(np.int64)
                sm_t[: k - 1, :n_active] = t_phys * blk + (np_pos % blk)
                sl_t[: k - 1, :n_active] = (np_pos + 1).astype(np.int32)

            if cur < max_rows:
                tok_c[cur:max_rows] = 0
                pos_c[cur:max_rows] = 0
                rpos_c[cur:max_rows] = 0
                rs_c[cur:max_rows] = runner.dummy_slot
                sm_c[cur:max_rows] = -1
                rseq_c[cur:max_rows] = 0
                src_r_c[cur:max_rows] = 0
            if n_active < b:
                qsl_c[n_active + 1 : b + 1] = cur
                sl_c[n_active:b] = 1
                last_rows_c[n_active:b] = 0
                bt_c[n_active:b] = self.dummy_kv_page
                rs_t[n_active:b] = runner.dummy_slot
                if k > 1:
                    pos_t[: k - 1, n_active:b] = 0
                    rpos_t[: k - 1, n_active:b] = 0
                    sm_t[: k - 1, n_active:b] = -1
                    sl_t[: k - 1, n_active:b] = 1

            self._full_slab.copy_to_device()
            self.block_table_gpu[:b, :pt_cols].copy_(
                self.block_table_cpu[:b, :pt_cols], non_blocking=True
            )

            assert active_full_graph is not None
            active_full_graph.replay()
            self.draft_tokens_cpu[:n_active].copy_(
                self.tail_draft_out_gpu[:n_active], non_blocking=True
            )
            self._draft_done_event.record()
            self._draft_done_event.synchronize()
            drafts_np = self._draft_tokens_np[:n_active]
            return {
                active_items[i][0]: [int(drafts_np[i, j]) for j in range(k)]
                for i in range(n_active)
            }

        # Fallback Step 0 (prefill chunks with max_m > K+1 or near max_ctx)
        if n_active == 1:
            req_slot, mtp_tokens, mtp_positions, pt_row, mtp_hidden, _ = active_items[0]
            sample_h, multi_h = self._stage_and_run_seq(
                tokens=mtp_tokens,
                positions=mtp_positions,
                req_slot=req_slot,
                page_table_row=pt_row,
                multi_hidden=mtp_hidden,
            )
            runner._sample_rows_into_argmax(sample_h[-1:], None, 1, all_ranks=True)
            self.draft_tokens_gpu[0, 0].copy_(runner.out_tokens_gpu[0, 0])
            self.step_multi_h_buf[:1].copy_(multi_h[-1:])
        else:
            if self._cpu_stage_dirty:
                self._cpu_stage_event.synchronize()
                self._cpu_stage_dirty = False
            total_m = sum(int(item[1].shape[0]) for item in active_items)
            max_last_pos_acc = max_last_pos

            tok_c = self.tokens_cpu[:total_m].numpy()
            pos_c = self.positions_cpu[:total_m].numpy()
            rpos_c = self.rope_positions_cpu[:total_m].numpy()
            rs_c = self.req_slots_cpu[:total_m].numpy()
            sm_c = self.slot_mapping_cpu[:total_m].numpy()
            rseq_c = self.row_seq_ids_cpu[:total_m].numpy()
            qsl_c = self.qsl_cpu[: n_active + 1].numpy()
            sl_c = self.seq_lens_cpu[:n_active].numpy()
            bt_c = self.block_table_cpu[:n_active, :pt_cols].numpy()
            last_rows_c = self.batch_last_rows_cpu[:n_active].numpy()

            cur = 0
            qsl_c[0] = 0
            hidden_chunks: list[torch.Tensor] = []
            max_col = pt_cols - 1
            for idx_s, (req_slot, mtp_tokens, mtp_positions, pt_row, mtp_hidden, _) in enumerate(
                active_items
            ):
                m_i = int(mtp_tokens.shape[0])
                delta = self._slot_mrope_delta(req_slot)
                pos_i32 = mtp_positions.astype(np.int32, copy=False)
                tok_c[cur : cur + m_i] = mtp_tokens.astype(np.int64, copy=False)
                pos_c[cur : cur + m_i] = pos_i32
                rpos_c[cur : cur + m_i] = np.maximum(0, pos_i32 + delta)
                rs_c[cur : cur + m_i] = req_slot
                rseq_c[cur : cur + m_i] = idx_s
                pos_i64 = mtp_positions.astype(np.int64, copy=False)
                p_col = np.clip(pos_i64 // runner.page_block_tokens, 0, max_col)
                phys_p = pt_row[p_col].astype(np.int64)
                sm_c[cur : cur + m_i] = (
                    phys_p * runner.page_block_tokens + (pos_i64 % runner.page_block_tokens)
                )
                bt_c[idx_s] = pt_row
                sl_c[idx_s] = int(pos_i64[-1]) + 1
                last_rows_c[idx_s] = cur + m_i - 1
                cur += m_i
                qsl_c[idx_s + 1] = cur
                hidden_chunks.append(mtp_hidden)

            self.tokens_gpu[:total_m].copy_(self.tokens_cpu[:total_m], non_blocking=True)
            self.positions_gpu[:total_m].copy_(self.positions_cpu[:total_m], non_blocking=True)
            self.rope_positions_gpu[:total_m].copy_(
                self.rope_positions_cpu[:total_m], non_blocking=True
            )
            self.req_slots_gpu[:total_m].copy_(self.req_slots_cpu[:total_m], non_blocking=True)
            self.slot_mapping_gpu[:total_m].copy_(
                self.slot_mapping_cpu[:total_m], non_blocking=True
            )
            self.row_seq_ids_gpu[:total_m].copy_(
                self.row_seq_ids_cpu[:total_m], non_blocking=True
            )
            self.qsl_gpu[: n_active + 1].copy_(self.qsl_cpu[: n_active + 1], non_blocking=True)
            self.seq_lens_gpu[:n_active].copy_(self.seq_lens_cpu[:n_active], non_blocking=True)
            self.block_table_gpu[:n_active, :pt_cols].copy_(
                self.block_table_cpu[:n_active, :pt_cols], non_blocking=True
            )
            self.batch_last_rows_gpu[:n_active].copy_(
                self.batch_last_rows_cpu[:n_active], non_blocking=True
            )
            self._cpu_stage_event.record()
            self._cpu_stage_dirty = True
            batched_hidden = torch.cat(hidden_chunks, dim=0)

            sample_h, multi_h = self._forward_mtp(
                tokens_gpu=self.tokens_gpu[:total_m],
                positions_gpu=self.positions_gpu[:total_m],
                rope_positions_gpu=self.rope_positions_gpu[:total_m],
                req_slots_gpu=self.req_slots_gpu[:total_m],
                slot_mapping_gpu=self.slot_mapping_gpu[:total_m],
                block_table_gpu=self.block_table_gpu[:n_active],
                seq_lens_gpu=self.seq_lens_gpu[:n_active],
                query_start_loc_gpu=self.qsl_gpu[: n_active + 1],
                row_seq_ids_gpu=self.row_seq_ids_gpu[:total_m],
                multi_hidden_in=batched_hidden,
                rows=total_m,
                num_seqs=n_active,
                max_q_len=max_m,
                is_decode=False,
                max_seq_len=max_last_pos_acc + 1,
            )
            runner._sample_rows_into_argmax(
                sample_h, self.batch_last_rows_gpu[:n_active], n_active, all_ranks=True
            )
            self.draft_tokens_gpu[:n_active, 0].copy_(runner.out_tokens_gpu[:n_active, 0])
            torch.index_select(
                multi_h, 0, self.batch_last_rows_gpu[:n_active], out=self.step_multi_h_buf[:n_active]
            )

        # Steps 1..K-1: Batched CUDA Graph tail for ALL n_active sequences simultaneously
        tail_is_lc = full_is_lc
        tail_bucket = 0
        active_tail_graph: torch.cuda.CUDAGraph | None = None
        if tail_is_lc:
            sel_t = select_qwen4_longctx_graph(
                n_active, max_last_pos + k, self.longctx_mtp_tail_graphs
            )
            if sel_t is not None:
                _, tail_bucket, active_tail_graph = sel_t
        else:
            cand_t = select_qwen4_mtp_tail_bucket(n_active, self.mtp_tail_graphs)
            if cand_t > 0:
                tail_bucket = cand_t
                active_tail_graph = self.mtp_tail_graphs[cand_t]
        n_drafted_per_seq = [1] * n_active
        max_col = pt_cols - 1

        if k > 1 and tail_bucket > 0 and max_last_pos + k <= max_ctx:
            if self._cpu_stage_dirty:
                self._cpu_stage_event.synchronize()
                self._cpu_stage_dirty = False
            b = tail_bucket
            rs_t = self.tail_req_slots_cpu[:b].numpy()
            bt_t = self.block_table_cpu[:b, :pt_cols].numpy()
            pos_t = self.tail_positions_cpu[: k - 1, :b].numpy()
            rpos_t = self.tail_rope_positions_cpu[: k - 1, :b].numpy()
            sm_t = self.tail_slot_mapping_cpu[: k - 1, :b].numpy()
            sl_t = self.tail_seq_lens_cpu[: k - 1, :b].numpy()

            for i, (req_slot, _, _, pt_row, _, _) in enumerate(active_items):
                rs_t[i] = req_slot
                bt_t[i] = pt_row
                lp = last_positions[i]
                delta = self._slot_mrope_delta(req_slot)
                for step in range(1, k):
                    np_pos = lp + step
                    p_col = min(np_pos // runner.page_block_tokens, max_col)
                    phys_p = int(pt_row[p_col])
                    pos_t[step - 1, i] = np_pos
                    rpos_t[step - 1, i] = max(0, np_pos + delta)
                    sm_t[step - 1, i] = (
                        phys_p * runner.page_block_tokens + (np_pos % runner.page_block_tokens)
                    )
                    sl_t[step - 1, i] = np_pos + 1
                n_drafted_per_seq[i] = k

            if b > n_active:
                rs_t[n_active:b] = runner.dummy_slot
                bt_t[n_active:b] = self.dummy_kv_page
                pos_t[:, n_active:b] = 0
                rpos_t[:, n_active:b] = 0
                sm_t[:, n_active:b] = -1
                sl_t[:, n_active:b] = 1

            self.tail_req_slots_gpu[:b].copy_(self.tail_req_slots_cpu[:b], non_blocking=True)
            self.block_table_gpu[:b, :pt_cols].copy_(
                self.block_table_cpu[:b, :pt_cols], non_blocking=True
            )
            self.tail_positions_gpu[: k - 1, :b].copy_(
                self.tail_positions_cpu[: k - 1, :b], non_blocking=True
            )
            self.tail_rope_positions_gpu[: k - 1, :b].copy_(
                self.tail_rope_positions_cpu[: k - 1, :b], non_blocking=True
            )
            self.tail_slot_mapping_gpu[: k - 1, :b].copy_(
                self.tail_slot_mapping_cpu[: k - 1, :b], non_blocking=True
            )
            self.tail_seq_lens_gpu[: k - 1, :b].copy_(
                self.tail_seq_lens_cpu[: k - 1, :b], non_blocking=True
            )
            if b > n_active:
                runner.out_tokens_gpu[n_active:b, 0].zero_()
                self.step_multi_h_buf[n_active:b].zero_()

            assert active_tail_graph is not None
            active_tail_graph.replay()
            self.draft_tokens_gpu[:n_active, 1:k].copy_(self.tail_draft_out_gpu[:n_active, 1:k])
        elif k > 1:
            if self._cpu_stage_dirty:
                self._cpu_stage_event.synchronize()
                self._cpu_stage_dirty = False
            rs_t = self.tail_req_slots_cpu[:n_active].numpy()
            bt_t = self.block_table_cpu[:n_active, :pt_cols].numpy()
            for i, (req_slot, _, _, pt_row, _, _) in enumerate(active_items):
                rs_t[i] = req_slot
                bt_t[i] = pt_row
            self.tail_req_slots_gpu[:n_active].copy_(
                self.tail_req_slots_cpu[:n_active], non_blocking=True
            )
            self.block_table_gpu[:n_active, :pt_cols].copy_(
                self.block_table_cpu[:n_active, :pt_cols], non_blocking=True
            )
            for step in range(1, k):
                if max_last_pos + step >= max_ctx:
                    break
                pos_s = self.tail_positions_cpu[step - 1, :n_active].numpy()
                rpos_s = self.tail_rope_positions_cpu[step - 1, :n_active].numpy()
                sm_s = self.tail_slot_mapping_cpu[step - 1, :n_active].numpy()
                sl_s = self.tail_seq_lens_cpu[step - 1, :n_active].numpy()
                for i, (req_slot, _, _, pt_row, _, _) in enumerate(active_items):
                    np_pos = min(last_positions[i] + step, max_ctx - 1)
                    p_col = min(np_pos // runner.page_block_tokens, max_col)
                    phys_p = int(pt_row[p_col])
                    pos_s[i] = np_pos
                    rpos_s[i] = max(0, np_pos + self._slot_mrope_delta(req_slot))
                    sm_s[i] = (
                        phys_p * runner.page_block_tokens + (np_pos % runner.page_block_tokens)
                    )
                    sl_s[i] = np_pos + 1
                    n_drafted_per_seq[i] = step + 1
                self.tail_tokens_gpu[:n_active].copy_(
                    runner.out_tokens_gpu[:n_active, 0].to(torch.int64)
                )
                self.tail_positions_gpu[step - 1, :n_active].copy_(
                    self.tail_positions_cpu[step - 1, :n_active], non_blocking=True
                )
                self.tail_rope_positions_gpu[step - 1, :n_active].copy_(
                    self.tail_rope_positions_cpu[step - 1, :n_active], non_blocking=True
                )
                self.tail_slot_mapping_gpu[step - 1, :n_active].copy_(
                    self.tail_slot_mapping_cpu[step - 1, :n_active], non_blocking=True
                )
                self.tail_seq_lens_gpu[step - 1, :n_active].copy_(
                    self.tail_seq_lens_cpu[step - 1, :n_active], non_blocking=True
                )
                sh_s, mh_s = self._forward_mtp(
                    tokens_gpu=self.tail_tokens_gpu[:n_active],
                    positions_gpu=self.tail_positions_gpu[step - 1, :n_active],
                    rope_positions_gpu=self.tail_rope_positions_gpu[step - 1, :n_active],
                    req_slots_gpu=self.tail_req_slots_gpu[:n_active],
                    slot_mapping_gpu=self.tail_slot_mapping_gpu[step - 1, :n_active],
                    block_table_gpu=self.block_table_gpu[:n_active],
                    seq_lens_gpu=self.tail_seq_lens_gpu[step - 1, :n_active],
                    query_start_loc_gpu=self.tail_qsl_gpu[: n_active + 1],
                    row_seq_ids_gpu=self.tail_row_seq_ids_gpu[:n_active],
                    multi_hidden_in=self.step_multi_h_buf[:n_active],
                    rows=n_active,
                    num_seqs=n_active,
                    max_q_len=1,
                    is_decode=True,
                    max_seq_len=max_last_pos + step + 1,
                )
                runner._sample_rows_into_argmax(sh_s, None, n_active, all_ranks=True)
                self.draft_tokens_gpu[:n_active, step].copy_(runner.out_tokens_gpu[:n_active, 0])
                self.step_multi_h_buf[:n_active].copy_(mh_s)

        self.draft_tokens_cpu[:n_active].copy_(self.draft_tokens_gpu[:n_active], non_blocking=True)
        self._draft_done_event.record()
        self._draft_done_event.synchronize()
        self._cpu_stage_dirty = False
        drafts_np = self.draft_tokens_cpu[:n_active].numpy()
        return {
            active_items[i][0]: [int(drafts_np[i, j]) for j in range(n_drafted_per_seq[i])]
            for i in range(n_active)
        }
