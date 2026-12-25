# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Qwen4-35B-A3B 1-layer QSA+MoE Multi-Token Predictor on Huawei Ascend 910C.

Matches `Qwen4ExpMultiTokenPredictor` (`residual_linear_shared` fusion):
  1. `e_norm = GemmaRMSNorm_2048(embed(input_ids), pre_fc_norm_embedding)`
  2. `h_norm = GemmaRMSNorm_8192_UNGROUPED(target_multi_hidden, pre_fc_norm_hidden)`
  3. `fc_emb = e_norm @ fc_embedding.T`, `fc_hid = h_norm.view(T, 4, 2048) @ fc_hidden.T`
  4. `hyper = bf16(fc_hid + fc_emb[:, None, :]).reshape(T, 8192)`
  5. `mtp.layers.0`: full QSA (dense `<= 2051` & Block-4 sparse `> 2051`) + Zero-A2A EP MoE + HC
  6. `mtp.hyper_connection_mixer` (`has_inject=False`) -> `(sample_hidden, multi_hidden_out)`
  7. Shared target `lm_head` + `comm.top1_argmax` -> next draft token; `multi_hidden_out` carries
     into autoregressive tail steps `1..K-1` with NPUGraph-safe `idx_k_tail` save/restore.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_bf16_gemm
from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    cast_weight_nz,
    choose_qsa_splitk,
    qwen4_qsa_prefill_dense_fia,
    qwen4_qsa_prefill_sparse_fia,
)
from xengine_worker.models._qwen4_common import (
    QWEN4_VERIFY_GRAPH_BUCKETS,
    classify_qwen4_mtp_tail_regime,
    compute_qwen4_active_pages,
    resolve_qwen4_effective_mtp_k,
    select_qwen4_mtp_full_bucket,
    select_qwen4_mtp_tail_bucket,
    should_prune_qwen4_mtp_step0_rows,
    update_qwen4_mtp_bypass_slots,
)
from xengine_worker.spec_decode import VerifiedSequence


class Qwen4MtpAscendDrafter:
    """1-layer QSA+MoE Multi-Token Predictor for Qwen4-35B-A3B on Ascend 910C."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.cfg = runner.cfg
        self.ops = runner.ops
        self.device = runner.device
        self.rank: int = int(runner.rank)
        self.world_size: int = int(runner.world_size)
        self.num_draft_tokens: int = int(runner.num_spec_tokens)
        self.eps: float = float(self.cfg.rms_norm_eps)
        self.sm_scale: float = 1.0 / math.sqrt(self.cfg.head_dim)
        self.dummy_kv_page: int = int(runner.dummy_kv_page)
        self.dummy_slot: int = int(runner.dummy_slot)
        self.max_batch_size: int = int(runner.mtp_max_batch_size)
        self._bypassed_slots: set[int] = set()
        self._pending_chunk_tail: dict[int, tuple[int, torch.Tensor]] = {}

        num_pages = self.dummy_kv_page + 1
        blk = runner.page_block_tokens
        hd = self.cfg.head_dim
        state_slots = runner.max_seqs + 1

        kv_shape = (
            (runner.n_kv_local, num_pages, blk, hd)
            if runner.n_kv_local > 1
            else (num_pages, blk, hd)
        )
        self.k_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=self.device)
        self.v_cache = torch.zeros(kv_shape, dtype=torch.bfloat16, device=self.device)
        self.idx_k_comp_cache = torch.zeros(
            (num_pages, blk // self.cfg.indexer_compress_ratio, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.idx_k_tails = torch.zeros(
            (state_slots, self.cfg.indexer_compress_ratio - 1, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )

        self._load_weights()
        self.lm_head_w_i8_t: torch.Tensor | None = None
        self.lm_head_w_sc_bf16: torch.Tensor | None = None
        self._init_w8a8_lm_head()

        mt = runner.max_step_tokens
        max_b = runner.max_seqs
        k = max(1, self.num_draft_tokens)
        h = self.cfg.hidden_size
        hc_h = self.cfg.hc_hidden

        # Host pinned staging & NPU staging buffers
        self.tokens_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.req_slots_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
        self.slot_mapping_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.block_table_cpu = torch.full(
            (max_b, runner.max_pages_per_seq),
            self.dummy_kv_page,
            dtype=torch.int32,
            pin_memory=True,
        )
        self.qsl_cpu = torch.zeros(max_b + 1, dtype=torch.int32, pin_memory=True)
        self.row_seq_ids_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.accept_src_rows_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.batch_last_rows_cpu = torch.zeros(max_b, dtype=torch.int64, pin_memory=True)
        self.tail_positions_cpu = torch.zeros((max(1, k - 1), max_b), dtype=torch.int32, pin_memory=True)
        self.tail_slot_mapping_cpu = torch.full(
            (max(1, k - 1), max_b), -1, dtype=torch.int64, pin_memory=True
        )
        self.tail_req_slots_cpu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, pin_memory=True)

        self.tokens_npu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.positions_npu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.req_slots_npu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, device=self.device)
        self.slot_mapping_npu = torch.full((mt,), -1, dtype=torch.int64, device=self.device)
        self.block_table_npu = torch.full(
            (max_b, runner.max_pages_per_seq),
            self.dummy_kv_page,
            dtype=torch.int32,
            device=self.device,
        )
        self.qsl_npu = torch.zeros(max_b + 1, dtype=torch.int32, device=self.device)
        self.row_seq_ids_npu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.accept_src_rows_npu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.batch_last_rows_npu = torch.zeros(max_b, dtype=torch.int64, device=self.device)
        self.tail_positions_npu = torch.zeros((max(1, k - 1), max_b), dtype=torch.int32, device=self.device)
        self.tail_slot_mapping_npu = torch.full(
            (max(1, k - 1), max_b), -1, dtype=torch.int64, device=self.device
        )
        self.tail_req_slots_npu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, device=self.device)
        self.tail_row_seq_ids_npu = torch.arange(max_b, dtype=torch.int32, device=self.device)

        # Workspace buffers for single-replay MTP full NPUGraphs
        self.e_norm_buf = torch.empty((mt, h), dtype=torch.bfloat16, device=self.device)
        self.h_norm_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=self.device)
        self.hyper_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=self.device)
        self.hc_norm_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=self.device)
        self.step_multi_h_buf = torch.empty((max_b, hc_h), dtype=torch.bfloat16, device=self.device)
        self.accept_h_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=self.device)
        self.saved_idx_k_tail_buf = torch.zeros(
            (max_b, self.cfg.indexer_compress_ratio - 1, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.draft_out_tokens_npu = torch.zeros((k, max_b), dtype=torch.int32, device=self.device)
        self.draft_out_tokens_cpu = torch.zeros((k, max_b), dtype=torch.int32, pin_memory=True)
        self.step_tok_i64_buf = torch.zeros(max_b, dtype=torch.int64, device=self.device)
        self.mtp_local_logits_buf = torch.empty(
            (max_b, runner.vocab_per_rank), dtype=torch.bfloat16, device=self.device
        )
        # Static post-prologue last-row gather buffers for MTP Step-0 pruning (rows -> num_seqs)
        self.step0_q_buf = torch.empty(
            (max_b, runner.n_q_local, hd), dtype=torch.bfloat16, device=self.device
        )
        self.step0_g_buf = torch.empty(
            (max_b, runner.n_q_local, hd), dtype=torch.bfloat16, device=self.device
        )
        self.step0_iq_buf = torch.empty(
            (max_b, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.step0_pos_buf = torch.zeros(max_b, dtype=torch.int32, device=self.device)
        self.step0_rseq_buf = torch.zeros(max_b, dtype=torch.int32, device=self.device)
        self.step0_inj_buf = torch.empty(
            (max_b, self.cfg.hc_count), dtype=torch.bfloat16, device=self.device
        )
        self.step0_hyper_buf = torch.empty((max_b, hc_h), dtype=torch.bfloat16, device=self.device)

        self.mtp_full_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.mtp_full_graphs_high_batch: dict[int, torch.npu.NPUGraph] = {}
        self.mtp_full_fia_tasks: dict[int, list[Any]] = {}
        self.mtp_full_fia_tasks_high_batch: dict[int, list[Any]] = {}
        self.longctx_mtp_full_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_mtp_full_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.mtp_tail_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.mtp_tail_graphs_high_batch: dict[int, torch.npu.NPUGraph] = {}
        self.mtp_tail_fia_tasks: dict[int, list[Any]] = {}
        self.mtp_tail_fia_tasks_high_batch: dict[int, list[Any]] = {}
        self.mtp_contig_fia_ws: torch.Tensor | None = None
        self.longctx_mtp_tail_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_mtp_tail_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.mtp_prefill_full_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.mtp_prefill_full_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.mtp_prefill_fia_tasks: dict[
            tuple[int, int],
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.mtp_prefill_fia_tasks_high_batch: dict[
            tuple[int, int],
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.longctx_mtp_prefill_full_graphs: dict[tuple[int, int, int], torch.npu.NPUGraph] = {}
        self.longctx_mtp_prefill_full_graphs_high_batch: dict[
            tuple[int, int, int], torch.npu.NPUGraph
        ] = {}
        self.longctx_mtp_prefill_fia_tasks: dict[
            tuple[int, int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.longctx_mtp_prefill_fia_tasks_high_batch: dict[
            tuple[int, int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}

    def _load_weights(self) -> None:
        r = self.runner
        rd = r._reader
        nz = r.use_nz_weights
        dev = self.device

        self.pre_fc_norm_emb_w = rd.get("mtp.pre_fc_norm_embedding.weight", dev)
        self.pre_fc_norm_hid_w = rd.get("mtp.pre_fc_norm_hidden.weight", dev)
        self.fc_emb_w_t = cast_weight_nz(
            rd.get("mtp.fc_embedding.weight", dev).transpose(0, 1).contiguous(), enable=nz
        )
        self.fc_hid_w_t = cast_weight_nz(
            rd.get("mtp.fc_hidden.weight", dev).contiguous(), enable=nz
        ).t()
        self.layer = r._load_qsa_moe_layer("mtp.layers.0.", qsa_idx=0)
        self.final_hc = r._load_hc_weights("mtp.hyper_connection_mixer.", has_inject=False)

    def _init_w8a8_lm_head(self) -> None:
        r = self.runner
        lm_raw = getattr(r, "_lm_head_w_raw", None)
        use_nz_i8 = bool(getattr(r, "use_nz_int8_weights", r.use_nz_weights))
        if (
            lm_raw is None
            or r.no_aclnn
            or not use_nz_i8
            or self.device.type != "npu"
            or r._op_dispatch.dynamic_quant == "torch"
        ):
            return
        import torch_npu

        if not (
            hasattr(torch_npu, "npu_dynamic_quant")
            and hasattr(torch_npu, "npu_quant_matmul")
            and hasattr(torch_npu, "npu_format_cast")
        ):
            return
        w_f32 = lm_raw.float()
        w_sc = (w_f32.abs().amax(dim=1) / 127.0).clamp(min=1.0e-8)
        w_q = torch.clamp(torch.round(w_f32 / w_sc.unsqueeze(1)), -127, 127).to(torch.int8)
        w_q_t = w_q.transpose(0, 1).contiguous()
        self.lm_head_w_i8_t = cast_weight_nz(w_q_t, enable=True)
        self.lm_head_w_sc_bf16 = w_sc.to(torch.bfloat16).contiguous()

    def _project_mtp_logits(self, hidden: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self.lm_head_w_i8_t is not None and self.lm_head_w_sc_bf16 is not None:
            import torch_npu

            qx, qs = torch_npu.npu_dynamic_quant(hidden)
            return torch_npu.npu_quant_matmul(
                qx,
                self.lm_head_w_i8_t,
                self.lm_head_w_sc_bf16,
                pertoken_scale=qs,
                output_dtype=torch.bfloat16,
            )
        dense_bf16_gemm(hidden, self.runner.lm_head_w_t, out=out)
        return out

    def update_contig_fia_tasks(
        self,
        tasks: list[
            tuple[
                Any,
                Any,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor,
            ]
        ],
        kv_lens_per_step: list[list[int]],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        r = self.runner
        ws = self.mtp_contig_fia_ws
        if ws is None or not tasks:
            return
        us = r.fia_update_stream
        n_kv = max(1, int(r.n_kv_local))
        with torch.npu.stream(us):
            if wait_prev:
                r._wait_fia_prev_done(us)
            for idx, (handle, ev, q_4d, k_g, v_g, mask_g, out_4d) in enumerate(tasks):
                kv_lens = kv_lens_per_step[min(idx // n_kv, len(kv_lens_per_step) - 1)]
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_g,
                    v_g,
                    num_heads=r.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=mask_g,
                    sparse_mode=0,
                    workspace=ws,
                    out=[out_4d, r.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            r._record_fia_prev_done()

    def _forward_mtp(
        self,
        *,
        tokens_npu: torch.Tensor,
        positions_npu: torch.Tensor,
        req_slots_npu: torch.Tensor,
        slot_mapping_npu: torch.Tensor,
        block_table_npu: torch.Tensor,
        qsl_npu: torch.Tensor,
        row_seq_ids_npu: torch.Tensor,
        multi_hidden_in: torch.Tensor,
        rows: int,
        num_seqs: int,
        is_decode: bool,
        is_longctx: bool,
        max_kv_len: int,
        q_lens_list: list[int] | None = None,
        start_pos_list: list[int] | None = None,
        cu_q_lens_list: list[int] | None = None,
        kv_lens_list: list[int] | None = None,
        fia_verify_ws: torch.Tensor | None = None,
        fia_verify_tasks: list[Any] | None = None,
        fia_verify_cu_q: list[int] | None = None,
        fia_verify_kv_len: int = 0,
        fia_sparse_ws: torch.Tensor | None = None,
        fia_sparse_tasks: list[Any] | None = None,
        fia_contig_ws: torch.Tensor | None = None,
        fia_contig_tasks: list[Any] | None = None,
        fia_contig_kv_lens: list[int] | None = None,
        fia_contig_masked: bool = True,
        output_row_indices: torch.Tensor | None = None,
        out_hyper_buf: torch.Tensor | None = None,
        kv_cache_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.runner
        ops = self.ops
        lyr = self.layer

        # 1. Input fusion: residual_linear_shared
        emb = F.embedding(tokens_npu, r.embed_w)
        e_norm = ops.ungrouped_gemma_rmsnorm(emb, self.pre_fc_norm_emb_w, self.e_norm_buf[:rows], eps=self.eps)
        h_norm = ops.ungrouped_gemma_rmsnorm(
            multi_hidden_in.contiguous(),
            self.pre_fc_norm_hid_w,
            self.h_norm_buf[:rows],
            eps=self.eps,
        )
        fc_emb = dense_bf16_gemm(e_norm, self.fc_emb_w_t)
        fc_hid = dense_bf16_gemm(
            h_norm.view(rows * self.cfg.hc_count, self.cfg.hidden_size), self.fc_hid_w_t
        ).view(rows, self.cfg.hc_count, self.cfg.hidden_size)
        hyper = ops.mtp_fuse_streams(fc_emb, fc_hid, self.hyper_buf[:rows].view(rows, self.cfg.hc_count, self.cfg.hidden_size)).view(
            rows, self.cfg.hc_hidden
        )

        # 2. Attn HC pre-mix
        hc_n = ops.grouped_gemma_rmsnorm(hyper, lyr.attn_hc.norm_w, self.hc_norm_buf[:rows], eps=self.eps)
        ax, attn_inj = r._hc_pre_mix(hc_n, lyr.attn_hc)

        # 3. QSA forward (own KV + idx_k_comp_cache + idx_k_tails)
        qkv_dim = int(lyr.qsa.w_qkv_idx_t.shape[1])
        qkv_idx_need = rows * qkv_dim
        qkv_idx_out = (
            r.qkv_proj_buf.view(-1)[:qkv_idx_need].view(rows, qkv_dim)
            if qkv_idx_need <= r.qkv_proj_buf.numel()
            else None
        )
        qkv_idx = dense_bf16_gemm(ax, lyr.qsa.w_qkv_idx_t, out=qkv_idx_out)
        q_buf = r.q_buf[:rows]
        g_buf = r.gate_buf[:rows]
        iq_buf = r.idx_q_buf[:rows]
        ops.qsa_prologue(
            qkv_idx,
            lyr.qsa.q_norm_w,
            lyr.qsa.k_norm_w,
            lyr.qsa.idx_q_norm_w,
            lyr.qsa.idx_k_norm_w,
            r.cos_sin_table,
            positions_npu,
            slot_mapping_npu,
            qsl_npu,
            req_slots_npu,
            q_buf,
            g_buf,
            iq_buf,
            self.k_cache,
            self.v_cache,
            self.idx_k_tails,
            self.idx_k_comp_cache,
            num_seqs=num_seqs,
            n_q=r.n_q_local,
            n_kv=r.n_kv_local,
            eps=self.eps,
            is_decode=is_decode,
            save_idx_k_tails=None,
        )
        if kv_cache_only:
            empty_out = self.step_multi_h_buf[:0]
            return empty_out, empty_out

        # Once qsa_prologue has scattered K/V/idx_k for all `rows`, post-prologue attention,
        # w_o, AR, HC, MoE, and final_hc are strictly row-independent; prune to the `num_seqs`
        # last rows per sequence when requested (verify Step 0 and prefill Step 0).
        out_rows = rows
        pruned_last_rows = (
            output_row_indices is not None
            and should_prune_qwen4_mtp_step0_rows(rows, num_seqs)
            and int(output_row_indices.shape[0]) == num_seqs
            and num_seqs <= self.step0_q_buf.shape[0]
        )
        if pruned_last_rows:
            assert output_row_indices is not None and attn_inj is not None
            out_rows = num_seqs
            q_buf = torch.index_select(q_buf, 0, output_row_indices, out=self.step0_q_buf[:out_rows])
            g_buf = torch.index_select(g_buf, 0, output_row_indices, out=self.step0_g_buf[:out_rows])
            if is_longctx:
                iq_buf = torch.index_select(
                    iq_buf, 0, output_row_indices, out=self.step0_iq_buf[:out_rows]
                )
            positions_npu = torch.index_select(
                positions_npu, 0, output_row_indices, out=self.step0_pos_buf[:out_rows]
            )
            row_seq_ids_npu = torch.index_select(
                row_seq_ids_npu, 0, output_row_indices, out=self.step0_rseq_buf[:out_rows]
            )
            dst_hyper = (
                out_hyper_buf[:out_rows]
                if out_hyper_buf is not None
                else self.step0_hyper_buf[:out_rows]
            )
            hyper = torch.index_select(hyper, 0, output_row_indices, out=dst_hyper)
            attn_inj = torch.index_select(
                attn_inj, 0, output_row_indices, out=self.step0_inj_buf[:out_rows]
            )
            hc_n = self.hc_norm_buf[:out_rows]
            fia_verify_ws = None
            fia_verify_tasks = None
            fia_verify_cu_q = None
            fia_sparse_ws = None
            fia_sparse_tasks = None

        attn_out_heads = r.attn_out_buf[:out_rows]
        use_fia_prefill = (
            r.has_fia_op
            and not pruned_last_rows
            and not is_decode
            and not is_longctx
            and fia_verify_ws is None
            and fia_sparse_ws is None
            and cu_q_lens_list is not None
            and kv_lens_list is not None
            and out_rows >= 64
        )
        if use_fia_prefill:
            assert cu_q_lens_list is not None and kv_lens_list is not None
            mtp_cu_kv_lens: list[int] | None = None
            mtp_kv_slots_i64: torch.Tensor | None = None
            if r.use_fia_contig_kv:
                acc_kv = 0
                mtp_cu_kv_lens = []
                for _kv in kv_lens_list:
                    acc_kv += int(_kv)
                    mtp_cu_kv_lens.append(acc_kv)
                if mtp_cu_kv_lens == cu_q_lens_list:
                    mtp_kv_slots_i64 = slot_mapping_npu.to(torch.int64)
            attn_out_heads = qwen4_qsa_prefill_dense_fia(
                ops,
                q_buf,
                g_buf,
                self.k_cache,
                self.v_cache,
                block_table_npu,
                cu_q_lens_list,
                kv_lens_list,
                r.fia_causal_mask,
                num_heads=r.n_q_local,
                num_kv_heads=1,
                block_size=r.page_block_tokens,
                sm_scale=self.sm_scale,
                use_contig_kv=r.use_fia_contig_kv,
                kv_slots_i64=mtp_kv_slots_i64,
                cu_kv_lens=mtp_cu_kv_lens,
            )
        elif fia_verify_ws is not None and fia_verify_cu_q is not None:
            kv_cap = [fia_verify_kv_len] * num_seqs
            g_q = r.n_q_per_kv
            for kh in range(r.n_kv_local):
                if r.n_kv_local > 1:
                    assert r.q_kv_sub_buf is not None and r.attn_kv_sub_buf is not None
                    k_3d = self.k_cache[kh]
                    v_3d = self.v_cache[kh]
                    q_kh = r.q_kv_sub_buf[kh, :rows]
                    q_kh.copy_(q_buf[:, kh * g_q : (kh + 1) * g_q])
                    out_kh = r.attn_kv_sub_buf[kh, :rows]
                else:
                    k_3d = self.k_cache
                    v_3d = self.v_cache
                    q_kh = q_buf
                    out_kh = attn_out_heads
                if fia_verify_tasks is not None:
                    cs = torch.npu.current_stream()
                    ev = torch.npu.ExternalEvent()
                    ev.wait(cs)
                    ev.reset(cs)
                    torch.npu.graph_task_group_begin(cs)
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_kh,
                        k_3d,
                        v_3d,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="TND",
                        scale=self.sm_scale,
                        block_table=block_table_npu,
                        block_size=r.page_block_tokens,
                        actual_seq_lengths=fia_verify_cu_q,
                        actual_seq_lengths_kv=kv_cap,
                        atten_mask=r.fia_causal_mask,
                        sparse_mode=3,
                        workspace=fia_verify_ws,
                        out=[out_kh, r.fia_lse_empty],
                    )
                    handle = torch.npu.graph_task_group_end(cs)
                    fia_verify_tasks.append(
                        (handle, ev, q_kh, k_3d, v_3d, block_table_npu, out_kh)
                    )
                else:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_kh,
                        k_3d,
                        v_3d,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="TND",
                        scale=self.sm_scale,
                        block_table=block_table_npu,
                        block_size=r.page_block_tokens,
                        actual_seq_lengths=fia_verify_cu_q,
                        actual_seq_lengths_kv=kv_cap,
                        atten_mask=r.fia_causal_mask,
                        sparse_mode=3,
                        workspace=fia_verify_ws,
                        out=[out_kh, r.fia_lse_empty],
                    )
                if r.n_kv_local > 1:
                    attn_out_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
            ops.qsa_sigmoid_gate_mul(attn_out_heads, g_buf, attn_out_heads)
        elif (
            r.has_fia_paged_op
            and not pruned_last_rows
            and is_longctx
            and not is_decode
            and fia_sparse_ws is None
            and q_lens_list is not None
            and start_pos_list is not None
            and out_rows >= 64
        ):
            attn_out_heads = qwen4_qsa_prefill_sparse_fia(
                ops,
                q_buf,
                g_buf,
                iq_buf,
                self.k_cache,
                self.v_cache,
                self.idx_k_comp_cache,
                block_table_npu,
                q_lens_list,
                start_pos_list,
                r.fia_causal_mask,
                r.sparse_k_buf,
                r.sparse_v_buf,
                num_heads=r.n_q_local,
                sm_scale=self.sm_scale,
                topk_blocks=r.topk_blocks,
            )
        else:
            sparse_blks: torch.Tensor | None = None
            if is_longctx:
                _mb = max(r.topk_blocks, min(r.max_idx_blocks, max_kv_len // 4))
                _bp = _mb // 4
                if (
                    (fia_sparse_ws is not None or out_rows == num_seqs)
                    and not r.no_aclnn
                    and num_seqs > 0
                    and out_rows % num_seqs == 0
                    and _mb % 4 == 0
                    and _mb <= r.idx_blk_arange.shape[0]
                    and _bp <= block_table_npu.shape[1]
                ):
                    lc_bt_flat = (
                        block_table_npu[:num_seqs, :_bp]
                        .reshape(-1)
                        .clamp(0, r.dummy_kv_page)
                    )
                    if num_seqs == 1:
                        k_flat = torch.index_select(
                            self.idx_k_comp_cache, 0, lc_bt_flat
                        ).view(_mb, self.cfg.indexer_head_dim)
                        dots = torch.mm(
                            iq_buf.view(
                                out_rows * self.cfg.indexer_n_heads,
                                self.cfg.indexer_head_dim,
                            ),
                            k_flat.transpose(0, 1),
                        )
                    else:
                        k_flat = torch.index_select(
                            self.idx_k_comp_cache, 0, lc_bt_flat
                        ).view(num_seqs, _mb, self.cfg.indexer_head_dim)
                        iq_grp = iq_buf.view(
                            num_seqs,
                            (out_rows // num_seqs) * self.cfg.indexer_n_heads,
                            self.cfg.indexer_head_dim,
                        )
                        dots = torch.bmm(iq_grp, k_flat.transpose(1, 2))
                    if ops.has_qsa_cube_idx_score_epilogue:
                        sc_need = out_rows * _mb
                        sc_buf = (
                            r.idx_scores_buf.view(-1)[:sc_need].view(out_rows, _mb)
                            if sc_need <= r.idx_scores_buf.numel()
                            else torch.empty((out_rows, _mb), dtype=torch.float32, device=r.device)
                        )
                        ops.qsa_cube_idx_score_epilogue(dots, positions_npu, sc_buf)
                    else:
                        _vis_blks = torch.clamp(positions_npu + 1, min=0) >> 2
                        lc_idx_mask = r.idx_blk_arange[:_mb].unsqueeze(0) >= _vis_blks.unsqueeze(1)
                        sc_buf = (
                            torch.relu(dots.float())
                            .view(out_rows, self.cfg.indexer_n_heads, _mb)
                            .sum(dim=1)
                        )
                        sc_buf.masked_fill_(lc_idx_mask, -1.0e30)
                    _, topk_b = torch.topk(
                        sc_buf, k=r.topk_blocks, dim=-1, largest=True, sorted=False
                    )
                    sparse_blks = topk_b.to(torch.int32)
                else:
                    sc_buf = r.idx_scores_buf[:out_rows, :_mb]
                    ops.qsa_idx_score(
                        iq_buf,
                        self.idx_k_comp_cache,
                        block_table_npu,
                        positions_npu,
                        row_seq_ids_npu,
                        sc_buf,
                    )
                    _, topk_b = torch.topk(
                        sc_buf, k=r.topk_blocks, dim=-1, largest=True, sorted=False
                    )
                    sparse_blks = topk_b.to(torch.int32)
            if (
                fia_sparse_ws is not None
                and sparse_blks is not None
                and out_rows <= r.sparse_k_buf.shape[0]
            ):
                k_sp = r.sparse_k_buf[:out_rows]
                v_sp = r.sparse_v_buf[:out_rows]
                kv_cap = [r.sparse_kv_stride] * out_rows
                g_q = r.n_q_per_kv
                for kh in range(r.n_kv_local):
                    if r.n_kv_local > 1:
                        assert r.q_kv_sub_buf is not None and r.attn_kv_sub_buf is not None
                        k_src = self.k_cache[kh]
                        v_src = self.v_cache[kh]
                        q_kh = r.q_kv_sub_buf[kh, :out_rows]
                        q_kh.copy_(q_buf[:, kh * g_q : (kh + 1) * g_q])
                        out_kh = r.attn_kv_sub_buf[kh, :out_rows]
                    else:
                        k_src = self.k_cache
                        v_src = self.v_cache
                        q_kh = q_buf
                        out_kh = attn_out_heads
                    ops.qsa_gather_sparse_kv(
                        k_src,
                        v_src,
                        block_table_npu,
                        positions_npu,
                        row_seq_ids_npu,
                        sparse_blks,
                        k_sp,
                        v_sp,
                    )
                    q_4d = q_kh.unsqueeze(1)
                    out_4d = out_kh.unsqueeze(1)
                    if fia_sparse_tasks is not None:
                        cs = torch.npu.current_stream()
                        ev = torch.npu.ExternalEvent()
                        ev.wait(cs)
                        ev.reset(cs)
                        torch.npu.graph_task_group_begin(cs)
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_sp,
                            v_sp,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            workspace=fia_sparse_ws,
                            out=[out_4d, r.fia_lse_empty],
                        )
                        handle = torch.npu.graph_task_group_end(cs)
                        fia_sparse_tasks.append((handle, ev, q_4d, k_sp, v_sp, out_4d))
                    else:
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_sp,
                            v_sp,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            workspace=fia_sparse_ws,
                            out=[out_4d, r.fia_lse_empty],
                        )
                    if r.n_kv_local > 1:
                        attn_out_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                ops.qsa_sigmoid_gate_mul(attn_out_heads, g_buf, attn_out_heads)
            elif (
                not is_longctx
                and r.use_fia_contig_kv
                and r._fia_contig_k_buf is not None
                and r._fia_contig_v_buf is not None
                and ops.has_qsa_gather_contig_kv
                and (is_decode or pruned_last_rows)
                and out_rows == num_seqs
                and out_rows <= 256
                and r._fia_contig_max_pages <= 256
                and max_kv_len <= r._fia_contig_kv_cap
                and (not fia_contig_masked or r._fia_contig_mask_buf is not None)
                and (fia_contig_ws is not None or fia_contig_tasks is None)
            ):
                kv_cap = (
                    fia_contig_kv_lens
                    if fia_contig_kv_lens is not None
                    else [r._fia_contig_kv_cap] * out_rows
                )
                g_q = r.n_q_per_kv
                k_g = r._fia_contig_k_buf[:out_rows]
                v_g = r._fia_contig_v_buf[:out_rows]
                mask_g = r._fia_contig_mask_buf[:out_rows] if fia_contig_masked else None
                for kh in range(r.n_kv_local):
                    if r.n_kv_local > 1:
                        assert r.q_kv_sub_buf is not None and r.attn_kv_sub_buf is not None
                        k_3d = self.k_cache[kh]
                        v_3d = self.v_cache[kh]
                        q_kh = r.q_kv_sub_buf[kh, :out_rows]
                        q_kh.copy_(q_buf[:, kh * g_q : (kh + 1) * g_q])
                        out_kh = r.attn_kv_sub_buf[kh, :out_rows]
                    else:
                        k_3d = self.k_cache
                        v_3d = self.v_cache
                        q_kh = q_buf
                        out_kh = attn_out_heads
                    ops.qsa_gather_contig_kv(
                        k_3d,
                        v_3d,
                        block_table_npu[:out_rows],
                        positions_npu[:out_rows],
                        k_g,
                        v_g,
                        mask_out=mask_g,
                        row_stride=1,
                    )
                    q_4d = q_kh.unsqueeze(1)
                    out_4d = out_kh.unsqueeze(1)
                    if fia_contig_tasks is not None:
                        assert fia_contig_ws is not None
                        cs = torch.npu.current_stream()
                        ev = torch.npu.ExternalEvent()
                        ev.wait(cs)
                        ev.reset(cs)
                        torch.npu.graph_task_group_begin(cs)
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_g,
                            v_g,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            atten_mask=mask_g,
                            sparse_mode=0,
                            workspace=fia_contig_ws,
                            out=[out_4d, r.fia_lse_empty],
                        )
                        handle = torch.npu.graph_task_group_end(cs)
                        fia_contig_tasks.append((handle, ev, q_4d, k_g, v_g, mask_g, out_4d))
                    else:
                        fia_kwargs: dict[str, Any] = {
                            "num_heads": g_q,
                            "num_key_value_heads": 1,
                            "input_layout": "BSND",
                            "scale": self.sm_scale,
                            "actual_seq_lengths_kv": kv_cap,
                            "atten_mask": mask_g,
                            "sparse_mode": 0,
                            "out": [out_4d, r.fia_lse_empty],
                        }
                        if fia_contig_ws is not None:
                            fia_kwargs["workspace"] = fia_contig_ws
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d, k_g, v_g, **fia_kwargs
                        )
                    if r.n_kv_local > 1:
                        attn_out_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                ops.qsa_sigmoid_gate_mul(attn_out_heads, g_buf, attn_out_heads)
            else:
                num_splits = (
                    choose_qsa_splitk(out_rows, max_kv_len, ops._aiv_cores)
                    if r._qsa_splitk_allowed
                    else 1
                )
                ops.qsa_paged_gqa_gated(
                    q_buf,
                    g_buf,
                    self.k_cache,
                    self.v_cache,
                    block_table_npu,
                    positions_npu,
                    row_seq_ids_npu,
                    attn_out_heads,
                    sparse_blks=sparse_blks,
                    part_o=r.gqa_part_o,
                    part_m=r.gqa_part_m,
                    part_l=r.gqa_part_l,
                    num_splits=num_splits,
                    sm_scale=self.sm_scale,
                )

        attn_partial_out = (
            r.attn_partial_buf[:out_rows] if out_rows <= r.attn_partial_buf.shape[0] else None
        )
        attn_partial = dense_bf16_gemm(
            attn_out_heads.reshape(out_rows, r.q_out_local_dim),
            lyr.qsa.w_o_t,
            out=attn_partial_out,
        )
        p2p_ptrs, p2p_ep = (
            r._resolve_p2p_ar_handles(out_rows, is_moe=False)
            if ops.has_p2p_ar_hc_combine_rmsnorm
            else (None, None)
        )
        if (
            p2p_ptrs is not None
            and p2p_ep is not None
            and attn_inj is not None
            and attn_partial.is_contiguous()
            and hyper.is_contiguous()
            and attn_inj.is_contiguous()
            and hc_n.is_contiguous()
        ):
            ops.p2p_ar_hc_combine_rmsnorm(
                attn_partial,
                p2p_ptrs,
                p2p_ep,
                hyper,
                attn_inj,
                next_w=lyr.mlp_hc.norm_w,
                next_h_norm=hc_n,
                rank=self.rank,
                world_size=self.world_size,
                eps=self.eps,
            )
        else:
            attn_out = r.comm.all_reduce_bf16(
                attn_partial,
                output=None if attn_partial.is_contiguous() else r.ar_out_buf[:out_rows],
                prefer_p2p=p2p_ptrs is not None,
            )
            # 4. Inject attn_out + fused MLP HC norm -> MoE -> AllReduce
            ops.hc_combine_and_rmsnorm(
                hyper, attn_out, attn_inj, next_w=lyr.mlp_hc.norm_w, next_h_norm=hc_n, eps=self.eps
            )
        mx, mlp_inj = r._hc_pre_mix(hc_n, lyr.mlp_hc)

        moe_out = r._run_moe_sublayer(
            mx,
            lyr.moe,
            rows=out_rows,
            in_sp=False,
            rows_pad=out_rows,
            local_rows=out_rows,
            fuse_hyper=hyper,
            fuse_inj=mlp_inj,
            fuse_next_w=self.final_hc.norm_w,
            fuse_next_h_norm=hc_n,
        )

        # 5. Inject mlp_out + fused final HC norm -> sample_hidden
        if moe_out is not None:
            ops.hc_combine_and_rmsnorm(
                hyper,
                moe_out,
                mlp_inj,
                next_w=self.final_hc.norm_w,
                next_h_norm=hc_n,
                eps=self.eps,
            )
        sample_hidden, _ = r._hc_pre_mix(hc_n, self.final_hc)
        return sample_hidden, hyper

    def capture_graphs(self) -> None:
        """Capture single-replay fused MTP NPUGraphs across concurrency and adaptive-K buckets."""
        r = self.runner
        if not r.enable_npugraph or self.num_draft_tokens <= 0:
            return
        max_b = min(r.max_seqs, self.max_batch_size)
        k_lo = self.num_draft_tokens
        k_hi = int(getattr(r, "high_batch_spec_tokens", 0))
        hb_thr = int(getattr(r, "spec_high_batch_threshold", 0))
        if k_hi > 0 and hb_thr > 0:
            capture_specs: list[
                tuple[
                    int,
                    list[int],
                    dict[int, torch.npu.NPUGraph],
                    dict[int, list[Any]],
                    dict[int, torch.npu.NPUGraph],
                    dict[int, list[Any]],
                    dict[tuple[int, int], torch.npu.NPUGraph],
                    dict[tuple[int, int], torch.npu.NPUGraph],
                    dict[tuple[int, int], torch.npu.NPUGraph],
                    dict[tuple[int, int], list[Any]],
                    dict[tuple[int, int, int], torch.npu.NPUGraph],
                    dict[tuple[int, int, int], list[Any]],
                ]
            ] = [
                (
                    k_lo,
                    [b for b in QWEN4_VERIFY_GRAPH_BUCKETS if b < hb_thr and b <= max_b],
                    self.mtp_full_graphs,
                    self.mtp_full_fia_tasks,
                    self.mtp_tail_graphs,
                    self.mtp_tail_fia_tasks,
                    self.longctx_mtp_full_graphs,
                    self.longctx_mtp_tail_graphs,
                    self.mtp_prefill_full_graphs,
                    self.mtp_prefill_fia_tasks,
                    self.longctx_mtp_prefill_full_graphs,
                    self.longctx_mtp_prefill_fia_tasks,
                ),
                (
                    k_hi,
                    [b for b in QWEN4_VERIFY_GRAPH_BUCKETS if b <= max_b],
                    self.mtp_full_graphs_high_batch,
                    self.mtp_full_fia_tasks_high_batch,
                    self.mtp_tail_graphs_high_batch,
                    self.mtp_tail_fia_tasks_high_batch,
                    self.longctx_mtp_full_graphs_high_batch,
                    self.longctx_mtp_tail_graphs_high_batch,
                    self.mtp_prefill_full_graphs_high_batch,
                    self.mtp_prefill_fia_tasks_high_batch,
                    self.longctx_mtp_prefill_full_graphs_high_batch,
                    self.longctx_mtp_prefill_fia_tasks_high_batch,
                ),
            ]
        else:
            capture_specs = [
                (
                    k_lo,
                    [b for b in QWEN4_VERIFY_GRAPH_BUCKETS if b <= max_b],
                    self.mtp_full_graphs,
                    self.mtp_full_fia_tasks,
                    self.mtp_tail_graphs,
                    self.mtp_tail_fia_tasks,
                    self.longctx_mtp_full_graphs,
                    self.longctx_mtp_tail_graphs,
                    self.mtp_prefill_full_graphs,
                    self.mtp_prefill_fia_tasks,
                    self.longctx_mtp_prefill_full_graphs,
                    self.longctx_mtp_prefill_fia_tasks,
                )
            ]

        if not any(spec[1] for spec in capture_specs):
            return

        use_mtp_cfia = bool(
            r.use_fia_contig_kv
            and r.use_fia_decode_graph
            and r._fia_contig_k_buf is not None
            and r._fia_contig_v_buf is not None
            and r._fia_contig_mask_buf is not None
            and self.ops.has_qsa_gather_contig_kv
            and r._fia_contig_max_pages <= 256
        )
        if use_mtp_cfia:
            import torch_npu

            b_hi_cfia = max(max(spec[1]) for spec in capture_specs if spec[1])
            q_ws = (
                r.q_kv_sub_buf[0, :b_hi_cfia]
                if r.q_kv_sub_buf is not None
                else self.step0_q_buf[:b_hi_cfia]
            )
            assert (
                r._fia_contig_k_buf is not None
                and r._fia_contig_v_buf is not None
                and r._fia_contig_mask_buf is not None
            )
            self.mtp_contig_fia_ws = (
                torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                    q_ws.unsqueeze(1),
                    r._fia_contig_k_buf[:b_hi_cfia],
                    r._fia_contig_v_buf[:b_hi_cfia],
                    num_heads=r.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths_kv=[r._fia_contig_kv_cap] * b_hi_cfia,
                    atten_mask=r._fia_contig_mask_buf[:b_hi_cfia],
                    sparse_mode=0,
                )
            )

        # Save clean caches before dummy capture
        k_save = self.k_cache[..., self.dummy_kv_page : self.dummy_kv_page + 1, :, :].clone()
        v_save = self.v_cache[..., self.dummy_kv_page : self.dummy_kv_page + 1, :, :].clone()
        ik_save = self.idx_k_comp_cache[self.dummy_kv_page : self.dummy_kv_page + 1].clone()

        def _run_tail_mtp(
            *,
            _b: int,
            _k: int,
            _is_lc: bool = False,
            _max_kv: int = 2048,
            _cfia_ws: torch.Tensor | None = None,
            _cfia_tasks: list[Any] | None = None,
        ) -> None:
            # Save idx_k_tails before speculative tail steps 1..K-1
            self.ops.mtp_idx_k_tail_copy(
                self.idx_k_tails,
                self.saved_idx_k_tail_buf,
                self.tail_req_slots_npu[:_b],
                num_seqs=_b,
                restore=False,
            )
            for step_i in range(1, _k):
                self.step_tok_i64_buf[:_b].copy_(
                    self.draft_out_tokens_npu[step_i - 1, :_b].to(torch.int64)
                )
                sh_i, mh_i = self._forward_mtp(
                    tokens_npu=self.step_tok_i64_buf[:_b],
                    positions_npu=self.tail_positions_npu[step_i - 1, :_b],
                    req_slots_npu=self.tail_req_slots_npu[:_b],
                    slot_mapping_npu=self.tail_slot_mapping_npu[step_i - 1, :_b],
                    block_table_npu=self.block_table_npu[:_b],
                    qsl_npu=r.decode_qsl_npu[: _b + 1],
                    row_seq_ids_npu=self.tail_row_seq_ids_npu[:_b],
                    multi_hidden_in=self.step_multi_h_buf[:_b],
                    rows=_b,
                    num_seqs=_b,
                    is_decode=True,
                    is_longctx=_is_lc,
                    max_kv_len=_max_kv,
                    fia_contig_ws=_cfia_ws,
                    fia_contig_tasks=_cfia_tasks,
                    fia_contig_masked=True,
                )
                self.step_multi_h_buf[:_b].copy_(mh_i)
                logits_i = self._project_mtp_logits(sh_i, self.mtp_local_logits_buf[:_b])
                r.comm.top1_argmax(
                    logits_i,
                    vocab_per_rank=r.vocab_per_rank,
                    out_tokens=self.draft_out_tokens_npu[step_i, :_b],
                )
            # Restore idx_k_tails so speculative tail drafts never corrupt Block-4 K!
            self.ops.mtp_idx_k_tail_copy(
                self.idx_k_tails,
                self.saved_idx_k_tail_buf,
                self.tail_req_slots_npu[:_b],
                num_seqs=_b,
                restore=True,
            )

        for (
            k,
            buckets,
            full_out,
            full_fia_out,
            tail_out,
            tail_fia_out,
            lc_full_out,
            lc_tail_out,
            pf_full_out,
            pf_fia_out,
            lc_pf_full_out,
            lc_pf_fia_out,
        ) in capture_specs:
            width = k + 1
            for b in buckets:
                rows = b * width
                if rows > r.max_step_tokens:
                    continue
                self.tokens_npu[:rows].zero_()
                self.positions_npu[:rows].fill_(1)
                self.req_slots_npu[:b].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows].fill_(-1)
                self.block_table_npu[:b].fill_(self.dummy_kv_page)
                self.qsl_npu[: b + 1].copy_(
                    torch.arange(0, rows + 1, width, dtype=torch.int32, device=self.device)
                )
                self.row_seq_ids_npu[:rows].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(width)
                )
                self.accept_src_rows_npu[:rows].zero_()
                self.batch_last_rows_npu[:b].copy_(
                    torch.arange(width - 1, rows, width, dtype=torch.int64, device=self.device)
                )
                self.tail_req_slots_npu[:b].fill_(self.dummy_slot)
                self.tail_positions_npu[: max(1, k - 1), :b].fill_(2)
                self.tail_slot_mapping_npu[: max(1, k - 1), :b].fill_(-1)

                def _run_full_mtp(
                    *,
                    _b: int = b,
                    _k: int = k,
                    _rows: int = rows,
                    _is_lc: bool = False,
                    _max_kv: int = 2048,
                    _cfia_ws: torch.Tensor | None = None,
                    _cfia_tasks: list[Any] | None = None,
                ) -> None:
                    # Step 0: gather target_multi_hidden -> varlen MTP -> last-row hidden + draft[0]
                    torch.index_select(
                        r.target_multi_hidden_buf,
                        0,
                        self.accept_src_rows_npu[:_rows],
                        out=self.accept_h_buf[:_rows],
                    )
                    last_sh, _ = self._forward_mtp(
                        tokens_npu=self.tokens_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:_b],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:_b],
                        qsl_npu=self.qsl_npu[: _b + 1],
                        row_seq_ids_npu=self.row_seq_ids_npu[:_rows],
                        multi_hidden_in=self.accept_h_buf[:_rows],
                        rows=_rows,
                        num_seqs=_b,
                        is_decode=False,
                        is_longctx=_is_lc,
                        max_kv_len=_max_kv,
                        fia_contig_ws=_cfia_ws,
                        fia_contig_tasks=_cfia_tasks,
                        fia_contig_masked=True,
                        output_row_indices=self.batch_last_rows_npu[:_b],
                        out_hyper_buf=self.step_multi_h_buf[:_b],
                    )
                    logits_0 = self._project_mtp_logits(last_sh, self.mtp_local_logits_buf[:_b])
                    r.comm.top1_argmax(
                        logits_0,
                        vocab_per_rank=r.vocab_per_rank,
                        out_tokens=self.draft_out_tokens_npu[0, :_b],
                    )
                    if _k > 1:
                        _run_tail_mtp(
                            _b=_b,
                            _k=_k,
                            _is_lc=_is_lc,
                            _max_kv=_max_kv,
                            _cfia_ws=_cfia_ws,
                            _cfia_tasks=_cfia_tasks,
                        )

                # Warmup + capture + 1x warm-replay short-ctx MTP full & tail graphs
                cfia_ws_b = self.mtp_contig_fia_ws if use_mtp_cfia else None
                for _ in range(2):
                    _run_full_mtp(_is_lc=False, _max_kv=2048, _cfia_ws=cfia_ws_b, _cfia_tasks=None)
                torch.npu.synchronize()
                full_tasks_b: list[Any] | None = [] if cfia_ws_b is not None else None
                g_short = torch.npu.NPUGraph()
                with torch.npu.graph(g_short, pool=r.graph_pool):
                    _run_full_mtp(
                        _is_lc=False,
                        _max_kv=2048,
                        _cfia_ws=cfia_ws_b,
                        _cfia_tasks=full_tasks_b,
                    )
                g_short.replay()
                if full_tasks_b:
                    self.update_contig_fia_tasks(
                        full_tasks_b, [[r._fia_contig_kv_cap] * b] * k
                    )
                torch.npu.synchronize()
                r._fia_has_prev = False
                full_out[b] = g_short
                if full_tasks_b:
                    full_fia_out[b] = full_tasks_b
                if k > 1:
                    tail_tasks_b: list[Any] | None = [] if cfia_ws_b is not None else None
                    g_tail_short = torch.npu.NPUGraph()
                    with torch.npu.graph(g_tail_short, pool=r.graph_pool):
                        _run_tail_mtp(
                            _b=b,
                            _k=k,
                            _is_lc=False,
                            _max_kv=2048,
                            _cfia_ws=cfia_ws_b,
                            _cfia_tasks=tail_tasks_b,
                        )
                    g_tail_short.replay()
                    if tail_tasks_b:
                        self.update_contig_fia_tasks(
                            tail_tasks_b, [[r._fia_contig_kv_cap] * b] * (k - 1)
                        )
                    torch.npu.synchronize()
                    r._fia_has_prev = False
                    tail_out[b] = g_tail_short
                    if tail_tasks_b:
                        tail_fia_out[b] = tail_tasks_b
                torch.npu.synchronize()

                # Warmup + capture + 1x warm-replay tiered long-ctx MTP full & tail graphs
                if b <= 32:
                    for tier in r.longctx_tiers:
                        self.positions_npu[:rows].fill_(self.cfg.indexer_budget + 8)
                        self.tail_positions_npu[: max(1, k - 1), :b].fill_(
                            self.cfg.indexer_budget + 9
                        )
                        for _ in range(2):
                            _run_full_mtp(_is_lc=True, _max_kv=tier)
                        torch.npu.synchronize()
                        g_lc = torch.npu.NPUGraph()
                        with torch.npu.graph(g_lc, pool=r.graph_pool):
                            _run_full_mtp(_is_lc=True, _max_kv=tier)
                        g_lc.replay()
                        lc_full_out[(tier, b)] = g_lc
                        if k > 1:
                            g_tail_lc = torch.npu.NPUGraph()
                            with torch.npu.graph(g_tail_lc, pool=r.graph_pool):
                                _run_tail_mtp(_b=b, _k=k, _is_lc=True, _max_kv=tier)
                            g_tail_lc.replay()
                            lc_tail_out[(tier, b)] = g_tail_lc
                        torch.npu.synchronize()

            # Zero-sync fused post-prefill MTP NPUGraphs (Step 0 + Tail 1..K-1) matching
            # captured backbone short-ctx and long-ctx prefill buckets. Post-prologue Step-0
            # pruning narrows rows -> seq_b before attention/MoE, eliminating FIA tasks.
            bucket_set = set(buckets)
            for rows_b, seq_b in sorted(r.prefill_graphs):
                if seq_b not in bucket_set or rows_b > r.max_step_tokens or rows_b % seq_b != 0:
                    continue
                per_seq = rows_b // seq_b

                self.tokens_npu[:rows_b].zero_()
                self.positions_npu[:rows_b].copy_(
                    torch.arange(per_seq, dtype=torch.int32, device=self.device).repeat(seq_b)
                )
                self.req_slots_npu[:seq_b].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows_b].fill_(-1)
                self.block_table_npu[:seq_b].fill_(self.dummy_kv_page)
                self.qsl_npu[: seq_b + 1].copy_(
                    torch.arange(0, rows_b + 1, per_seq, dtype=torch.int32, device=self.device)
                )
                self.row_seq_ids_npu[:rows_b].copy_(
                    torch.arange(seq_b, dtype=torch.int32, device=self.device).repeat_interleave(
                        per_seq
                    )
                )
                self.batch_last_rows_npu[:seq_b].copy_(
                    torch.arange(
                        per_seq - 1, rows_b, per_seq, dtype=torch.int64, device=self.device
                    )
                )
                self.tail_req_slots_npu[:seq_b].fill_(self.dummy_slot)
                self.tail_positions_npu[: max(1, k - 1), :seq_b].fill_(per_seq)
                self.tail_slot_mapping_npu[: max(1, k - 1), :seq_b].fill_(-1)

                def _run_pf_mtp(
                    *,
                    _rows: int = rows_b,
                    _b: int = seq_b,
                    _k: int = k,
                ) -> None:
                    last_sh, _ = self._forward_mtp(
                        tokens_npu=self.tokens_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:_b],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:_b],
                        qsl_npu=self.qsl_npu[: _b + 1],
                        row_seq_ids_npu=self.row_seq_ids_npu[:_rows],
                        multi_hidden_in=r.target_multi_hidden_buf[:_rows],
                        rows=_rows,
                        num_seqs=_b,
                        is_decode=False,
                        is_longctx=False,
                        max_kv_len=r._fia_decode_max_kv,
                        output_row_indices=self.batch_last_rows_npu[:_b],
                        out_hyper_buf=self.step_multi_h_buf[:_b],
                    )
                    logits_0 = self._project_mtp_logits(last_sh, self.mtp_local_logits_buf[:_b])
                    r.comm.top1_argmax(
                        logits_0,
                        vocab_per_rank=r.vocab_per_rank,
                        out_tokens=self.draft_out_tokens_npu[0, :_b],
                    )
                    if _k > 1:
                        _run_tail_mtp(_b=_b, _k=_k, _is_lc=False, _max_kv=2048)

                for _ in range(2):
                    _run_pf_mtp()
                torch.npu.synchronize()
                g_pf_mtp = torch.npu.NPUGraph()
                with torch.npu.graph(g_pf_mtp, pool=r.graph_pool):
                    _run_pf_mtp()
                g_pf_mtp.replay()
                torch.npu.synchronize()
                pf_full_out[(rows_b, seq_b)] = g_pf_mtp
                pf_fia_out.pop((rows_b, seq_b), None)

            for tier, rows_b, seq_b in sorted(r.longctx_prefill_graphs):
                if seq_b != 1 or seq_b not in bucket_set or rows_b > r.max_step_tokens:
                    continue
                self.tokens_npu[:rows_b].zero_()
                self.positions_npu[:rows_b].fill_(self.cfg.indexer_budget + 8)
                self.req_slots_npu[:1].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows_b].fill_(-1)
                self.block_table_npu[:1].fill_(self.dummy_kv_page)
                self.qsl_npu[:2].copy_(
                    torch.tensor([0, rows_b], dtype=torch.int32, device=self.device)
                )
                self.row_seq_ids_npu[:rows_b].zero_()
                self.batch_last_rows_npu[:1].fill_(rows_b - 1)
                self.tail_req_slots_npu[:1].fill_(self.dummy_slot)
                self.tail_positions_npu[: max(1, k - 1), :1].fill_(self.cfg.indexer_budget + 9)
                self.tail_slot_mapping_npu[: max(1, k - 1), :1].fill_(-1)

                def _run_lcp_mtp(
                    *,
                    _rows: int = rows_b,
                    _tier: int = tier,
                    _k: int = k,
                ) -> None:
                    last_sh, _ = self._forward_mtp(
                        tokens_npu=self.tokens_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:1],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:1],
                        qsl_npu=self.qsl_npu[:2],
                        row_seq_ids_npu=self.row_seq_ids_npu[:_rows],
                        multi_hidden_in=r.target_multi_hidden_buf[:_rows],
                        rows=_rows,
                        num_seqs=1,
                        is_decode=False,
                        is_longctx=True,
                        max_kv_len=_tier,
                        output_row_indices=self.batch_last_rows_npu[:1],
                        out_hyper_buf=self.step_multi_h_buf[:1],
                    )
                    logits_0 = self._project_mtp_logits(last_sh, self.mtp_local_logits_buf[:1])
                    r.comm.top1_argmax(
                        logits_0,
                        vocab_per_rank=r.vocab_per_rank,
                        out_tokens=self.draft_out_tokens_npu[0, :1],
                    )
                    if _k > 1:
                        _run_tail_mtp(_b=1, _k=_k, _is_lc=True, _max_kv=_tier)

                for _ in range(2):
                    _run_lcp_mtp()
                torch.npu.synchronize()
                g_lcp_mtp = torch.npu.NPUGraph()
                with torch.npu.graph(g_lcp_mtp, pool=r.graph_pool):
                    _run_lcp_mtp()
                g_lcp_mtp.replay()
                torch.npu.synchronize()
                lc_pf_full_out[(tier, rows_b, 1)] = g_lcp_mtp
                lc_pf_fia_out.pop((tier, rows_b, 1), None)

        self.k_cache[..., self.dummy_kv_page : self.dummy_kv_page + 1, :, :].copy_(k_save)
        self.v_cache[..., self.dummy_kv_page : self.dummy_kv_page + 1, :, :].copy_(v_save)
        self.idx_k_comp_cache[self.dummy_kv_page : self.dummy_kv_page + 1].copy_(ik_save)
        self.idx_k_tails[self.dummy_slot].zero_()
        torch.npu.synchronize()

    def _stage_and_run_seq(
        self,
        *,
        tokens: np.ndarray,
        positions: np.ndarray,
        req_slot: int,
        page_table_row: np.ndarray,
        multi_hidden: torch.Tensor,
        kv_cache_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(tokens.shape[0])
        r = self.runner
        self.tokens_cpu[:rows].numpy()[:] = tokens.astype(np.int64, copy=False)
        pos_i32 = positions.astype(np.int32, copy=False)
        self.positions_cpu[:rows].numpy()[:] = pos_i32
        self.req_slots_cpu[0] = int(req_slot)

        pos_i64 = positions.astype(np.int64, copy=False)
        pt_cols = int(page_table_row.shape[0])
        p_col = np.clip(pos_i64 // r.page_block_tokens, 0, pt_cols - 1)
        phys_p = page_table_row[p_col].astype(np.int64)
        self.slot_mapping_cpu[:rows].numpy()[:] = (
            phys_p * r.page_block_tokens + (pos_i64 % r.page_block_tokens)
        )
        if not kv_cache_only:
            self.block_table_cpu[0, :pt_cols].numpy()[:] = page_table_row
        self.qsl_cpu[0] = 0
        self.qsl_cpu[1] = rows
        self.row_seq_ids_cpu[:rows].zero_()

        self.tokens_npu[:rows].copy_(self.tokens_cpu[:rows], non_blocking=True)
        self.positions_npu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
        self.req_slots_npu[:1].copy_(self.req_slots_cpu[:1], non_blocking=True)
        self.slot_mapping_npu[:rows].copy_(self.slot_mapping_cpu[:rows], non_blocking=True)
        if not kv_cache_only:
            self.block_table_npu[0, :pt_cols].copy_(
                self.block_table_cpu[0, :pt_cols], non_blocking=True
            )
        self.qsl_npu[:2].copy_(self.qsl_cpu[:2], non_blocking=True)
        self.row_seq_ids_npu[:rows].copy_(self.row_seq_ids_cpu[:rows], non_blocking=True)

        max_kv = int(pos_i64[-1]) + 1
        is_lc = (not r.disable_sparse_indexer) and (max_kv > self.cfg.indexer_budget + 3)
        out_idx: torch.Tensor | None = None
        if not kv_cache_only and rows > 1:
            self.batch_last_rows_cpu[0] = rows - 1
            self.batch_last_rows_npu[:1].copy_(self.batch_last_rows_cpu[:1], non_blocking=True)
            out_idx = self.batch_last_rows_npu[:1]
        return self._forward_mtp(
            tokens_npu=self.tokens_npu[:rows],
            positions_npu=self.positions_npu[:rows],
            req_slots_npu=self.req_slots_npu[:1],
            slot_mapping_npu=self.slot_mapping_npu[:rows],
            block_table_npu=self.block_table_npu[:1],
            qsl_npu=self.qsl_npu[:2],
            row_seq_ids_npu=self.row_seq_ids_npu[:rows],
            multi_hidden_in=multi_hidden,
            rows=rows,
            num_seqs=1,
            is_decode=(rows == 1),
            is_longctx=is_lc,
            max_kv_len=max_kv,
            q_lens_list=[rows],
            start_pos_list=[int(pos_i64[0])],
            cu_q_lens_list=[rows],
            kv_lens_list=[max_kv],
            output_row_indices=out_idx,
            kv_cache_only=kv_cache_only,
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
        r = self.runner
        k = self.num_draft_tokens
        if k <= 0:
            return {}
        by_seq = {seq.batch_index: seq for seq in verified}
        restored_seqs = apc_restored_seq_indices or ()
        max_ctx = min(
            int(r.max_model_len),
            int(r.max_pages_per_seq * r.page_block_tokens),
        )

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

        step_bypassed = update_qwen4_mtp_bypass_slots(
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

            if sequence is None:
                prev_tail = self._pending_chunk_tail.pop(req_slot, None)
                has_prev = (
                    prev_tail is not None
                    and is_continuing_prefill
                    and prev_tail[0] + 1 == start_pos
                    and prev_tail[0] < max_ctx
                )
                if has_prev and end - begin > 1:
                    assert prev_tail is not None
                    prev_pos, prev_h = prev_tail
                    merged_pos = np.empty(end - begin, dtype=np.int32)
                    merged_pos[0] = prev_pos
                    merged_pos[1:] = positions[begin : end - 1]
                    self._stage_and_run_seq(
                        tokens=token_ids[begin:end],
                        positions=merged_pos,
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=torch.cat([prev_h, target_multi_hidden[begin : end - 1]], dim=0),
                        kv_cache_only=True,
                    )
                elif has_prev:
                    assert prev_tail is not None
                    prev_pos, prev_h = prev_tail
                    self._stage_and_run_seq(
                        tokens=np.array([token_ids[begin]], dtype=np.int64),
                        positions=np.array([prev_pos], dtype=np.int32),
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=prev_h,
                        kv_cache_only=True,
                    )
                elif end - begin > 1:
                    self._stage_and_run_seq(
                        tokens=token_ids[begin + 1 : end],
                        positions=positions[begin : end - 1],
                        req_slot=req_slot,
                        page_table_row=pt_row,
                        multi_hidden=target_multi_hidden[begin : end - 1],
                        kv_cache_only=True,
                    )
                self._pending_chunk_tail[req_slot] = (
                    int(positions[end - 1]),
                    target_multi_hidden[end - 1 : end].clone(),
                )
                continue

            prev_tail = self._pending_chunk_tail.pop(req_slot, None)
            has_prev = (
                prev_tail is not None
                and is_continuing_prefill
                and prev_tail[0] + 1 == start_pos
                and prev_tail[0] < max_ctx
            )
            can_merge_final_prev = (
                has_prev
                and len(sequence.rows) == 1
                and end - begin > max(1, k)
                and (end - begin + 1) <= int(self.tokens_cpu.shape[0])
            )
            if has_prev and not can_merge_final_prev:
                assert prev_tail is not None
                prev_pos, prev_h = prev_tail
                self._stage_and_run_seq(
                    tokens=np.array([token_ids[begin]], dtype=np.int64),
                    positions=np.array([prev_pos], dtype=np.int32),
                    req_slot=req_slot,
                    page_table_row=pt_row,
                    multi_hidden=prev_h,
                    kv_cache_only=True,
                )

            if len(sequence.rows) == 1 and end - begin > 1:
                if can_merge_final_prev:
                    assert prev_tail is not None
                    prev_pos, prev_h = prev_tail
                    n_tok = end - begin + 1
                    mtp_tokens = np.empty(n_tok, dtype=np.int64)
                    mtp_tokens[:-1] = token_ids[begin:end]
                    mtp_tokens[-1] = sequence.accepted_tokens[0]
                    mtp_positions = np.empty(n_tok, dtype=np.int32)
                    mtp_positions[0] = prev_pos
                    mtp_positions[1:] = positions[begin:end]
                    mtp_hidden = torch.cat([prev_h, target_multi_hidden[begin:end]], dim=0)
                    src_rows_np = np.zeros(n_tok, dtype=np.int64)
                else:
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
        k = resolve_qwen4_effective_mtp_k(
            n_active,
            self.num_draft_tokens,
            int(getattr(r, "spec_high_batch_threshold", 0)),
            int(getattr(r, "high_batch_spec_tokens", 0)),
        )
        if k <= 0:
            return {}
        use_hb_mtp = int(getattr(r, "high_batch_spec_tokens", 0)) > 0 and k == int(
            getattr(r, "high_batch_spec_tokens", 0)
        )
        last_positions = [int(item[2][-1]) for item in active_items]
        max_last_pos = max(last_positions)
        max_m = max(int(item[1].shape[0]) for item in active_items)
        full_is_lc = (
            not r.disable_sparse_indexer and max_last_pos + k > self.cfg.indexer_budget + 3
        )
        mtp_lc_tier = (
            next((t for t in r.longctx_tiers if max_last_pos + k + 1 <= t), 0)
            if full_is_lc
            else 0
        )
        lc_full_src = (
            self.longctx_mtp_full_graphs_high_batch
            if use_hb_mtp
            else self.longctx_mtp_full_graphs
        )
        short_full_src = (
            self.mtp_full_graphs_high_batch if use_hb_mtp else self.mtp_full_graphs
        )
        active_full_graphs: dict[int, torch.npu.NPUGraph] = (
            {
                b: g
                for (t, b), g in lc_full_src.items()
                if t == mtp_lc_tier
            }
            if full_is_lc
            else short_full_src
        )
        full_bucket = (
            select_qwen4_mtp_full_bucket(
                num_active=n_active,
                max_m=max_m,
                max_last_pos=max_last_pos,
                num_draft_tokens=k,
                max_ctx=max_ctx,
                captured_buckets=active_full_graphs,
                short_kv_cap=r._fia_contig_kv_cap if (not full_is_lc and r.use_fia_contig_kv) else 0,
            )
            if target_multi_hidden is r.target_multi_hidden_buf
            else 0
        )

        # Fast path: single fused NPUGraph replay for Step 0 accept + Steps 1..K-1 tail
        if full_bucket > 0:
            b = full_bucket
            width = k + 1
            max_rows = b * width
            active_pages = compute_qwen4_active_pages(
                max_last_pos, k + 1, int(page_table_np.shape[1]), page_block_tokens=r.page_block_tokens
            )
            tok_c = self.tokens_cpu[:max_rows].numpy()
            pos_c = self.positions_cpu[:max_rows].numpy()
            rs_c = self.req_slots_cpu[:b].numpy()
            sm_c = self.slot_mapping_cpu[:max_rows].numpy()
            rseq_c = self.row_seq_ids_cpu[:max_rows].numpy()
            src_r_c = self.accept_src_rows_cpu[:max_rows].numpy()
            qsl_c = self.qsl_cpu[: b + 1].numpy()
            bt_c = self.block_table_cpu[:b, :active_pages].numpy()
            last_rows_c = self.batch_last_rows_cpu[:b].numpy()
            rs_t = self.tail_req_slots_cpu[:b].numpy()
            pos_t = self.tail_positions_cpu[: max(1, k - 1), :b].numpy()
            sm_t = self.tail_slot_mapping_cpu[: max(1, k - 1), :b].numpy()

            cur = 0
            qsl_c[0] = 0
            blk = r.page_block_tokens
            max_col = active_pages - 1
            for idx_s, (req_slot, mtp_tokens, mtp_positions, pt_row, _, src_rows_np) in enumerate(
                active_items
            ):
                m_i = int(mtp_tokens.shape[0])
                tok_c[cur : cur + m_i] = mtp_tokens.astype(np.int64, copy=False)
                pos_c[cur : cur + m_i] = mtp_positions.astype(np.int32, copy=False)
                rs_c[idx_s] = int(req_slot)
                rseq_c[cur : cur + m_i] = idx_s
                src_r_c[cur : cur + m_i] = src_rows_np
                p_i64 = mtp_positions.astype(np.int64, copy=False)
                p_col = np.clip(p_i64 // blk, 0, max_col)
                sm_c[cur : cur + m_i] = pt_row[p_col].astype(np.int64) * blk + (p_i64 % blk)
                bt_c[idx_s] = pt_row[:active_pages]
                last_rows_c[idx_s] = cur + m_i - 1
                cur += m_i
                qsl_c[idx_s + 1] = cur

                rs_t[idx_s] = int(req_slot)
                last_p = int(mtp_positions[-1])
                for step_i in range(1, k):
                    tp = last_p + step_i
                    pos_t[step_i - 1, idx_s] = tp
                    pc = min(tp // blk, max_col)
                    sm_t[step_i - 1, idx_s] = int(pt_row[pc]) * blk + (tp % blk)

            if n_active < b:
                rs_c[n_active:b] = self.dummy_slot
                rs_t[n_active:b] = self.dummy_slot
                bt_c[n_active:b] = self.dummy_kv_page
                qsl_c[n_active + 1 : b + 1] = cur
                last_rows_c[n_active:b] = 0
                for step_i in range(1, k):
                    pos_t[step_i - 1, n_active:b] = 1
                    sm_t[step_i - 1, n_active:b] = -1
            if cur < max_rows:
                tok_c[cur:max_rows] = 0
                pos_c[cur:max_rows] = 1
                sm_c[cur:max_rows] = -1
                rseq_c[cur:max_rows] = b - 1
                src_r_c[cur:max_rows] = 0

            self.tokens_npu[:max_rows].copy_(self.tokens_cpu[:max_rows], non_blocking=True)
            self.positions_npu[:max_rows].copy_(self.positions_cpu[:max_rows], non_blocking=True)
            self.req_slots_npu[:b].copy_(self.req_slots_cpu[:b], non_blocking=True)
            self.slot_mapping_npu[:max_rows].copy_(
                self.slot_mapping_cpu[:max_rows], non_blocking=True
            )
            self.row_seq_ids_npu[:max_rows].copy_(
                self.row_seq_ids_cpu[:max_rows], non_blocking=True
            )
            self.accept_src_rows_npu[:max_rows].copy_(
                self.accept_src_rows_cpu[:max_rows], non_blocking=True
            )
            self.qsl_npu[: b + 1].copy_(self.qsl_cpu[: b + 1], non_blocking=True)
            self.block_table_npu[:b, :active_pages].copy_(
                self.block_table_cpu[:b, :active_pages], non_blocking=True
            )
            self.batch_last_rows_npu[:b].copy_(self.batch_last_rows_cpu[:b], non_blocking=True)
            if k > 1:
                self.tail_req_slots_npu[:b].copy_(self.tail_req_slots_cpu[:b], non_blocking=True)
                self.tail_positions_npu[: k - 1, :b].copy_(
                    self.tail_positions_cpu[: k - 1, :b], non_blocking=True
                )
                self.tail_slot_mapping_npu[: k - 1, :b].copy_(
                    self.tail_slot_mapping_cpu[: k - 1, :b], non_blocking=True
                )

            active_full_graphs[b].replay()
            if not full_is_lc:
                full_fia_src = (
                    self.mtp_full_fia_tasks_high_batch if use_hb_mtp else self.mtp_full_fia_tasks
                )
                full_fia_tasks = full_fia_src.get(b)
                if full_fia_tasks:
                    kv_cap_max = r._fia_contig_kv_cap
                    kv_caps_per_step = [
                        [min(kv_cap_max, p + 1 + step_i) for p in last_positions]
                        + [2] * (b - n_active)
                        for step_i in range(k)
                    ]
                    self.update_contig_fia_tasks(full_fia_tasks, kv_caps_per_step)
            self.draft_out_tokens_cpu[:k, :n_active].copy_(
                self.draft_out_tokens_npu[:k, :n_active], non_blocking=True
            )
            r.mtp_done_event.record()
            r.mtp_done_event.synchronize()
            out_np = self.draft_out_tokens_cpu[:k, :n_active].numpy()
            drafts: dict[int, list[int]] = {}
            for idx_s, item in enumerate(active_items):
                drafts[item[0]] = [int(out_np[step_i, idx_s]) for step_i in range(k)]
            return drafts

        # Post-prefill / long-ctx fallback: single batched varlen Step 0 + graph-replayed tail Steps 1..K-1
        total_step0_rows = sum(int(item[1].shape[0]) for item in active_items)
        if total_step0_rows <= int(self.tokens_cpu.shape[0]):
            active_pages_s0 = compute_qwen4_active_pages(
                max_last_pos, 1, int(page_table_np.shape[1]), page_block_tokens=r.page_block_tokens
            )
            blk = r.page_block_tokens
            max_col_s0 = active_pages_s0 - 1
            tok_c = self.tokens_cpu[:total_step0_rows].numpy()
            pos_c = self.positions_cpu[:total_step0_rows].numpy()
            rs_c = self.req_slots_cpu[:n_active].numpy()
            sm_c = self.slot_mapping_cpu[:total_step0_rows].numpy()
            rseq_c = self.row_seq_ids_cpu[:total_step0_rows].numpy()
            qsl_c = self.qsl_cpu[: n_active + 1].numpy()
            bt_c = self.block_table_cpu[:n_active, :active_pages_s0].numpy()
            last_rows_c = self.batch_last_rows_cpu[:n_active].numpy()

            cur = 0
            qsl_c[0] = 0
            q_lens_s0: list[int] = []
            start_pos_s0: list[int] = []
            kv_lens_s0: list[int] = []
            for idx_s, (req_slot, mtp_tokens, mtp_positions, pt_row, _, _) in enumerate(
                active_items
            ):
                m_i = int(mtp_tokens.shape[0])
                tok_c[cur : cur + m_i] = mtp_tokens.astype(np.int64, copy=False)
                pos_c[cur : cur + m_i] = mtp_positions.astype(np.int32, copy=False)
                rs_c[idx_s] = int(req_slot)
                rseq_c[cur : cur + m_i] = idx_s
                p_i64 = mtp_positions.astype(np.int64, copy=False)
                p_col = np.clip(p_i64 // blk, 0, max_col_s0)
                sm_c[cur : cur + m_i] = pt_row[p_col].astype(np.int64) * blk + (p_i64 % blk)
                bt_c[idx_s] = pt_row[:active_pages_s0]
                last_rows_c[idx_s] = cur + m_i - 1
                q_lens_s0.append(m_i)
                start_pos_s0.append(int(p_i64[0]))
                kv_lens_s0.append(int(p_i64[-1]) + 1)
                cur += m_i
                qsl_c[idx_s + 1] = cur

            self.tokens_npu[:total_step0_rows].copy_(
                self.tokens_cpu[:total_step0_rows], non_blocking=True
            )
            self.positions_npu[:total_step0_rows].copy_(
                self.positions_cpu[:total_step0_rows], non_blocking=True
            )
            self.req_slots_npu[:n_active].copy_(
                self.req_slots_cpu[:n_active], non_blocking=True
            )
            self.slot_mapping_npu[:total_step0_rows].copy_(
                self.slot_mapping_cpu[:total_step0_rows], non_blocking=True
            )
            self.row_seq_ids_npu[:total_step0_rows].copy_(
                self.row_seq_ids_cpu[:total_step0_rows], non_blocking=True
            )
            self.qsl_npu[: n_active + 1].copy_(
                self.qsl_cpu[: n_active + 1], non_blocking=True
            )
            self.block_table_npu[:n_active, :active_pages_s0].copy_(
                self.block_table_cpu[:n_active, :active_pages_s0], non_blocking=True
            )
            self.batch_last_rows_npu[:n_active].copy_(
                self.batch_last_rows_cpu[:n_active], non_blocking=True
            )
            mh_step0_in = (
                active_items[0][4]
                if n_active == 1
                else torch.cat([item[4] for item in active_items], dim=0)
            )
            max_kv_s0 = max_last_pos + 1
            step0_lc = (not r.disable_sparse_indexer) and (
                max_kv_s0 > self.cfg.indexer_budget + 3
            )
            prune_s0 = should_prune_qwen4_mtp_step0_rows(total_step0_rows, n_active)
            sh0, mh0 = self._forward_mtp(
                tokens_npu=self.tokens_npu[:total_step0_rows],
                positions_npu=self.positions_npu[:total_step0_rows],
                req_slots_npu=self.req_slots_npu[:n_active],
                slot_mapping_npu=self.slot_mapping_npu[:total_step0_rows],
                block_table_npu=self.block_table_npu[:n_active],
                qsl_npu=self.qsl_npu[: n_active + 1],
                row_seq_ids_npu=self.row_seq_ids_npu[:total_step0_rows],
                multi_hidden_in=mh_step0_in,
                rows=total_step0_rows,
                num_seqs=n_active,
                is_decode=(total_step0_rows == n_active),
                is_longctx=step0_lc,
                max_kv_len=max_kv_s0,
                q_lens_list=q_lens_s0,
                start_pos_list=start_pos_s0,
                cu_q_lens_list=[int(x) for x in qsl_c[1 : n_active + 1]],
                kv_lens_list=kv_lens_s0,
                fia_contig_ws=self.mtp_contig_fia_ws if (not step0_lc and prune_s0) else None,
                fia_contig_kv_lens=kv_lens_s0 if (not step0_lc and prune_s0) else None,
                fia_contig_masked=False,
                output_row_indices=self.batch_last_rows_npu[:n_active] if prune_s0 else None,
                out_hyper_buf=self.step_multi_h_buf[:n_active] if prune_s0 else None,
            )
            if prune_s0:
                last_sh = sh0
                if mh0.data_ptr() != self.step_multi_h_buf.data_ptr():
                    self.step_multi_h_buf[:n_active].copy_(mh0)
            else:
                last_sh = torch.index_select(sh0, 0, self.batch_last_rows_npu[:n_active])
                torch.index_select(
                    mh0, 0, self.batch_last_rows_npu[:n_active], out=self.step_multi_h_buf[:n_active]
                )
        else:
            last_sh_list: list[torch.Tensor] = []
            last_mh_list: list[torch.Tensor] = []
            for req_slot, mtp_tokens, mtp_positions, pt_row, mtp_hidden, _ in active_items:
                sh0, mh0 = self._stage_and_run_seq(
                    tokens=mtp_tokens,
                    positions=mtp_positions,
                    req_slot=req_slot,
                    page_table_row=pt_row,
                    multi_hidden=mtp_hidden,
                )
                last_sh_list.append(sh0[-1:].clone())
                last_mh_list.append(mh0[-1:].clone())
            last_sh = torch.cat(last_sh_list, dim=0)
            self.step_multi_h_buf[:n_active].copy_(torch.cat(last_mh_list, dim=0))

        logits_0 = self._project_mtp_logits(last_sh, self.mtp_local_logits_buf[:n_active])
        r.comm.top1_argmax(
            logits_0,
            vocab_per_rank=r.vocab_per_rank,
            out_tokens=self.draft_out_tokens_npu[0, :n_active],
        )

        if k > 1:
            active_pages = compute_qwen4_active_pages(
                max_last_pos, k + 1, int(page_table_np.shape[1]), page_block_tokens=r.page_block_tokens
            )
            blk = r.page_block_tokens
            max_col = active_pages - 1
            tail_regime = classify_qwen4_mtp_tail_regime(
                max_last_pos=max_last_pos,
                num_draft_tokens=k,
                max_ctx=max_ctx,
                indexer_budget=self.cfg.indexer_budget,
                disable_sparse_indexer=r.disable_sparse_indexer,
                short_kv_cap=r._fia_contig_kv_cap if r.use_fia_contig_kv else 0,
            )
            tail_bucket = 0
            active_tail_graphs: dict[int, torch.npu.NPUGraph] = {}
            if tail_regime is not None:
                if tail_regime:
                    tail_lc_tier = next(
                        (t for t in r.longctx_tiers if max_last_pos + k + 1 <= t), 0
                    )
                    if tail_lc_tier > 0:
                        lc_tail_src = (
                            self.longctx_mtp_tail_graphs_high_batch
                            if use_hb_mtp
                            else self.longctx_mtp_tail_graphs
                        )
                        active_tail_graphs = {
                            b: g
                            for (t, b), g in lc_tail_src.items()
                            if t == tail_lc_tier
                        }
                else:
                    active_tail_graphs = (
                        self.mtp_tail_graphs_high_batch if use_hb_mtp else self.mtp_tail_graphs
                    )
                tail_bucket = select_qwen4_mtp_tail_bucket(
                    num_active=n_active,
                    max_last_pos=max_last_pos,
                    num_draft_tokens=k,
                    max_ctx=max_ctx,
                    captured_buckets=active_tail_graphs,
                )

            if tail_bucket > 0:
                b = tail_bucket
                rs_t = self.tail_req_slots_cpu[:b].numpy()
                bt_c = self.block_table_cpu[:b, :active_pages].numpy()
                pos_t = self.tail_positions_cpu[: k - 1, :b].numpy()
                sm_t = self.tail_slot_mapping_cpu[: k - 1, :b].numpy()
                for idx_s, item in enumerate(active_items):
                    rs_t[idx_s] = int(item[0])
                    bt_c[idx_s] = item[3][:active_pages]
                    last_p = int(item[2][-1])
                    for step_i in range(1, k):
                        tp = last_p + step_i
                        pos_t[step_i - 1, idx_s] = tp
                        pc = min(tp // blk, max_col)
                        sm_t[step_i - 1, idx_s] = int(item[3][pc]) * blk + (tp % blk)
                if n_active < b:
                    rs_t[n_active:b] = self.dummy_slot
                    bt_c[n_active:b] = self.dummy_kv_page
                    pos_t[:, n_active:b] = 1
                    sm_t[:, n_active:b] = -1
                    self.draft_out_tokens_npu[0, n_active:b].zero_()
                    self.step_multi_h_buf[n_active:b].zero_()
                self.tail_req_slots_npu[:b].copy_(
                    self.tail_req_slots_cpu[:b], non_blocking=True
                )
                self.block_table_npu[:b, :active_pages].copy_(
                    self.block_table_cpu[:b, :active_pages], non_blocking=True
                )
                self.tail_positions_npu[: k - 1, :b].copy_(
                    self.tail_positions_cpu[: k - 1, :b], non_blocking=True
                )
                self.tail_slot_mapping_npu[: k - 1, :b].copy_(
                    self.tail_slot_mapping_cpu[: k - 1, :b], non_blocking=True
                )
                active_tail_graphs[b].replay()
                if not tail_regime:
                    tail_fia_src = (
                        self.mtp_tail_fia_tasks_high_batch
                        if use_hb_mtp
                        else self.mtp_tail_fia_tasks
                    )
                    tail_fia_tasks = tail_fia_src.get(b)
                    if tail_fia_tasks:
                        kv_cap_max = r._fia_contig_kv_cap
                        kv_caps_per_step = [
                            [min(kv_cap_max, p + 1 + step_i) for p in last_positions]
                            + [2] * (b - n_active)
                            for step_i in range(1, k)
                        ]
                        self.update_contig_fia_tasks(tail_fia_tasks, kv_caps_per_step)
            else:
                rs_t = self.tail_req_slots_cpu[:n_active].numpy()
                bt_c = self.block_table_cpu[:n_active, :active_pages].numpy()
                for idx_s, item in enumerate(active_items):
                    rs_t[idx_s] = int(item[0])
                    bt_c[idx_s] = item[3][:active_pages]
                self.tail_req_slots_npu[:n_active].copy_(
                    self.tail_req_slots_cpu[:n_active], non_blocking=True
                )
                self.block_table_npu[:n_active, :active_pages].copy_(
                    self.block_table_cpu[:n_active, :active_pages], non_blocking=True
                )
                self.ops.mtp_idx_k_tail_copy(
                    self.idx_k_tails,
                    self.saved_idx_k_tail_buf,
                    self.tail_req_slots_npu[:n_active],
                    num_seqs=n_active,
                    restore=False,
                )
                for step_i in range(1, k):
                    pos_c = self.tail_positions_cpu[step_i - 1, :n_active].numpy()
                    sm_c = self.tail_slot_mapping_cpu[step_i - 1, :n_active].numpy()
                    for idx_s, item in enumerate(active_items):
                        tp = int(item[2][-1]) + step_i
                        if tp < max_ctx:
                            pos_c[idx_s] = tp
                            pc = min(tp // blk, max_col)
                            sm_c[idx_s] = int(item[3][pc]) * blk + (tp % blk)
                        else:
                            pos_c[idx_s] = max_ctx - 1
                            sm_c[idx_s] = -1
                    self.tail_positions_npu[step_i - 1, :n_active].copy_(
                        self.tail_positions_cpu[step_i - 1, :n_active], non_blocking=True
                    )
                    self.tail_slot_mapping_npu[step_i - 1, :n_active].copy_(
                        self.tail_slot_mapping_cpu[step_i - 1, :n_active], non_blocking=True
                    )
                    self.step_tok_i64_buf[:n_active].copy_(
                        self.draft_out_tokens_npu[step_i - 1, :n_active].to(torch.int64)
                    )
                    step_max_kv = min(max_ctx, max_last_pos + step_i + 1)
                    step_lc = (not r.disable_sparse_indexer) and (
                        step_max_kv > self.cfg.indexer_budget + 3
                    )
                    sh_i, mh_i = self._forward_mtp(
                        tokens_npu=self.step_tok_i64_buf[:n_active],
                        positions_npu=self.tail_positions_npu[step_i - 1, :n_active],
                        req_slots_npu=self.tail_req_slots_npu[:n_active],
                        slot_mapping_npu=self.tail_slot_mapping_npu[step_i - 1, :n_active],
                        block_table_npu=self.block_table_npu[:n_active],
                        qsl_npu=r.decode_qsl_npu[: n_active + 1],
                        row_seq_ids_npu=self.tail_row_seq_ids_npu[:n_active],
                        multi_hidden_in=self.step_multi_h_buf[:n_active],
                        rows=n_active,
                        num_seqs=n_active,
                        is_decode=True,
                        is_longctx=step_lc,
                        max_kv_len=step_max_kv,
                        fia_contig_ws=self.mtp_contig_fia_ws if not step_lc else None,
                        fia_contig_kv_lens=(
                            [int(pos_c[i]) + 1 for i in range(n_active)] if not step_lc else None
                        ),
                        fia_contig_masked=False,
                    )
                    self.step_multi_h_buf[:n_active].copy_(mh_i)
                    logits_i = self._project_mtp_logits(sh_i, self.mtp_local_logits_buf[:n_active])
                    r.comm.top1_argmax(
                        logits_i,
                        vocab_per_rank=r.vocab_per_rank,
                        out_tokens=self.draft_out_tokens_npu[step_i, :n_active],
                    )
                self.ops.mtp_idx_k_tail_copy(
                    self.idx_k_tails,
                    self.saved_idx_k_tail_buf,
                    self.tail_req_slots_npu[:n_active],
                    num_seqs=n_active,
                    restore=True,
                )

        self.draft_out_tokens_cpu[:k, :n_active].copy_(
            self.draft_out_tokens_npu[:k, :n_active], non_blocking=True
        )
        r.mtp_done_event.record()
        r.mtp_done_event.synchronize()
        out_np = self.draft_out_tokens_cpu[:k, :n_active].numpy()
        drafts = {}
        for idx_s, item in enumerate(active_items):
            last_p = int(item[2][-1])
            toks_s = [
                int(out_np[step_i, idx_s])
                for step_i in range(k)
                if last_p + step_i + 1 < max_ctx
            ]
            if toks_s:
                drafts[item[0]] = toks_s
        return drafts
