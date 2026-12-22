# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Hygon DCU BW1000 (`gfx936`) 1-layer Full-Attention + MoE MTP drafter for Qwen3.5-35B-A3B.

Matches `Qwen3_5MoeForConditionalGeneration` in-checkpoint `mtp.*` weights:
- Input fusion: `ZeroCenteredRMSNorm(embed)` || `ZeroCenteredRMSNorm(target_hidden)` -> `mtp.fc`
- 1 full-attention (gated GQA, QK zero-centered RMSNorm, partial NeoX RoPE) + 256-expert Top-8 MoE
  decoder layer (`mtp.layers.0`), sharing `runner.embed_w`, `runner.lm_head_w`, HSW P2P collectives,
  HSW P2P Top-2 Argmax, and runner MoE/attention workspaces.
- Supports TP=1/2/4/8 and HIP-Graphed single-sequence verify->draft chains (`m in 1..=K+1`) plus
  HIP-Graphed autoregressive draft tail (`K > 1`).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import torch

from xengine_worker.dcu_config import AsyncH2DRingTracker, clamp_mtp_avail_k
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.kernels_dcu.dcu_ops import dcu_linear_bf16, dcu_rmsnorm
from xengine_worker.kernels_dcu.hip_runtime import current_hip_stream_ptr
from xengine_worker.spec_decode import VerifiedSequence


class Qwen35MoeDcuMtpDrafter:
    """HIP-Graphed TP=1/2/4/8 in-checkpoint MTP drafter for `Qwen35MoeDcuStepRunner`."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.device: torch.device = runner.device
        self.eps: float = float(runner.cfg.rms_norm_eps)
        self.num_draft_tokens: int = int(runner.num_spec_tokens)

        self.k_cache = torch.zeros(
            (
                runner.n_kv_heads_local,
                runner.num_pages_alloc,
                runner.page_block_tokens,
                runner.cfg.head_dim,
            ),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)

        self.pre_fc_norm_embedding: torch.Tensor
        self.pre_fc_norm_hidden: torch.Tensor
        self.fc_weight: torch.Tensor
        self.fc_weight_t: torch.Tensor
        self.final_norm: torch.Tensor
        self.layer: Any
        self._load_weights()

        mt = int(runner.max_step_tokens)
        k = self.num_draft_tokens
        h_dim = int(runner.cfg.hidden_size)
        self.hidden_size = h_dim

        self.embed = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.emb_norm = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.hid_norm = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.fc_in = torch.empty((mt, 2 * h_dim), dtype=torch.bfloat16, device=self.device)
        self.residual = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.normed = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.output = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)

        self._h2d_ring_size = 8
        self._h2d_events = [torch.cuda.Event() for _ in range(self._h2d_ring_size)]
        self._h2d_ring = AsyncH2DRingTracker(self._h2d_events)

        self.tokens_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int64, pin_memory=True
        )
        self.positions_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int32, pin_memory=True
        )
        self.slot_mapping_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int32, pin_memory=True
        )
        self.block_table_cpu = torch.zeros(
            (self._h2d_ring_size, runner.max_pages_per_seq), dtype=torch.int32, pin_memory=True
        )
        self.step_positions_cpu = torch.zeros(
            (self._h2d_ring_size, k), dtype=torch.int32, pin_memory=True
        )
        self.step_seq_lens_cpu = torch.zeros(
            (self._h2d_ring_size, k), dtype=torch.int32, pin_memory=True
        )
        self.step_slot_mapping_cpu = torch.zeros(
            (self._h2d_ring_size, k), dtype=torch.int32, pin_memory=True
        )

        self.tokens_gpu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.positions_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.slot_mapping_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.row_seq_ids_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.block_table_gpu = torch.full(
            (1, runner.max_pages_per_seq),
            runner.dummy_page,
            dtype=torch.int32,
            device=self.device,
        )
        self.seq_lens_gpu = torch.zeros(1, dtype=torch.int32, device=self.device)

        max_verify_m = k + 1
        self.target_hidden_in_buf = torch.zeros(
            (max_verify_m, h_dim), dtype=torch.bfloat16, device=self.device
        )
        self.tail_hidden_buf = torch.zeros((1, h_dim), dtype=torch.bfloat16, device=self.device)
        self.step_positions_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.step_seq_lens_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.step_slot_mapping_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.draft_out_tokens_gpu = torch.zeros((k, 1), dtype=torch.int64, device=self.device)
        self.draft_out_tokens_batch_gpu = torch.zeros(
            (max(1, runner.max_seqs), k), dtype=torch.int32, device=self.device
        )
        self._draft_done_event = torch.cuda.Event()
        self.draft_out_tokens_cpu = torch.zeros(
            (max(1, runner.max_seqs), k), dtype=torch.int32, pin_memory=True
        )

        self.mtp_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.mtp_tail_graph: torch.cuda.CUDAGraph | None = None
        self._pending_chunk_tail: dict[int, tuple[int, torch.Tensor]] = {}

    def _load_weights(self) -> None:
        runner = self.runner
        has_key, get_slice, close_reader = runner._open_weight_reader()
        try:
            def load_full(name: str) -> torch.Tensor:
                return runner._to_gpu(get_slice(name)[:].to(torch.bfloat16))

            self.pre_fc_norm_embedding = load_full("mtp.pre_fc_norm_embedding.weight")
            self.pre_fc_norm_hidden = load_full("mtp.pre_fc_norm_hidden.weight")
            self.fc_weight = load_full("mtp.fc.weight")
            self.fc_weight_t = self.fc_weight.t().contiguous()
            self.final_norm = load_full("mtp.norm.weight")
            self.layer = runner._load_full_attn_layer(
                has_key, get_slice, "mtp.layers.0", layer_idx=0, kv_idx=0
            )
        finally:
            close_reader()

    def reset_caches(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self._pending_chunk_tail.clear()

    def close(self) -> None:
        self.mtp_graphs.clear()
        self.mtp_tail_graph = None
        self._pending_chunk_tail.clear()

    def _forward_gpu(
        self,
        *,
        tokens_gpu: torch.Tensor,
        positions_gpu: torch.Tensor,
        slot_mapping_gpu: torch.Tensor,
        target_hidden: torch.Tensor,
        seq_lens_gpu: torch.Tensor,
        rows: int,
        skip_collectives: bool = False,
    ) -> torch.Tensor:
        runner = self.runner
        raw = runner._lib.raw
        stream_ptr = current_hip_stream_ptr(self.device)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f32p = ctypes.POINTER(ctypes.c_float)

        embed = self.embed[:rows]
        emb_norm = self.emb_norm[:rows]
        hid_norm = self.hid_norm[:rows]
        fc_in = self.fc_in[:rows]
        residual = self.residual[:rows]
        normed = self.normed[:rows]
        out = self.output[:rows]

        torch.index_select(runner.embed_w, 0, tokens_gpu, out=embed)
        dcu_rmsnorm(
            embed,
            self.pre_fc_norm_embedding,
            eps=self.eps,
            out=emb_norm,
            zero_centered=True,
            dcu_config=runner.dcu_config,
        )
        dcu_rmsnorm(
            target_hidden,
            self.pre_fc_norm_hidden,
            eps=self.eps,
            out=hid_norm,
            zero_centered=True,
            dcu_config=runner.dcu_config,
        )
        torch.cat((emb_norm, hid_norm), dim=-1, out=fc_in)
        if rows > 1:
            torch.mm(fc_in, self.fc_weight_t, out=residual)
        else:
            dcu_linear_bf16(
                fc_in, self.fc_weight, dcu_config=runner.dcu_config, out=residual
            )
        dcu_rmsnorm(
            residual,
            self.layer.input_norm_w,
            eps=self.eps,
            out=normed,
            zero_centered=True,
            dcu_config=runner.dcu_config,
        )

        if rows >= 64:
            qkv_all = runner.qkv_all_buf[:rows]
            torch.mm(normed, self.layer.w_qkv_t, out=qkv_all)
        else:
            qkv_all = dcu_linear_bf16(
                normed,
                self.layer.w_qkv,
                dcu_config=runner.dcu_config,
                out=runner.qkv_all_buf[:rows],
            )

        pos_ptr = ctypes.cast(ctypes.c_void_p(int(positions_gpu.data_ptr())), i32p)
        sm_ptr = ctypes.cast(ctypes.c_void_p(int(slot_mapping_gpu.data_ptr())), i32p)
        bt_ptr = ctypes.cast(ctypes.c_void_p(int(self.block_table_gpu.data_ptr())), i32p)
        rseq_ptr = ctypes.cast(ctypes.c_void_p(int(self.row_seq_ids_gpu.data_ptr())), i32p)
        sl_ptr = ctypes.cast(ctypes.c_void_p(int(seq_lens_gpu.data_ptr())), i32p)
        cos_ptr = ctypes.cast(ctypes.c_void_p(int(runner.cos_gpu.data_ptr())), f32p)
        sin_ptr = ctypes.cast(ctypes.c_void_p(int(runner.sin_gpu.data_ptr())), f32p)

        err = int(
            raw.xengine_dcu_qwen35_attn_prologue_bf16(
                ctypes.c_void_p(int(qkv_all.data_ptr())),
                ctypes.c_void_p(int(self.layer.q_norm_w.data_ptr())),
                ctypes.c_void_p(int(self.layer.k_norm_w.data_ptr())),
                cos_ptr,
                sin_ptr,
                pos_ptr,
                sm_ptr,
                ctypes.c_void_p(int(runner.q_buf.data_ptr())),
                ctypes.c_void_p(int(runner.gate_buf.data_ptr())),
                ctypes.c_void_p(int(self.k_cache.data_ptr())),
                ctypes.c_void_p(int(self.v_cache.data_ptr())),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                runner.n_kv_heads_local,
                runner.n_q_per_kv,
                runner.num_pages_alloc,
                runner.page_block_tokens,
                rows,
                float(self.eps),
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp attn_prologue failed: hipError_t={err}")

        if rows == 1:
            err = int(
                raw.xengine_dcu_qwen35_paged_gqa_decode_splitk_bf16(
                    ctypes.c_void_p(int(runner.q_buf.data_ptr())),
                    ctypes.c_void_p(int(runner.gate_buf.data_ptr())),
                    ctypes.c_void_p(int(self.k_cache.data_ptr())),
                    ctypes.c_void_p(int(self.v_cache.data_ptr())),
                    bt_ptr,
                    sl_ptr,
                    ctypes.cast(ctypes.c_void_p(int(runner.gqa_split_m_buf.data_ptr())), f32p),
                    ctypes.cast(ctypes.c_void_p(int(runner.gqa_split_l_buf.data_ptr())), f32p),
                    ctypes.cast(ctypes.c_void_p(int(runner.gqa_split_acc_buf.data_ptr())), f32p),
                    ctypes.c_void_p(int(runner.attn_out_buf.data_ptr())),
                    runner.n_q_heads_local,
                    runner.n_q_per_kv,
                    runner.max_pages_per_seq,
                    runner.num_pages_alloc,
                    runner.page_block_tokens,
                    1,
                    16,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"mtp paged_gqa_decode_splitk failed: hipError_t={err}")
        else:
            err = int(
                raw.xengine_dcu_qwen35_paged_gqa_gated_bf16(
                    ctypes.c_void_p(int(runner.q_buf.data_ptr())),
                    ctypes.c_void_p(int(runner.gate_buf.data_ptr())),
                    ctypes.c_void_p(int(self.k_cache.data_ptr())),
                    ctypes.c_void_p(int(self.v_cache.data_ptr())),
                    bt_ptr,
                    rseq_ptr,
                    pos_ptr,
                    ctypes.c_void_p(int(runner.attn_out_buf.data_ptr())),
                    runner.n_q_heads_local,
                    runner.n_q_per_kv,
                    runner.max_pages_per_seq,
                    runner.num_pages_alloc,
                    runner.page_block_tokens,
                    rows,
                    0,
                    stream_ptr,
                )
            )
            if err != 0:
                raise RuntimeError(f"mtp paged_gqa_gated failed: hipError_t={err}")

        if rows > 8:
            sub_out = runner.sub_out_buf[:rows]
            torch.mm(runner.attn_out_buf[:rows], self.layer.w_o_proj_t, out=sub_out)
        else:
            sub_out = dcu_linear_bf16(
                runner.attn_out_buf[:rows],
                self.layer.w_o_proj,
                dcu_config=runner.dcu_config,
                out=runner.sub_out_buf[:rows],
            )

        sub_out = runner._all_reduce(sub_out, skip_collectives=skip_collectives)
        dcu_rmsnorm(
            sub_out,
            self.layer.post_attn_norm_w,
            eps=self.eps,
            residual=residual,
            out=normed,
            zero_centered=True,
            dcu_config=runner.dcu_config,
        )

        moe_out = runner._run_moe_forward(
            normed,
            self.layer.moe,
            rows=rows,
            num_active_rows=rows,
            stream_ptr=stream_ptr,
        )
        moe_out = runner._all_reduce(moe_out, skip_collectives=skip_collectives)
        dcu_rmsnorm(
            moe_out,
            self.final_norm,
            eps=self.eps,
            residual=residual,
            out=out,
            zero_centered=True,
            dcu_config=runner.dcu_config,
        )
        return out

    def _sample_into_step(self, hidden_1row: torch.Tensor, step_idx: int) -> None:
        runner = self.runner
        runner._sample_rows_into_argmax(hidden_1row, None, 1)
        self.draft_out_tokens_gpu[step_idx, 0].copy_(runner.out_tokens_gpu[0, 0])

    def _run_autoregressive_tail(
        self, start_hidden: torch.Tensor, *, steps: int | None = None
    ) -> None:
        current_hidden = start_hidden
        tail_steps = self.num_draft_tokens if steps is None else steps
        for step_idx in range(1, tail_steps):
            current_hidden = self._forward_gpu(
                tokens_gpu=self.draft_out_tokens_gpu[step_idx - 1],
                positions_gpu=self.step_positions_gpu[step_idx : step_idx + 1],
                slot_mapping_gpu=self.step_slot_mapping_gpu[step_idx : step_idx + 1],
                target_hidden=current_hidden,
                seq_lens_gpu=self.step_seq_lens_gpu[step_idx : step_idx + 1],
                rows=1,
            )
            self._sample_into_step(current_hidden, step_idx)

    def _run_verify_draft_chain(self, m: int) -> None:
        out = self._forward_gpu(
            tokens_gpu=self.tokens_gpu[:m],
            positions_gpu=self.positions_gpu[:m],
            slot_mapping_gpu=self.slot_mapping_gpu[:m],
            target_hidden=self.target_hidden_in_buf[:m],
            seq_lens_gpu=self.step_seq_lens_gpu[:1],
            rows=m,
        )
        last_hidden = out[m - 1 : m]
        self._sample_into_step(last_hidden, 0)
        if self.num_draft_tokens > 1:
            self._run_autoregressive_tail(last_hidden)

    def capture_graphs(self) -> None:
        runner = self.runner
        if WorkerRuntimeConfig.from_env().disable_draft_graphs:
            return
        if runner.world_size > 1 and not runner.collectives.p2p_available:
            return
        k = self.num_draft_tokens
        dummy_sm = runner.dummy_page * runner.page_block_tokens
        self.block_table_gpu.fill_(runner.dummy_page)
        self.row_seq_ids_gpu.zero_()

        for m in range(1, k + 2):
            if m > runner.max_step_tokens:
                break
            self.tokens_gpu[:m].zero_()
            self.positions_gpu[:m].copy_(
                torch.arange(m, dtype=torch.int32, device=self.device)
            )
            self.slot_mapping_gpu[:m].fill_(dummy_sm)
            self.target_hidden_in_buf[:m].zero_()
            base_pos = m - 1
            step_pos = torch.arange(base_pos, base_pos + k, dtype=torch.int32)
            self.step_positions_gpu.copy_(step_pos.to(self.device))
            self.step_seq_lens_gpu.copy_((step_pos + 1).to(self.device))
            self.step_slot_mapping_gpu.fill_(dummy_sm)

            self._run_verify_draft_chain(m)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._run_verify_draft_chain(m)
            torch.cuda.synchronize(self.device)
            self.mtp_graphs[m] = g

        if k > 1:
            self.tail_hidden_buf.zero_()
            self.draft_out_tokens_gpu.zero_()
            step_pos = torch.arange(1, 1 + k, dtype=torch.int32)
            self.step_positions_gpu.copy_(step_pos.to(self.device))
            self.step_seq_lens_gpu.copy_((step_pos + 1).to(self.device))
            self.step_slot_mapping_gpu.fill_(dummy_sm)

            self._run_autoregressive_tail(self.tail_hidden_buf)
            torch.cuda.synchronize(self.device)

            tail_g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(tail_g):
                self._run_autoregressive_tail(self.tail_hidden_buf)
            torch.cuda.synchronize(self.device)
            self.mtp_tail_graph = tail_g

        self.reset_caches()

    def _stage_and_run_prefill_context(
        self,
        *,
        tokens: np.ndarray,
        positions: np.ndarray,
        pt_row: np.ndarray,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        runner = self.runner
        rows = int(tokens.shape[0])
        ring_idx = self._h2d_ring.acquire()
        np.copyto(self.tokens_cpu[ring_idx, :rows].numpy(), tokens)
        np.copyto(self.positions_cpu[ring_idx, :rows].numpy(), positions)
        page_idx = positions // runner.page_block_tokens
        page_off = positions % runner.page_block_tokens
        sm = pt_row[page_idx] * runner.page_block_tokens + page_off
        np.copyto(self.slot_mapping_cpu[ring_idx, :rows].numpy(), sm)
        np.copyto(self.block_table_cpu[ring_idx].numpy(), pt_row)

        self.tokens_gpu[:rows].copy_(self.tokens_cpu[ring_idx, :rows], non_blocking=True)
        self.positions_gpu[:rows].copy_(self.positions_cpu[ring_idx, :rows], non_blocking=True)
        self.slot_mapping_gpu[:rows].copy_(
            self.slot_mapping_cpu[ring_idx, :rows], non_blocking=True
        )
        self.block_table_gpu[0].copy_(self.block_table_cpu[ring_idx], non_blocking=True)
        self.seq_lens_gpu[0] = int(positions[-1]) + 1
        self._h2d_ring.record(ring_idx)

        return self._forward_gpu(
            tokens_gpu=self.tokens_gpu[:rows],
            positions_gpu=self.positions_gpu[:rows],
            slot_mapping_gpu=self.slot_mapping_gpu[:rows],
            target_hidden=hidden,
            seq_lens_gpu=self.seq_lens_gpu,
            rows=rows,
        )

    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        token_ids: np.ndarray,
        positions: np.ndarray,
        req_slot_ids: np.ndarray,
        query_start_loc: np.ndarray,
        page_table_np: np.ndarray,
        target_hidden: torch.Tensor,
        apc_restored_seq_indices: set[int] | frozenset[int] | None = None,
    ) -> dict[int, list[int]]:
        runner = self.runner
        by_seq = {sequence.batch_index: sequence for sequence in verified}
        restored_seqs = apc_restored_seq_indices or ()
        k = self.num_draft_tokens
        max_ctx = runner.max_model_len
        pbt = runner.page_block_tokens
        drafted_specs: list[tuple[int, int]] = []

        for seq_idx in range(len(query_start_loc) - 1):
            begin = int(query_start_loc[seq_idx])
            end = int(query_start_loc[seq_idx + 1])
            if end <= begin:
                continue
            sequence = by_seq.get(seq_idx)
            start_pos = int(positions[begin])
            is_continuing_prefill = (
                start_pos > 0
                and seq_idx not in restored_seqs
                and (sequence is None or len(sequence.rows) == 1)
            )

            if sequence is None:
                req_slot = int(req_slot_ids[begin])
                pt_row = page_table_np[req_slot]
                prev_tail = self._pending_chunk_tail.pop(req_slot, None)
                if (
                    prev_tail is not None
                    and is_continuing_prefill
                    and prev_tail[0] + 1 == start_pos
                    and prev_tail[0] < max_ctx
                ):
                    prev_pos, prev_h = prev_tail
                    self._stage_and_run_prefill_context(
                        tokens=np.array([token_ids[begin]], dtype=np.int64),
                        positions=np.array([prev_pos], dtype=np.int32),
                        pt_row=pt_row,
                        hidden=prev_h,
                    )
                if end - begin > 1:
                    self._stage_and_run_prefill_context(
                        tokens=token_ids[begin + 1 : end].astype(np.int64, copy=False),
                        positions=positions[begin : end - 1].astype(np.int32, copy=False),
                        pt_row=pt_row,
                        hidden=target_hidden[begin : end - 1],
                    )
                self._pending_chunk_tail[req_slot] = (
                    int(positions[end - 1]),
                    target_hidden[end - 1 : end].clone(),
                )
                continue

            req_slot = sequence.req_slot
            pt_row = page_table_np[req_slot]
            prev_tail = self._pending_chunk_tail.pop(req_slot, None)
            if (
                prev_tail is not None
                and is_continuing_prefill
                and prev_tail[0] + 1 == start_pos
                and prev_tail[0] < max_ctx
            ):
                prev_pos, prev_h = prev_tail
                self._stage_and_run_prefill_context(
                    tokens=np.array([token_ids[begin]], dtype=np.int64),
                    positions=np.array([prev_pos], dtype=np.int32),
                    pt_row=pt_row,
                    hidden=prev_h,
                )

            if len(sequence.rows) == 1 and end - begin > 1:
                mtp_tokens = np.empty(end - begin, dtype=np.int64)
                mtp_tokens[:-1] = token_ids[begin + 1 : end]
                mtp_tokens[-1] = sequence.accepted_tokens[0]
                mtp_positions = positions[begin:end].astype(np.int32, copy=False)
                mtp_hidden = target_hidden[begin:end]
            else:
                m_acc = len(sequence.accepted_tokens)
                mtp_tokens = np.asarray(sequence.accepted_tokens, dtype=np.int64)
                acc_rows = sequence.rows[:m_acc]
                r0 = acc_rows[0]
                if acc_rows == tuple(range(r0, r0 + m_acc)):
                    mtp_positions = positions[r0 : r0 + m_acc].astype(np.int32, copy=False)
                    mtp_hidden = target_hidden[r0 : r0 + m_acc]
                else:
                    row_list = list(acc_rows)
                    mtp_positions = positions[row_list].astype(np.int32, copy=False)
                    mtp_hidden = target_hidden[
                        torch.tensor(row_list, dtype=torch.int64, device=self.device)
                    ]

            valid_ctx = (mtp_positions >= 0) & (mtp_positions < max_ctx)
            if not bool(np.all(valid_ctx)):
                if not bool(np.any(valid_ctx)):
                    continue
                mtp_tokens = mtp_tokens[valid_ctx]
                mtp_positions = mtp_positions[valid_ctx]
                mtp_hidden = mtp_hidden[
                    torch.from_numpy(np.flatnonzero(valid_ctx)).to(self.device)
                ]

            m = int(mtp_tokens.shape[0])
            last_pos = int(mtp_positions[-1])
            avail_k = min(k, max_ctx - (last_pos + 1))
            avail_k = clamp_mtp_avail_k(
                pt_row,
                last_pos,
                avail_k,
                dummy_page=runner.dummy_page,
                num_kv_pages=runner.num_kv_pages,
                page_size=pbt,
            )
            if avail_k <= 0:
                continue

            ring_idx = self._h2d_ring.acquire()
            step_pos_np = self.step_positions_cpu[ring_idx].numpy()
            step_sl_np = self.step_seq_lens_cpu[ring_idx].numpy()
            step_sm_np = self.step_slot_mapping_cpu[ring_idx].numpy()
            for s_i in range(avail_k):
                p = last_pos + s_i
                step_pos_np[s_i] = p
                step_sl_np[s_i] = p + 1
                step_sm_np[s_i] = int(pt_row[p // pbt]) * pbt + (p % pbt)
            self.step_positions_gpu.copy_(self.step_positions_cpu[ring_idx], non_blocking=True)
            self.step_seq_lens_gpu.copy_(self.step_seq_lens_cpu[ring_idx], non_blocking=True)
            self.step_slot_mapping_gpu.copy_(
                self.step_slot_mapping_cpu[ring_idx], non_blocking=True
            )

            if avail_k == k and m in self.mtp_graphs:
                np.copyto(self.tokens_cpu[ring_idx, :m].numpy(), mtp_tokens)
                np.copyto(self.positions_cpu[ring_idx, :m].numpy(), mtp_positions)
                page_idx = mtp_positions // pbt
                page_off = mtp_positions % pbt
                sm = pt_row[page_idx] * pbt + page_off
                np.copyto(self.slot_mapping_cpu[ring_idx, :m].numpy(), sm)
                np.copyto(self.block_table_cpu[ring_idx].numpy(), pt_row)

                self.tokens_gpu[:m].copy_(self.tokens_cpu[ring_idx, :m], non_blocking=True)
                self.positions_gpu[:m].copy_(self.positions_cpu[ring_idx, :m], non_blocking=True)
                self.slot_mapping_gpu[:m].copy_(
                    self.slot_mapping_cpu[ring_idx, :m], non_blocking=True
                )
                self.block_table_gpu[0].copy_(self.block_table_cpu[ring_idx], non_blocking=True)
                self.target_hidden_in_buf[:m].copy_(mtp_hidden)
                self._h2d_ring.record(ring_idx)
                self.mtp_graphs[m].replay()
            else:
                self._h2d_ring.record(ring_idx)
                out = self._stage_and_run_prefill_context(
                    tokens=mtp_tokens,
                    positions=mtp_positions,
                    pt_row=pt_row,
                    hidden=mtp_hidden,
                )
                last_hidden = out[m - 1 : m]
                self._sample_into_step(last_hidden, 0)
                if avail_k > 1:
                    if avail_k == k and self.mtp_tail_graph is not None:
                        self.tail_hidden_buf.copy_(last_hidden)
                        self.mtp_tail_graph.replay()
                    else:
                        self._run_autoregressive_tail(last_hidden, steps=avail_k)

            out_idx = len(drafted_specs)
            self.draft_out_tokens_batch_gpu[out_idx].copy_(
                self.draft_out_tokens_gpu[:, 0].to(torch.int32)
            )
            drafted_specs.append((req_slot, avail_k))

        if not drafted_specs or not runner.is_result_rank:
            return {}
        n_drafted = len(drafted_specs)
        self.draft_out_tokens_cpu[:n_drafted].copy_(
            self.draft_out_tokens_batch_gpu[:n_drafted], non_blocking=True
        )
        # The host must wait for the pinned token copy before reading the batch.
        self._draft_done_event.record(torch.cuda.current_stream(self.device))
        self._draft_done_event.synchronize()
        rows_list = self.draft_out_tokens_cpu[:n_drafted].tolist()
        return {
            slot: [int(tok) for tok in rows_list[i][:avail_k]]
            for i, (slot, avail_k) in enumerate(drafted_specs)
        }
