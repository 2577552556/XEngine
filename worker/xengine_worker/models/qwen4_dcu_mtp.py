# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Hygon DCU BW1000 (`gfx936`) 1-layer QSA + MoE + 4-stream HC MTP drafter for Qwen4-35B-A3B.

Strictly isolated to DCU HIP kernels (`kernels_dcu/`) with zero SM120/SAIL/Ascend/vLLM imports.
Matches `Qwen4ExpForCausalLMMTP` (`mtp.*` weights in `Qwen/Qwen4-35B-A3B`):
- Input fusion:
  - `embed = embed_tokens[tokens]` (`[rows, 2048]`) -> `GemmaRMSNorm(2048)` -> `fc_embedding`
  - `target_hidden [rows, 8192]` -> ungrouped `GemmaRMSNorm(8192)` -> per-branch `fc_hidden`
  - `hyper = (emb_proj[:, None, :] + hid_proj).view(rows, 8192)`
- 1 QSA + 256-expert Top-8 BF16 MoE decoder layer (`mtp.layers.0`, no PLE), sharing
  `runner.lm_head_w` + HSW P2P Top-2 argmax and runner's MoE/HC workspaces.
- Multi-step speculative carry (`K = 1..3`) saves and restores each slot's `[3, 128]` QSA
  `idx_k_tail` on GPU around draft tail steps `1..K-1` so unaccepted drafts never pollute
  Block-4 compressed-K entries.
- Full HIPGraph capture for single-seq verify->draft (`m in 1..=K+1`), single-seq tail, and
  batched tail (`B in 2..=max_spec_graph_bucket`).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np
import torch

from xengine_worker.dcu_config import AsyncH2DRingTracker, clamp_mtp_avail_k
from xengine_worker.kernels_dcu.dcu_ops import dcu_linear_bf16
from xengine_worker.kernels_dcu.hip_runtime import current_hip_stream_ptr
from xengine_worker.models._qwen4_common import (
    QWEN4_DECODE_GRAPH_BUCKETS,
    select_qwen4_decode_bucket,
)
from xengine_worker.spec_decode import VerifiedSequence


class Qwen4DcuMtpDrafter:
    """HIP-Graphed TP=1/2/4/8 in-checkpoint MTP drafter for `Qwen4DcuStepRunner`."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.device: torch.device = runner.device
        self.eps: float = float(runner.cfg.rms_norm_eps)
        self.num_draft_tokens: int = int(runner.num_spec_tokens)
        total_slots = runner.max_seqs + 1

        self.k_cache = torch.zeros(
            (runner.num_kv_pages + 1, 16, runner.n_kv_local, 256),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.idx_k_comp_cache = torch.zeros(
            (runner.num_kv_pages + 1, 4, 128), dtype=torch.bfloat16, device=self.device
        )
        self.idx_k_tail = torch.zeros(
            (total_slots, 3, 128), dtype=torch.bfloat16, device=self.device
        )

        self.pre_fc_norm_embedding: torch.Tensor
        self.pre_fc_norm_hidden: torch.Tensor
        self.fc_embedding: torch.Tensor
        self.fc_hidden: torch.Tensor
        self.layer: Any
        self.final_hc: Any
        self._load_weights()

        mt = int(runner.max_step_tokens)
        k = self.num_draft_tokens
        h_dim = 2048
        hc_dim = 8192
        self.hidden_size: int = h_dim
        self.hc_hidden: int = hc_dim

        self.embed = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.emb_norm = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.emb_proj = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.hid_norm = torch.empty((mt, hc_dim), dtype=torch.bfloat16, device=self.device)
        self.hid_proj = torch.empty((mt, hc_dim), dtype=torch.bfloat16, device=self.device)
        self.hyper = torch.empty((mt, hc_dim), dtype=torch.bfloat16, device=self.device)
        self.h_norm = torch.empty((mt, hc_dim), dtype=torch.bfloat16, device=self.device)
        self.mixed = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.inj = torch.empty((mt, 4), dtype=torch.bfloat16, device=self.device)
        self.proj = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)
        self.output_2048 = torch.empty((mt, h_dim), dtype=torch.bfloat16, device=self.device)

        # Event-guarded pinned H2D staging ring prevents CPU overwrites while async DMA reads.
        self._h2d_ring_size: int = 8
        self._h2d_events: list[torch.cuda.Event] = [
            torch.cuda.Event() for _ in range(self._h2d_ring_size)
        ]
        self._h2d_ring = AsyncH2DRingTracker(self._h2d_events)
        self._batch_h2d_event = torch.cuda.Event()
        self._batch_h2d_used: bool = False

        self.tokens_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int64, pin_memory=True
        )
        self.positions_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int32, pin_memory=True
        )
        self.vis_lens_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int32, pin_memory=True
        )
        self.slots_cpu = torch.zeros(
            (self._h2d_ring_size, mt), dtype=torch.int32, pin_memory=True
        )
        self.tokens_gpu = torch.zeros(mt, dtype=torch.int64, device=self.device)
        self.positions_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.vis_lens_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.slots_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.qsl_gpu = torch.zeros(2, dtype=torch.int32, device=self.device)

        max_verify_m = k + 1
        self.target_hidden_in_buf = torch.zeros(
            (max_verify_m, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.tail_hidden_buf = torch.zeros((1, hc_dim), dtype=torch.bfloat16, device=self.device)
        self.step_carry_hyper_buf = torch.zeros(
            (1, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.saved_idx_k_tail_buf = torch.zeros(
            (1, 3, 128), dtype=torch.bfloat16, device=self.device
        )
        self.step_positions_cpu = torch.zeros(
            (self._h2d_ring_size, k), dtype=torch.int32, pin_memory=True
        )
        self.step_vis_lens_cpu = torch.zeros(
            (self._h2d_ring_size, k), dtype=torch.int32, pin_memory=True
        )
        self.step_positions_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.step_vis_lens_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.draft_out_tokens_gpu = torch.zeros((k, 1), dtype=torch.int64, device=self.device)
        self.draft_out_tokens_cpu = torch.zeros(
            (max(1, runner.max_seqs), k), dtype=torch.int32, pin_memory=True
        )
        self.draft_out_tokens_batch_gpu = torch.zeros(
            (max(1, runner.max_seqs), k), dtype=torch.int32, device=self.device
        )

        # Batched B >= 2 MTP drafting buffers
        mb = max(2, int(getattr(runner, "max_spec_graph_bucket", 0) or min(runner.max_seqs, 128)))
        self.max_batch_bucket: int = mb
        self.batch_hidden_in_buf = torch.zeros(
            (min(mt, mb * max_verify_m), hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.batch_qsl_cpu = torch.zeros(mb + 1, dtype=torch.int32, pin_memory=True)
        self.batch_qsl_gpu = torch.zeros(mb + 1, dtype=torch.int32, device=self.device)
        self.batch_last_rows_cpu = torch.zeros(mb, dtype=torch.int64, pin_memory=True)
        self.batch_last_rows_gpu = torch.zeros(mb, dtype=torch.int64, device=self.device)
        self.batch_out_2048_buf = torch.zeros((mb, h_dim), dtype=torch.bfloat16, device=self.device)
        self.batch_tail_hidden_buf = torch.zeros(
            (mb, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.batch_carry_hyper_buf = torch.zeros(
            (mb, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.batch_saved_idx_k_tail_buf = torch.zeros(
            (mb, 3, 128), dtype=torch.bfloat16, device=self.device
        )
        self.batch_slots_cpu = torch.full(
            (mb,), runner.dummy_slot, dtype=torch.int32, pin_memory=True
        )
        self.batch_slots_gpu = torch.full(
            (mb,), runner.dummy_slot, dtype=torch.int32, device=self.device
        )
        self.batch_step_positions_cpu = torch.zeros((k, mb), dtype=torch.int32, pin_memory=True)
        self.batch_step_positions_gpu = torch.zeros((k, mb), dtype=torch.int32, device=self.device)
        self.batch_step_vis_lens_cpu = torch.zeros((k, mb), dtype=torch.int32, pin_memory=True)
        self.batch_step_vis_lens_gpu = torch.zeros((k, mb), dtype=torch.int32, device=self.device)
        self.batch_draft_tokens_gpu = torch.zeros((k, mb), dtype=torch.int64, device=self.device)

        self.mtp_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.mtp_tail_graph: torch.cuda.CUDAGraph | None = None
        self.mtp_batch_tail_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._pending_chunk_tail: dict[int, tuple[int, torch.Tensor]] = {}
        self.draft_ready_event = torch.cuda.Event()

    def _load_weights(self) -> None:
        runner = self.runner
        reader = runner._open_weight_reader()
        self.pre_fc_norm_embedding = (
            reader.get_slice("mtp.pre_fc_norm_embedding.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        self.pre_fc_norm_hidden = (
            reader.get_slice("mtp.pre_fc_norm_hidden.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        self.fc_embedding = (
            reader.get_slice("mtp.fc_embedding.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        self.fc_hidden = (
            reader.get_slice("mtp.fc_hidden.weight")[:]
            .to(self.device, dtype=torch.bfloat16)
            .contiguous()
        )
        self.layer = runner._load_qsa_layer(reader, "mtp.layers.0.", layer_idx=0, kv_idx=0)
        self.final_hc = runner._load_hc(reader, "mtp.hyper_connection_mixer.", has_inject=False)
        reader.close()

    def reset_caches(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_k_comp_cache.zero_()
        self.idx_k_tail.zero_()
        self.saved_idx_k_tail_buf.zero_()
        self.batch_saved_idx_k_tail_buf.zero_()
        self._pending_chunk_tail.clear()

    def close(self) -> None:
        self.mtp_graphs.clear()
        self.mtp_tail_graph = None
        self.mtp_batch_tail_graphs.clear()
        self._pending_chunk_tail.clear()

    def _forward_gpu(
        self,
        *,
        tokens_gpu: torch.Tensor,
        positions_gpu: torch.Tensor,
        vis_lens_gpu: torch.Tensor,
        slots_gpu: torch.Tensor,
        target_hidden: torch.Tensor,
        rows: int,
        num_seqs: int = 1,
        qsl_gpu: torch.Tensor | None = None,
        is_decode_batch: bool = False,
        skip_collectives: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run MTP layer and return `(mixed_2048 [rows, 2048], mtp_hyper_8192 [rows, 8192])`."""
        runner = self.runner
        raw = runner._lib.raw
        stream_ptr = current_hip_stream_ptr(self.device)
        i32p = ctypes.POINTER(ctypes.c_int32)
        f32p = ctypes.POINTER(ctypes.c_float)

        embed = self.embed[:rows]
        emb_norm = self.emb_norm[:rows]
        emb_proj = self.emb_proj[:rows]
        hid_norm = self.hid_norm[:rows]
        hid_proj = self.hid_proj[:rows]
        hyper = self.hyper[:rows]
        h_norm = self.h_norm[:rows]
        mixed = self.mixed[:rows]
        inj = self.inj[:rows]
        proj = self.proj[:rows]
        reduced = runner.reduced_buf[:rows]
        out_2048 = self.output_2048[:rows]

        torch.index_select(runner.embed_w, 0, tokens_gpu, out=embed)
        err = int(
            raw.xengine_dcu_rmsnorm_bf16(
                ctypes.c_void_p(int(embed.data_ptr())),
                ctypes.c_void_p(0),
                ctypes.c_void_p(int(self.pre_fc_norm_embedding.data_ptr())),
                ctypes.c_void_p(int(emb_norm.data_ptr())),
                rows,
                self.hidden_size,
                self.eps,
                1,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp rmsnorm_embedding failed: hipError_t={err}")
        dcu_linear_bf16(emb_norm, self.fc_embedding, dcu_config=runner.dcu_config, out=emb_proj)

        err = int(
            raw.xengine_dcu_qwen4_ungrouped_gemma_rmsnorm_8192_bf16(
                ctypes.c_void_p(int(target_hidden.data_ptr())),
                ctypes.c_void_p(int(self.pre_fc_norm_hidden.data_ptr())),
                ctypes.c_void_p(int(hid_norm.data_ptr())),
                rows,
                self.eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp ungrouped_gemma_rmsnorm_8192 failed: hipError_t={err}")
        dcu_linear_bf16(
            hid_norm.view(rows * 4, self.hidden_size),
            self.fc_hidden,
            dcu_config=runner.dcu_config,
            out=hid_proj.view(rows * 4, self.hidden_size),
        )
        err = int(
            raw.xengine_dcu_qwen4_mtp_fuse_residual_bf16(
                ctypes.c_void_p(int(emb_proj.data_ptr())),
                ctypes.c_void_p(int(hid_proj.data_ptr())),
                ctypes.c_void_p(int(hyper.data_ptr())),
                rows,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp_fuse_residual failed: hipError_t={err}")

        err = int(
            raw.xengine_dcu_qwen4_grouped_gemma_rmsnorm_bf16(
                ctypes.c_void_p(int(hyper.data_ptr())),
                ctypes.c_void_p(int(self.layer.attn_hc.hc_norm_w.data_ptr())),
                ctypes.c_void_p(int(h_norm.data_ptr())),
                rows,
                self.eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp attn grouped_gemma_rmsnorm failed: hipError_t={err}")
        runner._run_hc_mix(h_norm, self.layer.attn_hc, mixed, inj, rows, stream_ptr)

        qkv_idx = dcu_linear_bf16(
            mixed,
            self.layer.w_qkv_idx,
            dcu_config=runner.dcu_config,
            out=runner.qkv_idx_buf[:rows],
        )
        pos_ptr = ctypes.cast(ctypes.c_void_p(int(positions_gpu.data_ptr())), i32p)
        vis_ptr = ctypes.cast(ctypes.c_void_p(int(vis_lens_gpu.data_ptr())), i32p)
        req_ptr = ctypes.cast(ctypes.c_void_p(int(slots_gpu.data_ptr())), i32p)
        pt_ptr = ctypes.cast(ctypes.c_void_p(int(runner.page_table_gpu.data_ptr())), i32p)
        cos_ptr = ctypes.cast(ctypes.c_void_p(int(runner.cos_gpu.data_ptr())), f32p)
        sin_ptr = ctypes.cast(ctypes.c_void_p(int(runner.sin_gpu.data_ptr())), f32p)

        err = int(
            raw.xengine_dcu_qwen4_qsa_prologue_bf16(
                ctypes.c_void_p(int(qkv_idx.data_ptr())),
                pos_ptr,
                req_ptr,
                pt_ptr,
                ctypes.c_void_p(int(self.layer.q_norm_w.data_ptr())),
                ctypes.c_void_p(int(self.layer.k_norm_w.data_ptr())),
                ctypes.c_void_p(int(self.layer.idx_q_norm_w.data_ptr())),
                cos_ptr,
                sin_ptr,
                ctypes.c_void_p(int(runner.q_attn_buf.data_ptr())),
                ctypes.c_void_p(int(runner.gate_attn_buf.data_ptr())),
                ctypes.c_void_p(int(runner.idx_q_buf.data_ptr())),
                ctypes.c_void_p(int(self.k_cache.data_ptr())),
                ctypes.c_void_p(int(self.v_cache.data_ptr())),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                int(qkv_idx.stride(0)),
                runner.max_pages_per_seq,
                runner.n_q_local,
                runner.n_kv_local,
                rows,
                self.eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp qsa_prologue failed: hipError_t={err}")

        if rows == 1 or is_decode_batch:
            err = int(
                raw.xengine_dcu_qwen4_qsa_idxk_decode_bf16(
                    ctypes.c_void_p(int(qkv_idx.data_ptr())),
                    pos_ptr,
                    req_ptr,
                    pt_ptr,
                    ctypes.c_void_p(int(self.layer.idx_k_norm_w.data_ptr())),
                    cos_ptr,
                    sin_ptr,
                    ctypes.c_void_p(int(self.idx_k_tail.data_ptr())),
                    ctypes.c_void_p(int(self.idx_k_comp_cache.data_ptr())),
                    int(qkv_idx.stride(0)),
                    runner.max_pages_per_seq,
                    runner.idx_k_offset,
                    rows,
                    self.eps,
                    stream_ptr,
                )
            )
        else:
            qsl_t = self.qsl_gpu if qsl_gpu is None else qsl_gpu
            qsl_ptr = ctypes.cast(ctypes.c_void_p(int(qsl_t.data_ptr())), i32p)
            err = int(
                raw.xengine_dcu_qwen4_qsa_idxk_varlen_bf16(
                    ctypes.c_void_p(int(qkv_idx.data_ptr())),
                    qsl_ptr,
                    pos_ptr,
                    req_ptr,
                    pt_ptr,
                    ctypes.c_void_p(int(self.layer.idx_k_norm_w.data_ptr())),
                    cos_ptr,
                    sin_ptr,
                    ctypes.c_void_p(int(self.idx_k_tail.data_ptr())),
                    ctypes.c_void_p(int(self.idx_k_comp_cache.data_ptr())),
                    ctypes.cast(ctypes.c_void_p(0), i32p),
                    ctypes.c_void_p(0),
                    int(qkv_idx.stride(0)),
                    runner.max_pages_per_seq,
                    runner.idx_k_offset,
                    num_seqs,
                    self.eps,
                    stream_ptr,
                )
            )
        if err != 0:
            raise RuntimeError(f"mtp qsa_idxk failed: hipError_t={err}")

        num_splits = runner._select_qsa_num_splits(rows)
        err = int(
            raw.xengine_dcu_qwen4_qsa_decode_sparse_bf16(
                ctypes.c_void_p(int(runner.q_attn_buf.data_ptr())),
                ctypes.c_void_p(int(runner.gate_attn_buf.data_ptr())),
                ctypes.c_void_p(int(runner.idx_q_buf.data_ptr())),
                ctypes.c_void_p(int(self.k_cache.data_ptr())),
                ctypes.c_void_p(int(self.v_cache.data_ptr())),
                ctypes.c_void_p(int(self.idx_k_comp_cache.data_ptr())),
                pt_ptr,
                pos_ptr,
                vis_ptr,
                req_ptr,
                ctypes.cast(ctypes.c_void_p(int(runner.qsa_scores_buf.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(runner.qsa_top512_buf.data_ptr())), i32p),
                ctypes.cast(ctypes.c_void_p(int(runner.qsa_partial_m.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(runner.qsa_partial_l.data_ptr())), f32p),
                ctypes.cast(ctypes.c_void_p(int(runner.qsa_partial_o.data_ptr())), f32p),
                ctypes.c_void_p(int(runner.attn_out_buf.data_ptr())),
                runner.n_q_local,
                runner.n_kv_local,
                runner.max_pages_per_seq,
                int(runner.qsa_scores_buf.stride(0)),
                rows,
                num_splits,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp qsa_decode_sparse failed: hipError_t={err}")

        attn_dst = reduced if (runner.world_size == 1 or skip_collectives) else proj
        dcu_linear_bf16(
            runner.attn_out_buf[:rows],
            self.layer.w_o_proj,
            dcu_config=runner.dcu_config,
            out=attn_dst,
        )
        if runner.world_size > 1 and not skip_collectives:
            runner.collectives.all_reduce(proj, out=reduced)

        err = int(
            raw.xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16(
                ctypes.c_void_p(int(reduced.data_ptr())),
                ctypes.c_void_p(int(hyper.data_ptr())),
                ctypes.c_void_p(int(inj.data_ptr())),
                ctypes.c_void_p(int(self.layer.mlp_hc.hc_norm_w.data_ptr())),
                ctypes.c_void_p(int(h_norm.data_ptr())),
                rows,
                self.eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp attn hc_combine failed: hipError_t={err}")

        runner._run_hc_mix(h_norm, self.layer.mlp_hc, mixed, inj, rows, stream_ptr)
        moe_local = runner._run_moe_forward(
            mixed, self.layer.moe, rows=rows, num_active_rows=rows, stream_ptr=stream_ptr
        )
        if runner.world_size > 1 and not skip_collectives:
            moe_reduced = runner.collectives.all_reduce(moe_local, out=reduced)
        else:
            moe_reduced = moe_local

        err = int(
            raw.xengine_dcu_qwen4_hc_combine_and_grouped_rmsnorm_bf16(
                ctypes.c_void_p(int(moe_reduced.data_ptr())),
                ctypes.c_void_p(int(hyper.data_ptr())),
                ctypes.c_void_p(int(inj.data_ptr())),
                ctypes.c_void_p(int(self.final_hc.hc_norm_w.data_ptr())),
                ctypes.c_void_p(int(h_norm.data_ptr())),
                rows,
                self.eps,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp mlp hc_combine failed: hipError_t={err}")

        runner._run_hc_mix(h_norm, self.final_hc, out_2048, None, rows, stream_ptr)
        return out_2048, hyper

    def _copy_idx_k_tail(
        self, scratch: torch.Tensor, slot_ids: torch.Tensor, num_slots: int, *, save: bool
    ) -> None:
        raw = self.runner._lib.raw
        i32p = ctypes.POINTER(ctypes.c_int32)
        stream_ptr = current_hip_stream_ptr(self.device)
        err = int(
            raw.xengine_dcu_qwen4_copy_slot_idx_k_tail_bf16(
                ctypes.c_void_p(int(self.idx_k_tail.data_ptr())),
                ctypes.c_void_p(int(scratch.data_ptr())),
                ctypes.cast(ctypes.c_void_p(int(slot_ids.data_ptr())), i32p),
                num_slots,
                1 if save else 0,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"mtp copy_slot_idx_k_tail failed: hipError_t={err}")

    def _sample_into_step(self, hidden_1: torch.Tensor, step_idx: int) -> None:
        self.runner._sample_rows_into_argmax(hidden_1, None, 1)
        self.draft_out_tokens_gpu[step_idx, 0].copy_(self.runner.out_tokens_gpu[0, 0].to(torch.int64))

    def _sample_batch_into_step(self, hidden_b: torch.Tensor, step_idx: int, num_rows: int) -> None:
        self.runner._sample_rows_into_argmax(hidden_b, None, num_rows)
        self.batch_draft_tokens_gpu[step_idx, :num_rows].copy_(
            self.runner.out_tokens_gpu[:num_rows, 0].to(torch.int64)
        )

    def _run_autoregressive_tail(
        self, start_hyper_8192: torch.Tensor, *, steps: int | None = None
    ) -> None:
        slot_1 = self.slots_gpu[:1]
        tail_steps = self.num_draft_tokens if steps is None else steps
        self._copy_idx_k_tail(self.saved_idx_k_tail_buf, slot_1, 1, save=True)
        self.step_carry_hyper_buf.copy_(start_hyper_8192)
        for step_idx in range(1, tail_steps):
            out_2048, next_hyper = self._forward_gpu(
                tokens_gpu=self.draft_out_tokens_gpu[step_idx - 1 : step_idx, 0],
                positions_gpu=self.step_positions_gpu[step_idx : step_idx + 1],
                vis_lens_gpu=self.step_vis_lens_gpu[step_idx : step_idx + 1],
                slots_gpu=slot_1,
                target_hidden=self.step_carry_hyper_buf,
                rows=1,
                is_decode_batch=True,
            )
            self._sample_into_step(out_2048, step_idx)
            if step_idx + 1 < tail_steps:
                self.step_carry_hyper_buf.copy_(next_hyper)
        self._copy_idx_k_tail(self.saved_idx_k_tail_buf, slot_1, 1, save=False)

    def _run_batched_autoregressive_tail(self, bucket: int) -> None:
        slots_b = self.batch_slots_gpu[:bucket]
        self._copy_idx_k_tail(self.batch_saved_idx_k_tail_buf, slots_b, bucket, save=True)
        self.batch_carry_hyper_buf[:bucket].copy_(self.batch_tail_hidden_buf[:bucket])
        for step_idx in range(1, self.num_draft_tokens):
            out_2048, next_hyper = self._forward_gpu(
                tokens_gpu=self.batch_draft_tokens_gpu[step_idx - 1, :bucket],
                positions_gpu=self.batch_step_positions_gpu[step_idx, :bucket],
                vis_lens_gpu=self.batch_step_vis_lens_gpu[step_idx, :bucket],
                slots_gpu=slots_b,
                target_hidden=self.batch_carry_hyper_buf[:bucket],
                rows=bucket,
                num_seqs=bucket,
                is_decode_batch=True,
            )
            self._sample_batch_into_step(out_2048, step_idx, bucket)
            if step_idx + 1 < self.num_draft_tokens:
                self.batch_carry_hyper_buf[:bucket].copy_(next_hyper)
        self._copy_idx_k_tail(self.batch_saved_idx_k_tail_buf, slots_b, bucket, save=False)

    def _run_verify_draft_chain(self, m: int) -> None:
        out_2048, out_hyper = self._forward_gpu(
            tokens_gpu=self.tokens_gpu[:m],
            positions_gpu=self.positions_gpu[:m],
            vis_lens_gpu=self.vis_lens_gpu[:m],
            slots_gpu=self.slots_gpu[:m],
            target_hidden=self.target_hidden_in_buf[:m],
            rows=m,
            num_seqs=1,
            qsl_gpu=self.qsl_gpu,
            is_decode_batch=(m == 1),
        )
        self._sample_into_step(out_2048[m - 1 : m], 0)
        if self.num_draft_tokens > 1:
            self._run_autoregressive_tail(out_hyper[m - 1 : m])

    def capture_graphs(
        self,
        graph_pool: Any,
        capture_stream: torch.cuda.Stream,
    ) -> None:
        runner = self.runner
        if runner.runtime_config.disable_draft_graphs:
            return
        if runner.world_size > 1 and not runner.collectives.p2p_available:
            return
        k = self.num_draft_tokens

        for warm_m in (1, 2, 4, 8):
            if warm_m > runner.max_step_tokens:
                continue
            self.tokens_gpu[:warm_m].zero_()
            self.positions_gpu[:warm_m].copy_(
                torch.arange(warm_m, dtype=torch.int32, device=self.device)
            )
            self.vis_lens_gpu[:warm_m].copy_(
                torch.arange(1, warm_m + 1, dtype=torch.int32, device=self.device)
            )
            self.slots_gpu[:warm_m].fill_(runner.dummy_slot)
            self.qsl_gpu[0] = 0
            self.qsl_gpu[1] = warm_m
            self._forward_gpu(
                tokens_gpu=self.tokens_gpu[:warm_m],
                positions_gpu=self.positions_gpu[:warm_m],
                vis_lens_gpu=self.vis_lens_gpu[:warm_m],
                slots_gpu=self.slots_gpu[:warm_m],
                target_hidden=runner.hyper_buf[:warm_m],
                rows=warm_m,
                num_seqs=1,
                qsl_gpu=self.qsl_gpu,
                skip_collectives=True,
            )
        torch.cuda.synchronize(self.device)

        for m in range(1, k + 2):
            if m > runner.max_step_tokens:
                break
            self.tokens_gpu[:m].zero_()
            self.positions_gpu[:m].copy_(torch.arange(m, dtype=torch.int32, device=self.device))
            self.vis_lens_gpu[:m].copy_(torch.arange(1, m + 1, dtype=torch.int32, device=self.device))
            self.slots_gpu[:m].fill_(runner.dummy_slot)
            self.target_hidden_in_buf[:m].zero_()
            self.qsl_gpu[0] = 0
            self.qsl_gpu[1] = m
            base_pos = m - 1
            step_pos = torch.arange(base_pos, base_pos + k, dtype=torch.int32, device=self.device)
            self.step_positions_gpu.copy_(step_pos)
            self.step_vis_lens_gpu.copy_(step_pos + 1)

            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_verify_draft_chain(m)
            capture_stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_verify_draft_chain(m)
            capture_stream.synchronize()
            self.mtp_graphs[m] = g

        if k > 1:
            self.slots_gpu[:1].fill_(runner.dummy_slot)
            self.tail_hidden_buf.zero_()
            self.draft_out_tokens_gpu.zero_()
            step_pos = torch.arange(1, 1 + k, dtype=torch.int32, device=self.device)
            self.step_positions_gpu.copy_(step_pos)
            self.step_vis_lens_gpu.copy_(step_pos + 1)
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_autoregressive_tail(self.tail_hidden_buf)
            capture_stream.synchronize()

            tail_g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(tail_g, pool=graph_pool, stream=capture_stream):
                self._run_autoregressive_tail(self.tail_hidden_buf)
            capture_stream.synchronize()
            self.mtp_tail_graph = tail_g

            batch_buckets = [
                b for b in QWEN4_DECODE_GRAPH_BUCKETS if 2 <= b <= self.max_batch_bucket
            ]
            for b in batch_buckets:
                self.batch_slots_gpu[:b].fill_(runner.dummy_slot)
                self.batch_tail_hidden_buf[:b].zero_()
                self.batch_draft_tokens_gpu[:, :b].zero_()
                for s_i in range(k):
                    self.batch_step_positions_gpu[s_i, :b].fill_(1 + s_i)
                    self.batch_step_vis_lens_gpu[s_i, :b].fill_(2 + s_i)
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        self._run_batched_autoregressive_tail(b)
                capture_stream.synchronize()

                bg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(bg, pool=graph_pool, stream=capture_stream):
                    self._run_batched_autoregressive_tail(b)
                capture_stream.synchronize()
                self.mtp_batch_tail_graphs[b] = bg

        self.reset_caches()
        torch.cuda.synchronize(self.device)

    def _acquire_h2d_slot(self) -> int:
        return self._h2d_ring.acquire()

    def _clamp_avail_k_to_allocated_pages(
        self, req_slot: int, last_pos: int, requested_k: int
    ) -> int:
        """Clamp draft length `avail_k` so MTP tail steps never write into `dummy_page`."""
        return clamp_mtp_avail_k(
            self.runner.page_table_cpu[req_slot].numpy(),
            last_pos,
            requested_k,
            dummy_page=int(self.runner.dummy_page),
            num_kv_pages=int(self.runner.num_kv_pages),
        )

    def _stage_and_run_prefill_context(
        self,
        *,
        tokens: np.ndarray,
        positions: np.ndarray,
        req_slot: int,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(tokens.shape[0])
        r_idx = self._acquire_h2d_slot()
        self.tokens_cpu[r_idx, :rows].numpy()[:] = tokens.astype(np.int64, copy=False)
        self.positions_cpu[r_idx, :rows].numpy()[:] = positions.astype(np.int32, copy=False)
        self.vis_lens_cpu[r_idx, :rows].numpy()[:] = (positions + 1).astype(np.int32, copy=False)
        self.slots_cpu[r_idx, :rows].fill_(req_slot)
        self.tokens_gpu[:rows].copy_(self.tokens_cpu[r_idx, :rows], non_blocking=True)
        self.positions_gpu[:rows].copy_(self.positions_cpu[r_idx, :rows], non_blocking=True)
        self.vis_lens_gpu[:rows].copy_(self.vis_lens_cpu[r_idx, :rows], non_blocking=True)
        self.slots_gpu[:rows].copy_(self.slots_cpu[r_idx, :rows], non_blocking=True)
        self._h2d_events[r_idx].record()
        self.qsl_gpu[0] = 0
        self.qsl_gpu[1] = rows
        return self._forward_gpu(
            tokens_gpu=self.tokens_gpu[:rows],
            positions_gpu=self.positions_gpu[:rows],
            vis_lens_gpu=self.vis_lens_gpu[:rows],
            slots_gpu=self.slots_gpu[:rows],
            target_hidden=hidden,
            rows=rows,
            num_seqs=1,
            qsl_gpu=self.qsl_gpu,
            is_decode_batch=(rows == 1),
        )

    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        token_ids: np.ndarray,
        positions: np.ndarray,
        req_slot_ids: np.ndarray,
        query_start_loc: np.ndarray,
        target_hidden: torch.Tensor,
        apc_restored_seq_indices: set[int] | frozenset[int] | None = None,
    ) -> dict[int, list[int]]:
        by_seq = {sequence.batch_index: sequence for sequence in verified}
        restored_seqs = apc_restored_seq_indices or ()
        k = self.num_draft_tokens
        max_pt_tokens = self.runner.max_pages_per_seq * 16
        max_ctx = min(int(self.runner.max_model_len), max_pt_tokens)
        drafted_specs: list[tuple[int, int]] = []
        pending_batched: list[tuple[int, np.ndarray, np.ndarray, torch.Tensor, int]] = []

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
                        req_slot=req_slot,
                        hidden=prev_h,
                    )
                if end - begin > 1:
                    self._stage_and_run_prefill_context(
                        tokens=token_ids[begin + 1 : end].astype(np.int64, copy=False),
                        positions=positions[begin : end - 1].astype(np.int32, copy=False),
                        req_slot=req_slot,
                        hidden=target_hidden[begin : end - 1],
                    )
                self._pending_chunk_tail[req_slot] = (
                    int(positions[end - 1]),
                    target_hidden[end - 1 : end].clone(),
                )
                continue

            req_slot = sequence.req_slot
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
                    req_slot=req_slot,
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

            last_pos = int(mtp_positions[-1])
            avail_k = min(k, max_ctx - (last_pos + 1))
            if avail_k <= 0:
                continue
            avail_k = self._clamp_avail_k_to_allocated_pages(req_slot, last_pos, avail_k)
            pending_batched.append((req_slot, mtp_tokens, mtp_positions, mtp_hidden, avail_k))

        max_batch_rows = min(
            int(self.batch_hidden_in_buf.shape[0]),
            int(self.runner.max_step_tokens),
        )
        max_mtp_batch = max(self.mtp_batch_tail_graphs) if self.mtp_batch_tail_graphs else 0
        can_batch = (
            len(pending_batched) >= 2
            and len(pending_batched) <= max_mtp_batch
            and all(item[4] == k for item in pending_batched)
            and sum(int(item[1].shape[0]) for item in pending_batched) <= max_batch_rows
        )
        if can_batch:
            n_b = len(pending_batched)
            bucket = select_qwen4_decode_bucket(n_b, max_mtp_batch)
            r_idx = self._acquire_h2d_slot()
            if self._batch_h2d_used:
                self._batch_h2d_event.synchronize()
            self._batch_h2d_used = True
            tok_np = self.tokens_cpu[r_idx].numpy()
            pos_np = self.positions_cpu[r_idx].numpy()
            vis_np = self.vis_lens_cpu[r_idx].numpy()
            slot_np = self.slots_cpu[r_idx].numpy()
            qsl_np = self.batch_qsl_cpu.numpy()
            last_rows_np = self.batch_last_rows_cpu.numpy()
            b_slots_np = self.batch_slots_cpu.numpy()
            b_step_pos_np = self.batch_step_positions_cpu.numpy()
            b_step_vis_np = self.batch_step_vis_lens_cpu.numpy()

            cursor = 0
            qsl_np[0] = 0
            for bi, (req_slot, mtp_tokens, mtp_positions, mtp_hidden, _avail_k) in enumerate(
                pending_batched
            ):
                m_i = int(mtp_tokens.shape[0])
                tok_np[cursor : cursor + m_i] = mtp_tokens
                pos_np[cursor : cursor + m_i] = mtp_positions
                vis_np[cursor : cursor + m_i] = mtp_positions + 1
                slot_np[cursor : cursor + m_i] = req_slot
                self.batch_hidden_in_buf[cursor : cursor + m_i].copy_(mtp_hidden)
                cursor += m_i
                qsl_np[bi + 1] = cursor
                last_rows_np[bi] = cursor - 1
                b_slots_np[bi] = req_slot
                last_p = int(mtp_positions[-1])
                for s_i in range(k):
                    b_step_pos_np[s_i, bi] = last_p + s_i
                    b_step_vis_np[s_i, bi] = last_p + s_i + 1
            if bucket > n_b:
                b_slots_np[n_b:bucket] = self.runner.dummy_slot
                b_step_pos_np[:, n_b:bucket] = 0
                b_step_vis_np[:, n_b:bucket] = 1

            total_m = cursor
            self.tokens_gpu[:total_m].copy_(self.tokens_cpu[r_idx, :total_m], non_blocking=True)
            self.positions_gpu[:total_m].copy_(
                self.positions_cpu[r_idx, :total_m], non_blocking=True
            )
            self.vis_lens_gpu[:total_m].copy_(
                self.vis_lens_cpu[r_idx, :total_m], non_blocking=True
            )
            self.slots_gpu[:total_m].copy_(self.slots_cpu[r_idx, :total_m], non_blocking=True)
            self.batch_qsl_gpu[: n_b + 1].copy_(self.batch_qsl_cpu[: n_b + 1], non_blocking=True)
            self.batch_last_rows_gpu[:n_b].copy_(
                self.batch_last_rows_cpu[:n_b], non_blocking=True
            )
            self.batch_slots_gpu[:bucket].copy_(self.batch_slots_cpu[:bucket], non_blocking=True)
            self.batch_step_positions_gpu[:, :bucket].copy_(
                self.batch_step_positions_cpu[:, :bucket], non_blocking=True
            )
            self.batch_step_vis_lens_gpu[:, :bucket].copy_(
                self.batch_step_vis_lens_cpu[:, :bucket], non_blocking=True
            )
            self._h2d_events[r_idx].record()
            self._batch_h2d_event.record()

            out_2048, out_hyper = self._forward_gpu(
                tokens_gpu=self.tokens_gpu[:total_m],
                positions_gpu=self.positions_gpu[:total_m],
                vis_lens_gpu=self.vis_lens_gpu[:total_m],
                slots_gpu=self.slots_gpu[:total_m],
                target_hidden=self.batch_hidden_in_buf[:total_m],
                rows=total_m,
                num_seqs=n_b,
                qsl_gpu=self.batch_qsl_gpu[: n_b + 1],
                is_decode_batch=False,
            )
            torch.index_select(
                out_2048, 0, self.batch_last_rows_gpu[:n_b], out=self.batch_out_2048_buf[:n_b]
            )
            torch.index_select(
                out_hyper, 0, self.batch_last_rows_gpu[:n_b], out=self.batch_tail_hidden_buf[:n_b]
            )
            if bucket > n_b:
                self.batch_tail_hidden_buf[n_b:bucket].zero_()
            self._sample_batch_into_step(self.batch_out_2048_buf[:n_b], 0, n_b)
            if bucket > n_b:
                self.batch_draft_tokens_gpu[0, n_b:bucket].zero_()
            if k > 1:
                if bucket in self.mtp_batch_tail_graphs:
                    self.mtp_batch_tail_graphs[bucket].replay()
                else:
                    self._run_batched_autoregressive_tail(bucket)
            self.draft_out_tokens_batch_gpu[:n_b].copy_(
                self.batch_draft_tokens_gpu[:, :n_b].transpose(0, 1).to(torch.int32)
            )
            for req_slot, _t, _p, _h, avail_k in pending_batched:
                drafted_specs.append((req_slot, avail_k))
        else:
            for req_slot, mtp_tokens, mtp_positions, mtp_hidden, avail_k in pending_batched:
                m = int(mtp_tokens.shape[0])
                last_pos = int(mtp_positions[-1])
                r_idx = self._acquire_h2d_slot()
                step_pos_np = self.step_positions_cpu[r_idx].numpy()
                step_vis_np = self.step_vis_lens_cpu[r_idx].numpy()
                for s_i in range(avail_k):
                    p = last_pos + s_i
                    step_pos_np[s_i] = p
                    step_vis_np[s_i] = p + 1
                self.step_positions_gpu.copy_(self.step_positions_cpu[r_idx], non_blocking=True)
                self.step_vis_lens_gpu.copy_(self.step_vis_lens_cpu[r_idx], non_blocking=True)

                if avail_k == k and m in self.mtp_graphs:
                    self.tokens_cpu[r_idx, :m].numpy()[:] = mtp_tokens
                    self.positions_cpu[r_idx, :m].numpy()[:] = mtp_positions
                    self.vis_lens_cpu[r_idx, :m].numpy()[:] = mtp_positions + 1
                    self.slots_cpu[r_idx, :m].fill_(req_slot)
                    self.tokens_gpu[:m].copy_(self.tokens_cpu[r_idx, :m], non_blocking=True)
                    self.positions_gpu[:m].copy_(self.positions_cpu[r_idx, :m], non_blocking=True)
                    self.vis_lens_gpu[:m].copy_(self.vis_lens_cpu[r_idx, :m], non_blocking=True)
                    self.slots_gpu[:m].copy_(self.slots_cpu[r_idx, :m], non_blocking=True)
                    self._h2d_events[r_idx].record()
                    self.target_hidden_in_buf[:m].copy_(mtp_hidden)
                    self.qsl_gpu[0] = 0
                    self.qsl_gpu[1] = m
                    self.mtp_graphs[m].replay()
                else:
                    self._h2d_events[r_idx].record()
                    out_2048, out_hyper = self._stage_and_run_prefill_context(
                        tokens=mtp_tokens,
                        positions=mtp_positions,
                        req_slot=req_slot,
                        hidden=mtp_hidden,
                    )
                    self._sample_into_step(out_2048[m - 1 : m], 0)
                    if avail_k > 1:
                        last_hyper = out_hyper[m - 1 : m].clone()
                        s_idx = self._acquire_h2d_slot()
                        self.slots_cpu[s_idx, :1].fill_(req_slot)
                        self.slots_gpu[:1].copy_(self.slots_cpu[s_idx, :1], non_blocking=True)
                        self._h2d_events[s_idx].record()
                        if avail_k == k and self.mtp_tail_graph is not None:
                            self.tail_hidden_buf.copy_(last_hyper)
                            self.mtp_tail_graph.replay()
                        else:
                            self._run_autoregressive_tail(last_hyper, steps=avail_k)

                out_idx = len(drafted_specs)
                self.draft_out_tokens_batch_gpu[out_idx].copy_(
                    self.draft_out_tokens_gpu[:, 0].to(torch.int32)
                )
                drafted_specs.append((req_slot, avail_k))

        if not drafted_specs or self.runner.rank != 0:
            return {}
        n_drafted = len(drafted_specs)
        self.draft_out_tokens_cpu[:n_drafted].copy_(
            self.draft_out_tokens_batch_gpu[:n_drafted], non_blocking=True
        )
        self.draft_ready_event.record()
        self.draft_ready_event.synchronize()
        rows_list = self.draft_out_tokens_cpu[:n_drafted].tolist()
        return {
            slot: [int(tok) for tok in rows_list[i][:avail_k]]
            for i, (slot, avail_k) in enumerate(drafted_specs)
        }
