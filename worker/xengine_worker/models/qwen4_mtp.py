# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Qwen4 one-layer QSA + MoE + 4-stream HC multi-token predictor (CUDA-Graphed, zero NCCL).

Matches `Qwen4ExpForCausalLMMTP` (`mtp.*` weights in `Qwen/Qwen4-35B-A3B`):
- Input fusion (`_fuse_residual_linear_shared`):
  - `embed = embed_tokens[tokens_gpu]` (`[rows, 2048]`) -> `GemmaRMSNorm(2048)` -> `fc_embedding`
  - `hc_in [rows, 8192]` -> ungrouped `GemmaRMSNorm(8192)` -> per-branch `fc_hidden` (`[rows, 4, 2048]`)
  - `hyper = (emb_proj[:, None, :] + hid_proj).view(rows, 8192)`
- 1 QSA + 256-expert Top-8 MoE decoder layer (`mtp.layers.0`, no PLE)
- Multi-step speculative carry passes post-layer `hyper [1, 8192]` to subsequent MTP steps while
  `mtp.hyper_connection_mixer` mixes `hyper -> [1, 2048]` for shared `lm_head` argmax.
- Saves and restores the request slot's `[3, 128]` QSA `idx_k_tail` around speculative tail steps
  (`1..k-1`) on GPU so unaccepted draft steps never pollute future Block-4 compressed-K entries.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from evokernels.sm120.certified_lm_head import CertifiedArgmaxHead
from evokernels.sm120.qwen35_ops import (
    skinny_linear,
    zero_centered_rmsnorm,
)
from evokernels.sm120.qwen4_ops import (
    copy_slot_idx_k_tail,
    copy_slot_idx_k_tail_batch,
    grouped_zero_centered_rmsnorm,
    hc_combine_and_grouped_rmsnorm,
    hc_mix_from_normed,
    mtp_fuse_residual_broadcast,
    paged_qsa_decode_gated,
    paged_qsa_prefill_varlen_gated,
    qwen4_projection,
    qwen4_qsa_prologue_decode,
    qwen4_qsa_prologue_varlen,
    ungrouped_zero_centered_rmsnorm_8192,
)
from xengine_worker.shm_bridge import (
    DECODE_GRAPH_BUCKETS,
    select_decode_bucket,
)
from xengine_worker.models.qwen4_sm120 import (
    Qwen4HcWeights,
    Qwen4QsaLayerWeights,
    _Qwen4SafetensorReader,
    load_qwen4_hc_weights,
    load_qwen4_qsa_layer_weights,
)
from xengine_worker.spec_decode import VerifiedSequence


class Qwen4MtpDrafter:
    """CUDA-Graphed TP=1/2/4/8 in-checkpoint MTP drafter for `Qwen4StepRunner`."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.device = runner.device
        self.eps: float = runner.config.rms_norm_eps
        self.sm_scale: float = runner.config.head_dim**-0.5
        self.num_draft_tokens: int = runner.num_spec_tokens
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
        self.saved_idx_k_tail_buf = torch.zeros(
            (3, 128), dtype=torch.bfloat16, device=self.device
        )

        self.pre_fc_norm_embedding: torch.Tensor
        self.pre_fc_norm_hidden: torch.Tensor
        self.fc_embedding: torch.Tensor
        self.fc_hidden: torch.Tensor
        self.layer: Qwen4QsaLayerWeights
        self.final_hc: Qwen4HcWeights
        self._load_weights()

        mt = runner.max_step_tokens
        k = self.num_draft_tokens
        h_dim = runner.hidden_size
        hc_dim = runner.hc_hidden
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
        self.qkv_idx = torch.empty((mt, runner.qkv_idx_cols), dtype=torch.bfloat16, device=self.device)
        self.q = torch.empty((mt, runner.q_attn_cols), dtype=torch.bfloat16, device=self.device)
        self.gate = torch.empty((mt, runner.q_attn_cols), dtype=torch.bfloat16, device=self.device)
        self.idx_q = torch.empty((mt, 512), dtype=torch.bfloat16, device=self.device)
        self.attn = torch.empty((mt, runner.q_attn_cols), dtype=torch.bfloat16, device=self.device)

        self.tokens_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.slots_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.tokens_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.positions_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.slots_gpu = torch.zeros(mt, dtype=torch.int32, device=self.device)
        self.qsl_gpu = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.seq_lens_gpu = torch.zeros(1, dtype=torch.int32, device=self.device)

        max_verify_m = k + 1
        self.target_hidden_in_buf = torch.zeros(
            (max_verify_m, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.tail_hidden_buf = torch.zeros(
            (1, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.step_carry_hyper_buf = torch.zeros(
            (1, hc_dim), dtype=torch.bfloat16, device=self.device
        )
        self.step_positions_cpu = torch.zeros(k, dtype=torch.int32, pin_memory=True)
        self.step_seq_lens_cpu = torch.zeros(k, dtype=torch.int32, pin_memory=True)
        self.step_positions_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.step_seq_lens_gpu = torch.zeros(k, dtype=torch.int32, device=self.device)
        self.draft_out_tokens_gpu = torch.zeros(
            (k, 1, 2), dtype=torch.int32, device=self.device
        )
        self.draft_out_logprobs_gpu = torch.zeros(
            (k, 1, 2), dtype=torch.int32, device=self.device
        )
        self.draft_out_tokens_cpu = torch.zeros(
            (max(1, runner.max_seqs), k), dtype=torch.int32, pin_memory=True
        )
        self.draft_out_tokens_batch_gpu = torch.zeros(
            (max(1, runner.max_seqs), k), dtype=torch.int32, device=self.device
        )

        # Batched B >= 2 MTP drafting buffers (replaces O(B) serial graph replays)
        mb = max(1, runner.max_graph_bucket)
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
        self.batch_draft_tokens_gpu = torch.zeros((k, mb, 2), dtype=torch.int32, device=self.device)
        self.batch_draft_logprobs_gpu = torch.zeros(
            (k, mb, 2), dtype=torch.int32, device=self.device
        )
        # MTP drafting is always greedy argmax; INT8 screen + Cauchy-Schwarz BF16 rescore
        # cuts lm_head HBM traffic ~2x with provably exact argmax across TP=1/2/4/8.
        _shared_cert = getattr(runner, "_certified_head", None)
        self._certified_head: CertifiedArgmaxHead | None = (
            _shared_cert
            if _shared_cert is not None
            else (
                CertifiedArgmaxHead(
                    runner.lm_head_weight,
                    max_rows=max(16, mb) if runner.world_size == 1 else 16,
                    kmax=128,
                )
                if runner.lm_head_weight.device.type == "cuda"
                and runner.lm_head_weight.dtype == torch.bfloat16
                and runner.lm_head_weight.is_contiguous()
                else None
            )
        )

        self.mtp_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.mtp_tail_graph: torch.cuda.CUDAGraph | None = None
        self.mtp_batch_tail_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._pending_chunk_tail: dict[int, tuple[int, torch.Tensor]] = {}

    def _load_weights(self) -> None:
        runner = self.runner
        reader = _Qwen4SafetensorReader(runner.model_dir)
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
        self.layer = load_qwen4_qsa_layer_weights(
            reader,
            "mtp.layers.0.",
            runner.rank,
            runner.world_size,
            0,
            self.device,
            num_attention_heads=runner.config.num_attention_heads,
            num_experts=runner.num_experts,
            moe_intermediate_size=runner.config.moe_intermediate_size,
            hidden_size=runner.hidden_size,
        )
        self.final_hc = load_qwen4_hc_weights(
            reader, "mtp.hyper_connection_mixer.", self.device, has_inject=False
        )
        reader.close()

    def reset_caches(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.idx_k_comp_cache.zero_()
        self.idx_k_tail.zero_()
        self.saved_idx_k_tail_buf.zero_()
        self._pending_chunk_tail.clear()

    def clear_graphs(self) -> None:
        self.mtp_graphs.clear()
        self.mtp_tail_graph = None
        self.mtp_batch_tail_graphs.clear()

    def has_captured_graphs(self) -> bool:
        return bool(
            self.mtp_graphs
            or self.mtp_tail_graph is not None
            or self.mtp_batch_tail_graphs
        )

    def close(self) -> None:
        self.clear_graphs()
        self._pending_chunk_tail.clear()

    def _forward_gpu(
        self,
        *,
        tokens_gpu: torch.Tensor,
        positions_gpu: torch.Tensor,
        slots_gpu: torch.Tensor,
        target_hidden: torch.Tensor,
        seq_lens_gpu: torch.Tensor,
        rows: int,
        num_seqs: int = 1,
        qsl_gpu: torch.Tensor | None = None,
        is_decode_batch: bool = False,
        max_kv_len: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run MTP layer and return `(mixed_2048 [rows, 2048], mtp_hyper_8192 [rows, 8192])`."""
        runner = self.runner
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

        torch.index_select(runner.embed_weight, 0, tokens_gpu, out=embed)
        zero_centered_rmsnorm(
            embed, self.pre_fc_norm_embedding, out=emb_norm, eps=self.eps
        )
        qwen4_projection(emb_norm, self.fc_embedding, out=emb_proj)
        ungrouped_zero_centered_rmsnorm_8192(
            target_hidden, self.pre_fc_norm_hidden, out=hid_norm, eps=self.eps
        )
        qwen4_projection(
            hid_norm.view(rows * 4, self.hidden_size),
            self.fc_hidden,
            out=hid_proj.view(rows * 4, self.hidden_size),
        )
        mtp_fuse_residual_broadcast(emb_proj, hid_proj, out=hyper)

        grouped_zero_centered_rmsnorm(
            hyper, self.layer.attn_hc.hc_norm_w, out=h_norm, eps=self.eps
        )
        hc_mix_from_normed(
            h_norm,
            self.layer.attn_hc.w_down_inj,
            self.layer.attn_hc.w_up,
            down_inj_buf=runner.hc_down_inj_buf,
            low_buf=runner.hc_low_buf,
            up_buf=runner.hc_up_buf,
            mixed_out=mixed,
            inj_out=inj,
        )

        qkv_idx = self.qkv_idx[:rows]
        q = self.q[:rows]
        gate = self.gate[:rows]
        idx_q = self.idx_q[:rows]
        attn = self.attn[:rows]
        skinny_linear(mixed, self.layer.w_qkv_idx, out=qkv_idx)
        use_compact_qsa = rows <= runner.partial_acc_buf.shape[0]
        if rows == 1 or is_decode_batch:
            qwen4_qsa_prologue_decode(
                qkv_idx,
                positions_gpu,
                slots_gpu,
                runner.page_table_gpu,
                self.layer.q_norm_w,
                self.layer.k_norm_w,
                self.layer.idx_q_norm_w,
                self.layer.idx_k_norm_w,
                runner.cos_cache,
                runner.sin_cache,
                q_out=q,
                gate_out=gate,
                idx_q_out=idx_q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                idx_k_tail=self.idx_k_tail,
                idx_k_comp_cache=self.idx_k_comp_cache,
                num_active_rows=rows,
                eps=self.eps,
                n_q_local=runner.n_q_local,
                n_kv_local=runner.n_kv_local,
            )
            paged_qsa_decode_gated(
                q,
                gate,
                idx_q,
                self.k_cache,
                self.v_cache,
                self.idx_k_comp_cache,
                runner.page_table_gpu,
                positions_gpu,
                seq_lens_gpu,
                slots_gpu,
                qsa_scores_buf=runner.qsa_scores_buf[:rows],
                qsa_page_mask_buf=runner.qsa_page_mask_buf[:rows],
                qsa_top512_buf=runner.qsa_top512_buf[:rows],
                partial_acc=runner.partial_acc_buf[:rows],
                partial_m=runner.partial_m_buf[:rows],
                partial_l=runner.partial_l_buf[:rows],
                out=attn,
                num_active_seqs=rows,
                sm_scale=self.sm_scale,
                n_q_local=runner.n_q_local,
                n_kv_local=runner.n_kv_local,
                pos_is_seqlen=is_decode_batch,
                qsa_vis_lens_buf=runner.qsa_vis_lens_buf[:rows],
                fi_topk_ws=runner._fi_topk_ws,
            )
            qwen4_projection(attn, self.layer.w_o_proj, out=proj)
            if runner.world_size > 1:
                runner._all_reduce_decode(proj, output=reduced)
            else:
                reduced = proj
        else:
            eff_qsl = qsl_gpu if qsl_gpu is not None else self.qsl_gpu
            qwen4_qsa_prologue_varlen(
                qkv_idx,
                eff_qsl,
                positions_gpu,
                slots_gpu,
                runner.page_table_gpu,
                self.layer.q_norm_w,
                self.layer.k_norm_w,
                self.layer.idx_q_norm_w,
                self.layer.idx_k_norm_w,
                runner.cos_cache,
                runner.sin_cache,
                q_out=q,
                gate_out=gate,
                idx_q_out=idx_q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                idx_k_tail=self.idx_k_tail,
                idx_k_comp_cache=self.idx_k_comp_cache,
                num_seqs=num_seqs,
                eps=self.eps,
                n_q_local=runner.n_q_local,
                n_kv_local=runner.n_kv_local,
            )
            if use_compact_qsa:
                paged_qsa_decode_gated(
                    q,
                    gate,
                    idx_q,
                    self.k_cache,
                    self.v_cache,
                    self.idx_k_comp_cache,
                    runner.page_table_gpu,
                    positions_gpu,
                    positions_gpu,
                    slots_gpu,
                    qsa_scores_buf=runner.qsa_scores_buf[:rows],
                    qsa_page_mask_buf=runner.qsa_page_mask_buf[:rows],
                    qsa_top512_buf=runner.qsa_top512_buf[:rows],
                    partial_acc=runner.partial_acc_buf[:rows],
                    partial_m=runner.partial_m_buf[:rows],
                    partial_l=runner.partial_l_buf[:rows],
                    out=attn,
                    num_active_seqs=rows,
                    sm_scale=self.sm_scale,
                    n_q_local=runner.n_q_local,
                    n_kv_local=runner.n_kv_local,
                    pos_is_seqlen=True,
                    query_start_loc=eff_qsl,
                    num_seqs=num_seqs,
                    max_q_len=rows,
                    qsa_vis_lens_buf=runner.qsa_vis_lens_buf[:rows],
                    fi_topk_ws=runner._fi_topk_ws,
                )
            else:
                paged_qsa_prefill_varlen_gated(
                    q,
                    gate,
                    idx_q,
                    self.k_cache,
                    self.v_cache,
                    self.idx_k_comp_cache,
                    runner.page_table_gpu,
                    eff_qsl,
                    positions_gpu,
                    slots_gpu,
                    qsa_scores_buf=runner.qsa_scores_buf,
                    qsa_page_mask_buf=runner.qsa_page_mask_buf[:rows],
                    out=attn,
                    num_seqs=num_seqs,
                    max_q_len=rows,
                    sm_scale=self.sm_scale,
                    n_q_local=runner.n_q_local,
                    n_kv_local=runner.n_kv_local,
                    qsa_page_group_mask_buf=runner.qsa_page_group_mask_buf[:rows],
                    max_kv_len=max_kv_len,
                )
            qwen4_projection(attn, self.layer.w_o_proj, out=proj)
            if runner.world_size > 1:
                runner._all_reduce_prefill(proj, output=reduced)
            else:
                reduced = proj

        hc_combine_and_grouped_rmsnorm(
            reduced,
            hyper,
            inj,
            self.layer.mlp_hc.hc_norm_w,
            next_h_norm_out=h_norm,
            eps=self.eps,
        )
        hc_mix_from_normed(
            h_norm,
            self.layer.mlp_hc.w_down_inj,
            self.layer.mlp_hc.w_up,
            down_inj_buf=runner.hc_down_inj_buf,
            low_buf=runner.hc_low_buf,
            up_buf=runner.hc_up_buf,
            mixed_out=mixed,
            inj_out=inj,
        )
        moe = runner._run_moe_layer(self.layer, mixed, num_active_rows=rows)
        if runner.world_size > 1:
            if rows == 1 or is_decode_batch:
                runner._all_reduce_decode(moe, output=reduced)
            else:
                runner._all_reduce_prefill(moe, output=reduced)
        else:
            reduced = moe

        hc_combine_and_grouped_rmsnorm(
            reduced,
            hyper,
            inj,
            self.final_hc.hc_norm_w,
            next_h_norm_out=h_norm,
            eps=self.eps,
        )
        hc_mix_from_normed(
            h_norm,
            self.final_hc.w_down_inj,
            self.final_hc.w_up,
            down_inj_buf=runner.hc_down_inj_buf,
            low_buf=runner.hc_low_buf,
            up_buf=runner.hc_up_buf,
            mixed_out=out_2048,
            inj_out=None,
        )
        return out_2048, hyper

    def _sample_into_step(self, hidden_1row: torch.Tensor, step_idx: int) -> None:
        runner = self.runner
        if self._certified_head is not None:
            ids, vals = self._certified_head.forward_local_argmax(hidden_1row)
            runner.argmax_channel.reduce_local_argmax(
                vals,
                ids,
                local_top2_vals=runner.local_max_vals_buf[:1],
                local_top2_ids=runner.local_max_ids_buf[:1],
                out_tokens=self.draft_out_tokens_gpu[step_idx],
                out_logprob_bits=self.draft_out_logprobs_gpu[step_idx],
                vocab_per_rank=runner.vocab_per_rank,
            )
            return
        logits = runner.logits_local_buf[:1]
        torch.matmul(hidden_1row, runner.lm_head_weight.t(), out=logits)
        runner.argmax_channel.gather_argmax(
            logits,
            local_top2_vals=runner.local_max_vals_buf[:1],
            local_top2_ids=runner.local_max_ids_buf[:1],
            out_tokens=self.draft_out_tokens_gpu[step_idx],
            out_logprob_bits=self.draft_out_logprobs_gpu[step_idx],
            vocab_per_rank=runner.vocab_per_rank,
        )

    def _sample_batch_into_step(
        self, hidden_rows: torch.Tensor, step_idx: int, count: int
    ) -> None:
        runner = self.runner
        if self._certified_head is not None and count <= self._certified_head.max_rows:
            ids, vals = self._certified_head.forward_local_argmax(hidden_rows)
            runner.argmax_channel.reduce_local_argmax(
                vals,
                ids,
                local_top2_vals=runner.local_max_vals_buf[:count],
                local_top2_ids=runner.local_max_ids_buf[:count],
                out_tokens=self.batch_draft_tokens_gpu[step_idx, :count],
                out_logprob_bits=self.batch_draft_logprobs_gpu[step_idx, :count],
                vocab_per_rank=runner.vocab_per_rank,
            )
            return
        logits = runner.logits_local_buf[:count]
        torch.matmul(hidden_rows, runner.lm_head_weight.t(), out=logits)
        runner.argmax_channel.gather_argmax(
            logits,
            local_top2_vals=runner.local_max_vals_buf[:count],
            local_top2_ids=runner.local_max_ids_buf[:count],
            out_tokens=self.batch_draft_tokens_gpu[step_idx, :count],
            out_logprob_bits=self.batch_draft_logprobs_gpu[step_idx, :count],
            vocab_per_rank=runner.vocab_per_rank,
        )

    def _run_batched_autoregressive_tail(
        self, bucket: int, *, steps: int | None = None
    ) -> None:
        tail_steps = self.num_draft_tokens if steps is None else steps
        slots_b = self.batch_slots_gpu[:bucket]
        copy_slot_idx_k_tail_batch(
            self.idx_k_tail, self.batch_saved_idx_k_tail_buf, slots_b, bucket, save=True
        )
        self.batch_carry_hyper_buf[:bucket].copy_(self.batch_tail_hidden_buf[:bucket])
        for step_idx in range(1, tail_steps):
            pos_b = self.batch_step_positions_gpu[step_idx, :bucket]
            out_2048, next_hyper = self._forward_gpu(
                tokens_gpu=self.batch_draft_tokens_gpu[step_idx - 1, :bucket, 0],
                positions_gpu=pos_b,
                slots_gpu=slots_b,
                target_hidden=self.batch_carry_hyper_buf[:bucket],
                seq_lens_gpu=pos_b,
                rows=bucket,
                num_seqs=bucket,
                is_decode_batch=True,
            )
            self._sample_batch_into_step(out_2048, step_idx, bucket)
            if step_idx + 1 < tail_steps:
                self.batch_carry_hyper_buf[:bucket].copy_(next_hyper)
        copy_slot_idx_k_tail_batch(
            self.idx_k_tail, self.batch_saved_idx_k_tail_buf, slots_b, bucket, save=False
        )

    def _run_autoregressive_tail(
        self, start_hyper_8192: torch.Tensor, *, steps: int | None = None
    ) -> None:
        slot_1 = self.slots_gpu[:1]
        tail_steps = self.num_draft_tokens if steps is None else steps
        copy_slot_idx_k_tail(self.idx_k_tail, self.saved_idx_k_tail_buf, slot_1, save=True)
        self.step_carry_hyper_buf.copy_(start_hyper_8192)
        for step_idx in range(1, tail_steps):
            out_2048, next_hyper = self._forward_gpu(
                tokens_gpu=self.draft_out_tokens_gpu[step_idx - 1, :1, 0],
                positions_gpu=self.step_positions_gpu[step_idx : step_idx + 1],
                slots_gpu=slot_1,
                target_hidden=self.step_carry_hyper_buf,
                seq_lens_gpu=self.step_seq_lens_gpu[step_idx : step_idx + 1],
                rows=1,
            )
            self._sample_into_step(out_2048, step_idx)
            if step_idx + 1 < tail_steps:
                self.step_carry_hyper_buf.copy_(next_hyper)
        copy_slot_idx_k_tail(self.idx_k_tail, self.saved_idx_k_tail_buf, slot_1, save=False)

    def _run_verify_draft_chain(self, m: int) -> None:
        out_2048, out_hyper = self._forward_gpu(
            tokens_gpu=self.tokens_gpu[:m],
            positions_gpu=self.positions_gpu[:m],
            slots_gpu=self.slots_gpu[:m],
            target_hidden=self.target_hidden_in_buf[:m],
            seq_lens_gpu=self.step_seq_lens_gpu[:1],
            rows=m,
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
        k = self.num_draft_tokens

        for warm_m in (2, 5, 16, 32):
            if warm_m > runner.max_step_tokens:
                continue
            self.tokens_gpu[:warm_m].zero_()
            self.positions_gpu[:warm_m].copy_(
                torch.arange(warm_m, dtype=torch.int32, device=self.device)
            )
            self.slots_gpu[:warm_m].fill_(runner.dummy_slot)
            self.qsl_gpu[0] = 0
            self.qsl_gpu[1] = warm_m
            self.seq_lens_gpu[0] = warm_m
            self._forward_gpu(
                tokens_gpu=self.tokens_gpu[:warm_m],
                positions_gpu=self.positions_gpu[:warm_m],
                slots_gpu=self.slots_gpu[:warm_m],
                target_hidden=runner.hyper_buf[:warm_m],
                seq_lens_gpu=self.seq_lens_gpu,
                rows=warm_m,
            )
            torch.cuda.synchronize(self.device)
            runner._barrier()

        for m in range(1, k + 2):
            if m > runner.max_step_tokens:
                break
            self.tokens_gpu[:m].zero_()
            self.positions_gpu[:m].copy_(
                torch.arange(m, dtype=torch.int32, device=self.device)
            )
            self.slots_gpu[:m].fill_(runner.dummy_slot)
            self.target_hidden_in_buf[:m].zero_()
            self.qsl_gpu[0] = 0
            self.qsl_gpu[1] = m
            base_pos = m - 1
            step_pos = torch.arange(base_pos, base_pos + k, dtype=torch.int32)
            self.step_positions_gpu.copy_(step_pos.to(self.device))
            self.step_seq_lens_gpu.copy_((step_pos + 1).to(self.device))

            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_verify_draft_chain(m)
            capture_stream.synchronize()
            runner._barrier()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_verify_draft_chain(m)
            capture_stream.synchronize()
            runner._barrier()
            self.mtp_graphs[m] = g

        if k > 1:
            self.slots_gpu[:1].fill_(runner.dummy_slot)
            self.tail_hidden_buf.zero_()
            self.draft_out_tokens_gpu.zero_()
            step_pos = torch.arange(1, 1 + k, dtype=torch.int32)
            self.step_positions_gpu.copy_(step_pos.to(self.device))
            self.step_seq_lens_gpu.copy_((step_pos + 1).to(self.device))
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_autoregressive_tail(self.tail_hidden_buf)
            capture_stream.synchronize()
            runner._barrier()

            tail_g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(tail_g, pool=graph_pool, stream=capture_stream):
                self._run_autoregressive_tail(self.tail_hidden_buf)
            capture_stream.synchronize()
            runner._barrier()
            self.mtp_tail_graph = tail_g

            spec_cap = int(getattr(runner, "max_spec_graph_bucket", 0) or runner.max_graph_bucket)
            batch_buckets = [
                b for b in DECODE_GRAPH_BUCKETS if 2 <= b <= min(runner.max_graph_bucket, spec_cap)
            ]
            for b in batch_buckets:
                self.batch_slots_gpu[:b].fill_(runner.dummy_slot)
                self.batch_tail_hidden_buf[:b].zero_()
                self.batch_draft_tokens_gpu[:, :b, :].zero_()
                for s_i in range(k):
                    self.batch_step_positions_gpu[s_i, :b].fill_(1 + s_i)
                capture_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        self._run_batched_autoregressive_tail(b)
                capture_stream.synchronize()
                runner._barrier()

                bg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(bg, pool=graph_pool, stream=capture_stream):
                    self._run_batched_autoregressive_tail(b)
                capture_stream.synchronize()
                runner._barrier()
                self.mtp_batch_tail_graphs[b] = bg

        self.reset_caches()

    def _stage_and_run_prefill_context(
        self,
        *,
        tokens: np.ndarray,
        positions: np.ndarray,
        req_slot: int,
        hidden: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows = int(tokens.shape[0])
        np.copyto(self.tokens_cpu[:rows].numpy(), tokens)
        np.copyto(self.positions_cpu[:rows].numpy(), positions)
        self.slots_cpu[:rows].fill_(req_slot)
        self.tokens_gpu[:rows].copy_(self.tokens_cpu[:rows], non_blocking=True)
        self.positions_gpu[:rows].copy_(self.positions_cpu[:rows], non_blocking=True)
        self.slots_gpu[:rows].copy_(self.slots_cpu[:rows], non_blocking=True)
        self.qsl_gpu[0] = 0
        self.qsl_gpu[1] = rows
        max_kv_len = int(positions[-1]) + 1
        self.seq_lens_gpu[0] = max_kv_len
        return self._forward_gpu(
            tokens_gpu=self.tokens_gpu[:rows],
            positions_gpu=self.positions_gpu[:rows],
            slots_gpu=self.slots_gpu[:rows],
            target_hidden=hidden,
            seq_lens_gpu=self.seq_lens_gpu,
            rows=rows,
            max_kv_len=max_kv_len,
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
        max_ctx = min(
            int(getattr(self.runner, "max_model_len", max_pt_tokens)),
            max_pt_tokens,
        )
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
                        tokens=np.array([token_ids[begin]], dtype=np.int32),
                        positions=np.array([prev_pos], dtype=np.int32),
                        req_slot=req_slot,
                        hidden=prev_h,
                    )
                if end - begin > 1:
                    self._stage_and_run_prefill_context(
                        tokens=token_ids[begin + 1 : end].astype(np.int32, copy=False),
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
                    tokens=np.array([token_ids[begin]], dtype=np.int32),
                    positions=np.array([prev_pos], dtype=np.int32),
                    req_slot=req_slot,
                    hidden=prev_h,
                )

            if len(sequence.rows) == 1 and end - begin > 1:
                mtp_tokens = np.empty(end - begin, dtype=np.int32)
                mtp_tokens[:-1] = token_ids[begin + 1 : end]
                mtp_tokens[-1] = sequence.accepted_tokens[0]
                mtp_positions = positions[begin:end].astype(np.int32, copy=False)
                mtp_hidden = target_hidden[begin:end]
            else:
                m_acc = len(sequence.accepted_tokens)
                mtp_tokens = np.asarray(sequence.accepted_tokens, dtype=np.int32)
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
            if avail_k <= 0:
                continue
            pending_batched.append((req_slot, mtp_tokens, mtp_positions, mtp_hidden, avail_k))

        # Fast batched MTP-3 path for B >= 2 verified decode sequences (replaces O(B) serial replays).
        max_batch_rows = min(
            int(self.batch_hidden_in_buf.shape[0]),
            int(self.runner.partial_acc_buf.shape[0]),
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
            bucket = select_decode_bucket(n_b, max_mtp_batch)
            tok_np = self.tokens_cpu.numpy()
            pos_np = self.positions_cpu.numpy()
            slot_np = self.slots_cpu.numpy()
            qsl_np = self.batch_qsl_cpu.numpy()
            last_rows_np = self.batch_last_rows_cpu.numpy()
            b_slots_np = self.batch_slots_cpu.numpy()
            b_step_pos_np = self.batch_step_positions_cpu.numpy()

            cursor = 0
            qsl_np[0] = 0
            for bi, (req_slot, mtp_tokens, mtp_positions, mtp_hidden, _avail_k) in enumerate(
                pending_batched
            ):
                m_i = int(mtp_tokens.shape[0])
                tok_np[cursor : cursor + m_i] = mtp_tokens
                pos_np[cursor : cursor + m_i] = mtp_positions
                slot_np[cursor : cursor + m_i] = req_slot
                self.batch_hidden_in_buf[cursor : cursor + m_i].copy_(mtp_hidden)
                cursor += m_i
                qsl_np[bi + 1] = cursor
                last_rows_np[bi] = cursor - 1
                b_slots_np[bi] = req_slot
                last_p = int(mtp_positions[-1])
                for s_i in range(k):
                    b_step_pos_np[s_i, bi] = last_p + s_i
            if bucket > n_b:
                b_slots_np[n_b:bucket] = self.runner.dummy_slot
                b_step_pos_np[:, n_b:bucket] = 0

            total_m = cursor
            self.tokens_gpu[:total_m].copy_(self.tokens_cpu[:total_m], non_blocking=True)
            self.positions_gpu[:total_m].copy_(self.positions_cpu[:total_m], non_blocking=True)
            self.slots_gpu[:total_m].copy_(self.slots_cpu[:total_m], non_blocking=True)
            self.batch_qsl_gpu[: n_b + 1].copy_(self.batch_qsl_cpu[: n_b + 1], non_blocking=True)
            self.batch_last_rows_gpu[:n_b].copy_(
                self.batch_last_rows_cpu[:n_b], non_blocking=True
            )
            self.batch_slots_gpu[:bucket].copy_(self.batch_slots_cpu[:bucket], non_blocking=True)
            self.batch_step_positions_gpu[:, :bucket].copy_(
                self.batch_step_positions_cpu[:, :bucket], non_blocking=True
            )

            out_2048, out_hyper = self._forward_gpu(
                tokens_gpu=self.tokens_gpu[:total_m],
                positions_gpu=self.positions_gpu[:total_m],
                slots_gpu=self.slots_gpu[:total_m],
                target_hidden=self.batch_hidden_in_buf[:total_m],
                seq_lens_gpu=self.positions_gpu[:total_m],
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
                self.batch_draft_tokens_gpu[0, n_b:bucket, :].zero_()
            if k > 1:
                if bucket in self.mtp_batch_tail_graphs:
                    self.mtp_batch_tail_graphs[bucket].replay()
                else:
                    self._run_batched_autoregressive_tail(bucket)
            self.draft_out_tokens_batch_gpu[:n_b].copy_(
                self.batch_draft_tokens_gpu[:, :n_b, 0].transpose(0, 1)
            )
            for req_slot, _t, _p, _h, avail_k in pending_batched:
                drafted_specs.append((req_slot, avail_k))
        else:
            for req_slot, mtp_tokens, mtp_positions, mtp_hidden, avail_k in pending_batched:
                m = int(mtp_tokens.shape[0])
                last_pos = int(mtp_positions[-1])
                step_pos_np = self.step_positions_cpu.numpy()
                step_sl_np = self.step_seq_lens_cpu.numpy()
                for s_i in range(avail_k):
                    p = last_pos + s_i
                    step_pos_np[s_i] = p
                    step_sl_np[s_i] = p + 1
                self.step_positions_gpu.copy_(self.step_positions_cpu, non_blocking=True)
                self.step_seq_lens_gpu.copy_(self.step_seq_lens_cpu, non_blocking=True)

                if avail_k == k and m in self.mtp_graphs:
                    np.copyto(self.tokens_cpu[:m].numpy(), mtp_tokens)
                    np.copyto(self.positions_cpu[:m].numpy(), mtp_positions)
                    self.slots_cpu[:m].fill_(req_slot)
                    self.tokens_gpu[:m].copy_(self.tokens_cpu[:m], non_blocking=True)
                    self.positions_gpu[:m].copy_(self.positions_cpu[:m], non_blocking=True)
                    self.slots_gpu[:m].copy_(self.slots_cpu[:m], non_blocking=True)
                    self.target_hidden_in_buf[:m].copy_(mtp_hidden)
                    self.qsl_gpu[0] = 0
                    self.qsl_gpu[1] = m
                    self.mtp_graphs[m].replay()
                else:
                    out_2048, out_hyper = self._stage_and_run_prefill_context(
                        tokens=mtp_tokens,
                        positions=mtp_positions,
                        req_slot=req_slot,
                        hidden=mtp_hidden,
                    )
                    self._sample_into_step(out_2048[m - 1 : m], 0)
                    if avail_k > 1:
                        last_hyper = out_hyper[m - 1 : m].clone()
                        self.slots_cpu[:1].fill_(req_slot)
                        self.slots_gpu[:1].copy_(self.slots_cpu[:1], non_blocking=True)
                        if avail_k == k and self.mtp_tail_graph is not None:
                            self.tail_hidden_buf.copy_(last_hyper)
                            self.mtp_tail_graph.replay()
                        else:
                            self._run_autoregressive_tail(last_hyper, steps=avail_k)

                out_idx = len(drafted_specs)
                self.draft_out_tokens_batch_gpu[out_idx].copy_(
                    self.draft_out_tokens_gpu[:, 0, 0]
                )
                drafted_specs.append((req_slot, avail_k))

        if not drafted_specs or self.runner.rank != 0:
            return {}
        n_drafted = len(drafted_specs)
        self.draft_out_tokens_cpu[:n_drafted].copy_(
            self.draft_out_tokens_batch_gpu[:n_drafted], non_blocking=True
        )
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        rows_list = self.draft_out_tokens_cpu[:n_drafted].tolist()
        return {
            slot: [int(tok) for tok in rows_list[i][:avail_k]]
            for i, (slot, avail_k) in enumerate(drafted_specs)
        }
