# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native zero-vLLM SM120 3-layer DSpark (`mtp.0..2` + `markov_head`) drafter for DeepSeek-V4.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from evokernels.sm120.dsv41_native_ops import (
    apply_rope_inplace_sm120,
    dspark_verify_prep_sm120,
    dsv41_router_topk_sm120,
    fused_mtp_ctx_kv_epilogue_sm120,
    mhc_mixes_sinkhorn_sm120,
    mhc_pre_rmsnorm_sm120,
    mxfp8_linear,
    mxfp8_linear_from_quant,
    quantize_mxfp8_activations,
    rmsnorm_bf16_sm120,
    sparse_attn_sm120_forward,
    swiglu_limit_from_fused_w13_sm120,
)
from xengine_worker.shm_bridge import (
    DECODE_GRAPH_BUCKETS,
    SeqResult,
    select_decode_bucket,
)
from xengine_worker.spec_decode import VerifiedSequence

if TYPE_CHECKING:
    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner


class DeepSeekV41Sm120DSparkDrafter:
    """Native SM120 3-layer DSpark MTP + Markov head drafter (`K <= 5`, zero-vLLM, CUDA-Graphed)."""

    def __init__(self, runner: DeepSeekV41Sm120StepRunner) -> None:
        self.runner = runner
        self.num_draft_tokens: int = runner.num_spec_tokens
        self.noise_token_id: int = runner.dspark_noise_token_id
        self.vpr: int = runner.vocab_per_rank
        k = self.num_draft_tokens

        max_draft_rows = min(512, runner.max_step_tokens)
        self.draft_buckets: list[int] = [
            b
            for b in DECODE_GRAPH_BUCKETS
            if b <= runner.max_graph_bucket and b * k <= max_draft_rows
        ]
        max_b = self.draft_buckets[-1] if self.draft_buckets else max(1, runner.max_seqs)
        max_rows = max_b * k
        dev = runner.device

        self.draft_tokens_cpu = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, pin_memory=True
        )
        self.draft_tokens_gpu = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, device=dev
        )
        self.draft_positions_cpu = torch.zeros(max_rows, dtype=torch.int32, pin_memory=True)
        self.draft_positions_gpu = torch.zeros(max_rows, dtype=torch.int32, device=dev)
        self.draft_last_ctx_pos_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
        self.draft_last_ctx_pos_gpu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.draft_swa_bt_cpu = torch.zeros(
            (max_b, runner.bt_width), dtype=torch.int32, pin_memory=True
        )
        self.draft_swa_bt_gpu = torch.zeros(
            (max_b, runner.bt_width), dtype=torch.int32, device=dev
        )

        self.ctx_positions_cpu = torch.zeros(
            runner.max_step_tokens, dtype=torch.int32, pin_memory=True
        )
        self.ctx_positions_gpu = torch.zeros(runner.max_step_tokens, dtype=torch.int32, device=dev)
        self.ctx_swa_slots_cpu = torch.zeros(
            runner.max_step_tokens, dtype=torch.int64, pin_memory=True
        )
        self.ctx_swa_slots_gpu = torch.zeros(runner.max_step_tokens, dtype=torch.int64, device=dev)
        self.ctx_rows_cpu = torch.zeros(
            runner.max_step_tokens, dtype=torch.int64, pin_memory=True
        )
        self.ctx_rows_gpu = torch.zeros(runner.max_step_tokens, dtype=torch.int64, device=dev)

        # Dedicated MTP router buffers (`128` experts, `top_k=3`)
        self.mtp_router_logits_buf = torch.empty(
            (max_rows, runner.dspark_n_experts), dtype=torch.bfloat16, device=dev
        )
        self.mtp_topk_weights_buf = torch.empty(
            (max_rows, runner.dspark_top_k), dtype=torch.float32, device=dev
        )
        self.mtp_topk_ids_buf = torch.empty(
            (max_rows, runner.dspark_top_k), dtype=torch.int32, device=dev
        )

        # Markov head buffers
        self.markov_vec_bf16_buf = torch.zeros(
            (max_b, runner.dspark_markov_rank), dtype=torch.bfloat16, device=dev
        )
        self.base_logits_bf16_buf = torch.zeros(
            (max_rows, self.vpr), dtype=torch.bfloat16, device=dev
        )
        self.step_logits_bf16_buf = torch.zeros(
            (max_b, self.vpr), dtype=torch.bfloat16, device=dev
        )
        self.draft_out_tokens_gpu = torch.zeros((k, max_b, 2), dtype=torch.int32, device=dev)
        self.draft_out_logprobs_gpu = torch.zeros((k, max_b, 2), dtype=torch.int32, device=dev)
        self.draft_out_tokens_cpu = torch.zeros((k, max_b), dtype=torch.int32, pin_memory=True)
        self._draft_out_tokens_np = self.draft_out_tokens_cpu.numpy()

        # Fused zero-host-stall verify+draft staging buffers (double-buffered D2H pinned outputs)
        self.spec_seq_meta_cpu = torch.zeros((max_b, 2), dtype=torch.int64, pin_memory=True)
        self.spec_seq_meta_gpu = torch.zeros((max_b, 2), dtype=torch.int64, device=dev)
        self.spec_acc_lens_cpu = torch.zeros((2, max_b), dtype=torch.int32, pin_memory=True)
        self.spec_acc_lens_gpu = torch.zeros((max_b,), dtype=torch.int32, device=dev)
        self.draft_out_tokens_pinned = torch.zeros(
            (2, k, max_b), dtype=torch.int32, pin_memory=True
        )

        self._w_offs_128 = torch.arange(128, dtype=torch.int32, device=dev)
        self._k_offs = torch.arange(k, dtype=torch.int32, device=dev)
        self._arange_b_i64 = torch.arange(max_b, dtype=torch.int64, device=dev)
        self._draft_topk_width = ((128 + k + 31) // 32) * 32
        self.draft_topk_buf = torch.full(
            (max_rows, self._draft_topk_width), -1, dtype=torch.int32, device=dev
        )
        self.draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.post_verify_draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def has_fused_post_verify_graph(self, v_bucket: int) -> bool:
        return v_bucket in self.post_verify_draft_graphs

    def store_context_kv_graphed(
        self,
        v_rows: int,
        main_x: torch.Tensor,
        *,
        ctx_slots: torch.Tensor | None = None,
    ) -> None:
        runner = self.runner
        if v_rows <= 0:
            return
        mx_fp8, mx_sf = quantize_mxfp8_activations(main_x[:v_rows])
        pos_i32 = runner.positions_gpu[:v_rows]
        slots = self.ctx_swa_slots_gpu[:v_rows] if ctx_slots is None else ctx_slots[:v_rows]
        kv = runner.kv_buf[:v_rows]
        for stage in runner.mtp_layers:
            assert stage.wkv_only is not None
            mxfp8_linear_from_quant(mx_fp8, mx_sf, stage.wkv_only, out=kv)
            fused_mtp_ctx_kv_epilogue_sm120(
                kv,
                stage.kv_norm_weight,
                runner.swa_cos_sin_gpu,
                pos_i32,
                slots,
                kv_arena=runner.kv_arena,
                layer_swa_base=runner.swa_arena_base[stage.arena_swa_layer_idx],
                rope_dim=64,
                eps=runner.norm_eps,
            )

    def build_fused_seq_results(
        self,
        *,
        parity: int,
        num_seqs: int,
        width: int,
        seq_slots_np: np.ndarray,
        pos_starts_np: np.ndarray,
        max_ctx: int,
    ) -> list[SeqResult]:
        k = self.num_draft_tokens
        out_tok_np = self.runner._out_tokens_np[parity]
        out_lp_np = self.runner._out_logprobs_np[parity]
        acc_np = self.spec_acc_lens_cpu[parity, :num_seqs].numpy()
        draft_tok_np = self.draft_out_tokens_pinned[parity, :, :num_seqs].numpy()
        outputs: list[SeqResult] = []
        for s in range(num_seqs):
            acc = max(1, min(width, int(acc_np[s])))
            v_base = s * width
            accepted = [int(out_tok_np[v_base + j, 0]) for j in range(acc)]
            logprobs = [int(out_lp_np[v_base + j, 0]) & 0xFFFF_FFFF for j in range(acc)]
            pos_next = int(pos_starts_np[s]) + acc
            max_k = max(0, min(k, max_ctx - pos_next))
            next_drafts = [int(draft_tok_np[j, s]) for j in range(max_k)]
            outputs.append(
                SeqResult(
                    req_slot=int(seq_slots_np[s]),
                    accepted_token=accepted[0],
                    accepted_logprob_bits=logprobs[0],
                    accepted_tokens=accepted,
                    accepted_logprobs_bits=logprobs,
                    next_draft_tokens=next_drafts,
                    runner_up_token=int(out_tok_np[v_base, 1]),
                    runner_up_logprob_bits=int(out_lp_np[v_base, 1]) & 0xFFFF_FFFF,
                )
            )
        return outputs

    def store_context_kv(
        self,
        main_x: torch.Tensor,
        *,
        ctx_rows_np: np.ndarray,
        ctx_slots_np: np.ndarray,
        positions_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> None:
        n_ctx = int(ctx_rows_np.shape[0])
        if n_ctx == 0:
            return
        runner = self.runner
        max_ctx = min(runner.max_model_len, page_table_np.shape[1] * 128)
        pos_sel = positions_np[ctx_rows_np].astype(np.int64)
        valid = (pos_sel >= 0) & (pos_sel < max_ctx) & ((pos_sel // 128) < page_table_np.shape[1])
        if not bool(np.all(valid)):
            ctx_rows_np = ctx_rows_np[valid]
            ctx_slots_np = ctx_slots_np[valid]
            pos_sel = pos_sel[valid]
            n_ctx = int(ctx_rows_np.shape[0])
            if n_ctx == 0:
                return

        mla_vb = (page_table_np[ctx_slots_np, pos_sel // 128] + 1).astype(np.int32)
        if runner._swa_pool is not None:
            phys_vb = runner._swa_pool.lookup(mla_vb).astype(np.int64)
        else:
            phys_vb = mla_vb.astype(np.int64)
        base_slots = np.where(phys_vb > 0, phys_vb * 128 + (pos_sel % 128), 0).astype(np.int64)

        np.copyto(self.ctx_positions_cpu[:n_ctx].numpy(), pos_sel.astype(np.int32))
        np.copyto(self.ctx_swa_slots_cpu[:n_ctx].numpy(), base_slots)
        self.ctx_positions_gpu[:n_ctx].copy_(self.ctx_positions_cpu[:n_ctx], non_blocking=True)
        self.ctx_swa_slots_gpu[:n_ctx].copy_(self.ctx_swa_slots_cpu[:n_ctx], non_blocking=True)

        if n_ctx == main_x.shape[0] and bool(np.array_equal(ctx_rows_np, np.arange(n_ctx))):
            mx = main_x
        else:
            np.copyto(self.ctx_rows_cpu[:n_ctx].numpy(), ctx_rows_np.astype(np.int64))
            self.ctx_rows_gpu[:n_ctx].copy_(self.ctx_rows_cpu[:n_ctx], non_blocking=True)
            mx = main_x.index_select(0, self.ctx_rows_gpu[:n_ctx])

        mx_fp8, mx_sf = quantize_mxfp8_activations(mx)
        pos_i32 = self.ctx_positions_gpu[:n_ctx]
        base_s = self.ctx_swa_slots_gpu[:n_ctx]
        kv = runner.kv_buf[:n_ctx]
        for stage in runner.mtp_layers:
            assert stage.wkv_only is not None
            mxfp8_linear_from_quant(mx_fp8, mx_sf, stage.wkv_only, out=kv)
            fused_mtp_ctx_kv_epilogue_sm120(
                kv,
                stage.kv_norm_weight,
                runner.swa_cos_sin_gpu,
                pos_i32,
                base_s,
                kv_arena=runner.kv_arena,
                layer_swa_base=runner.swa_arena_base[stage.arena_swa_layer_idx],
                rope_dim=64,
                eps=runner.norm_eps,
            )

    def _run_draft_forward_and_markov(self, b: int) -> None:
        runner = self.runner
        assert runner.mtp_moe_executor is not None
        assert runner.dspark_final_norm_weight is not None
        assert runner.dspark_markov_embed_bf16 is not None
        assert runner.dspark_markov_head_bf16_t is not None
        k = self.num_draft_tokens
        rows = b * k

        toks_i64 = self.draft_tokens_gpu[:rows].to(torch.int64).clamp(
            min=0, max=runner.vocab_size - 1
        )
        emb = F.embedding(toks_i64, runner.embed_weight)
        runner.h_stream_buf[0][:rows].copy_(emb.unsqueeze(1).expand(rows, 4, runner.hidden_size))
        runner.pre_mix_buf[0][:rows].zero_()
        runner.pre_mix_buf[0][:rows, 0] = 1.0

        # Build `[b, 128]` base SWA context slots for `last_ctx_pos - 127 .. last_ctx_pos`
        last_p = self.draft_last_ctx_pos_gpu[:b]
        win_p = last_p[:, None] - 127 + self._w_offs_128[None, :]
        valid_win = win_p >= 0
        safe_wp = win_p.clamp(min=0)
        b_arange = self._arange_b_i64[:b, None]
        phys_p = self.draft_swa_bt_gpu[b_arange, (safe_wp // 128).to(torch.int64)]
        valid_ctx = valid_win & (phys_p > 0)
        base_ctx_slots = phys_p * 128 + (safe_wp % 128)

        pos_i32 = self.draft_positions_gpu[:rows]
        topk_w = self._draft_topk_width
        h_cur = runner.h_stream_buf[0][:rows]
        x_norm = runner.normed_buf[:rows]
        num_mtp = len(runner.mtp_layers)

        for stage_idx, stage in enumerate(runner.mtp_layers):
            pm_cur = runner.pre_mix_buf[0][:rows]
            pm_nxt = runner.pre_mix_buf[1][:rows]

            attn_pre = runner.tmp_pre_buf[:rows]
            attn_post = runner.tmp_post_buf[:rows]
            attn_comb = runner.tmp_comb_buf[:rows]
            mhc_mixes_sinkhorn_sm120(
                h_cur,
                stage.hc_attn_fn_bf16,
                stage.hc_attn_scale_f32,
                stage.hc_attn_base_f32,
                pre_out=attn_pre,
                post_out=attn_post,
                comb_out=attn_comb,
                raw_proj_buf=runner.mhc_proj_buf[:rows],
                inv_rms_buf=runner.mhc_inv_rms_buf[:rows],
                mul_buf=runner.mhc_mul_buf,
                sqr_buf=runner.mhc_sqr_buf,
                norm_eps=runner.norm_eps,
                hc_eps=runner.hc_eps,
                sinkhorn_iters=runner.hc_sinkhorn_iters,
            )
            if stage_idx == 0:
                mhc_pre_rmsnorm_sm120(
                    h_cur, pm_cur, stage.attn_norm_weight, out=x_norm, norm_eps=runner.norm_eps
                )

            wqa_kv_out = runner.wq_a_kv_buf[:rows]
            mxfp8_linear(x_norm, stage.wq_a_kv, out=wqa_kv_out)
            qr = runner.qr_buf[:rows]
            rmsnorm_bf16_sm120(
                wqa_kv_out[:, : runner.q_lora_rank], stage.q_norm_weight, eps=runner.norm_eps, out=qr
            )

            scratch_base = runner.dspark_scratch_arena_base[stage_idx]
            scratch_slots = (
                scratch_base
                + b_arange * 8
                + self._k_offs[None, :].to(torch.int64)
            ).reshape(-1)
            dkv = runner.kv_buf[:rows]
            rmsnorm_bf16_sm120(
                wqa_kv_out[:, runner.q_lora_rank :], stage.kv_norm_weight, eps=runner.norm_eps, out=dkv
            )
            apply_rope_inplace_sm120(
                dkv.unsqueeze(1), runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=False
            )
            runner.kv_arena.index_copy_(0, scratch_slots, dkv)

            q_flat = runner.q_buf[:rows].view(rows, -1)
            mxfp8_linear(qr, stage.wq_b, out=q_flat)
            q = q_flat.view(rows, runner.local_heads, runner.head_dim)
            apply_rope_inplace_sm120(q, runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=False)

            topk_view = self.draft_topk_buf[:rows]
            topk_3d = topk_view.view(b, k, topk_w)
            ctx_slots = torch.where(
                valid_ctx,
                runner.swa_arena_base[stage.arena_swa_layer_idx] + base_ctx_slots,
                -1,
            )
            topk_3d[:, :, :128] = ctx_slots[:, None, :].expand(b, k, 128)
            draft_s2d = (
                scratch_base
                + b_arange.to(torch.int32) * 8
                + self._k_offs[None, :]
            )
            topk_3d[:, :, 128 : 128 + k] = draft_s2d[:, None, :].expand(b, k, k)
            if 128 + k < topk_w:
                topk_3d[:, :, 128 + k :] = -1

            attn_o = runner.attn_out_buf[:rows]
            sparse_attn_sm120_forward(
                q,
                runner.kv_arena,
                stage.attn_sink_f32,
                topk_view,
                out=attn_o,
                partial_acc=runner.attn_partial_acc,
                partial_m=runner.attn_partial_m,
                partial_l=runner.attn_partial_l,
                sm_scale=runner.sm_scale,
                use_splitk=(rows <= 64 and not runner.runtime_config.dsv41_stable_prefill),
            )

            apply_rope_inplace_sm120(
                attn_o, runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=True
            )
            o_lora = runner.o_lora_buf[:rows]
            if runner.o_local_groups == 1:
                mxfp8_linear(attn_o.view(rows, 4096), stage.wo_a_groups[0], out=o_lora)
            else:
                attn_g = attn_o.view(rows, runner.o_local_groups, 4096)
                for g_i, wo_a_w in enumerate(stage.wo_a_groups):
                    glo = g_i * runner.o_lora_rank
                    mxfp8_linear(
                        attn_g[:, g_i, :].contiguous(),
                        wo_a_w,
                        out=o_lora[:, glo : glo + runner.o_lora_rank],
                    )

            attn_local = runner.sub_local_buf[:rows]
            mxfp8_linear(o_lora, stage.wo_b, out=attn_local)
            runner._all_reduce_mhc_bf16(
                attn_local,
                h_cur,
                attn_post,
                attn_comb,
                attn_pre,
                stage.ffn_norm_weight,
                out=x_norm,
            )

            # --- MTP FFN / MoE Sub-Block (`128` experts, `top_k=3`) ---
            ffn_post = runner.tmp_post_buf[:rows]
            ffn_comb = runner.tmp_comb_buf[:rows]
            mhc_mixes_sinkhorn_sm120(
                h_cur,
                stage.hc_ffn_fn_bf16,
                stage.hc_ffn_scale_f32,
                stage.hc_ffn_base_f32,
                pre_out=pm_nxt,
                post_out=ffn_post,
                comb_out=ffn_comb,
                raw_proj_buf=runner.mhc_proj_buf[:rows],
                inv_rms_buf=runner.mhc_inv_rms_buf[:rows],
                mul_buf=runner.mhc_mul_buf,
                sqr_buf=runner.mhc_sqr_buf,
                norm_eps=runner.norm_eps,
                hc_eps=runner.hc_eps,
                sinkhorn_iters=runner.hc_sinkhorn_iters,
            )

            sh_w13 = runner.shared_w13_buf[:rows]
            mxfp8_linear(x_norm, stage.shared_w13, out=sh_w13)
            sh_inter = runner.shared_inter_buf[:rows]
            swiglu_limit_from_fused_w13_sm120(sh_w13, out=sh_inter, swiglu_limit=runner.swiglu_limit)
            shared_out = runner.shared_out_buf[:rows]
            mxfp8_linear(sh_inter, stage.shared_w2, out=shared_out)

            tw, ti = dsv41_router_topk_sm120(
                x_norm,
                stage.gate_weight_bf16,
                stage.gate_bias_f32,
                top_k=stage.top_k,
                route_scale=runner.routed_scaling_factor,
                out_weights=self.mtp_topk_weights_buf[:rows],
                out_indices=self.mtp_topk_ids_buf[:rows],
                logits_buf=self.mtp_router_logits_buf,
            )
            routed_out = runner.moe_routed_buf[:rows]
            runner.mtp_moe_executor.run(x_norm, stage.moe_weights, tw, ti, routed_out)

            moe_local = runner.sub_local_buf[:rows]
            torch.add(shared_out, routed_out, out=moe_local)
            next_norm_w = (
                runner.mtp_layers[stage_idx + 1].attn_norm_weight
                if stage_idx + 1 < num_mtp
                else runner.dspark_final_norm_weight
            )
            runner._all_reduce_mhc_bf16(
                moe_local,
                h_cur,
                ffn_post,
                ffn_comb,
                pm_nxt,
                next_norm_w,
                out=x_norm,
            )

        # Final DSpark stream collapse + norm already materialized in `x_norm` when `num_mtp > 0`
        head_hidden = x_norm
        if num_mtp == 0:
            mhc_pre_rmsnorm_sm120(
                h_cur,
                runner.pre_mix_buf[0][:rows],
                runner.dspark_final_norm_weight,
                out=head_hidden,
                norm_eps=runner.norm_eps,
            )
        base_bf16 = self.base_logits_bf16_buf[:rows]
        torch.matmul(head_hidden, runner.head_weight_bf16.t(), out=base_bf16)
        base_bf16_3d = base_bf16.view(b, k, self.vpr)

        step_bf16 = self.step_logits_bf16_buf[:b]
        m_vec_bf16 = self.markov_vec_bf16_buf[:b]
        w2_bf16_t = runner.dspark_markov_head_bf16_t
        local_vals = runner.local_top2_vals_buf[:b]
        local_ids = runner.local_top2_ids_buf[:b]
        prev_tok = self.draft_tokens_gpu[0:rows:k].to(torch.int64).clamp(
            min=0, max=runner.vocab_size - 1
        )
        for s_idx in range(k):
            torch.index_select(runner.dspark_markov_embed_bf16, 0, prev_tok, out=m_vec_bf16)
            torch.addmm(base_bf16_3d[:, s_idx, :], m_vec_bf16, w2_bf16_t, out=step_bf16)
            runner.argmax_channel.gather_top2_from_logits(
                step_bf16,
                local_top2_vals_buf=local_vals,
                local_top2_ids_buf=local_ids,
                out_tokens=self.draft_out_tokens_gpu[s_idx, :b],
                out_logprob_bits=self.draft_out_logprobs_gpu[s_idx, :b],
                vocab_per_rank=self.vpr,
                all_ranks=True,
            )
            prev_tok = self.draft_out_tokens_gpu[s_idx, :b, 0].to(torch.int64).clamp(
                min=0, max=runner.vocab_size - 1
            )

    @torch.inference_mode()
    def capture_graphs(self, graph_pool: Any, capture_stream: torch.cuda.Stream) -> None:
        if self.runner.runtime_config.disable_draft_graphs:
            return
        runner = self.runner
        k = self.num_draft_tokens
        for b in self.draft_buckets:
            rows = b * k
            self.draft_tokens_gpu[:rows].fill_(self.noise_token_id)
            self.draft_tokens_gpu[0:rows:k].zero_()
            self.draft_positions_gpu[:rows].copy_(
                torch.arange(rows, dtype=torch.int32, device=runner.device) % k + 1
            )
            self.draft_last_ctx_pos_gpu[:b].zero_()
            self.draft_swa_bt_gpu[:b].zero_()

            capture_stream.wait_stream(torch.cuda.current_stream(runner.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_draft_forward_and_markov(b)
            capture_stream.synchronize()
            dist.barrier(group=runner.exchange_group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_draft_forward_and_markov(b)
            capture_stream.synchronize()
            dist.barrier(group=runner.exchange_group)
            self.draft_graphs[b] = g

        if runner.runtime_config.enable_fused_spec_graph:
            width = k + 1
            for v_bucket, raw_mx in runner.verify_graph_main_x.items():
                if raw_mx is None or v_bucket not in self.draft_buckets:
                    continue
                v_rows = v_bucket * width
                if (
                    v_rows > self.ctx_swa_slots_gpu.shape[0]
                    or v_bucket > self.spec_seq_meta_gpu.shape[0]
                ):
                    continue
                runner.token_ids_gpu[:v_rows].zero_()
                runner.positions_gpu[:v_rows].copy_(
                    torch.arange(v_rows, dtype=torch.int32, device=runner.device) % width
                )
                runner.swa_write_slots_gpu[:v_rows].zero_()
                runner.out_tokens_gpu[:v_rows].zero_()
                runner.swa_bt_gpu[:v_bucket].zero_()
                self.spec_seq_meta_gpu[:v_bucket].zero_()

                def _run_post_verify(vb: int = v_bucket, mx: torch.Tensor = raw_mx) -> None:
                    vr = vb * width
                    dr = vb * k
                    self.draft_swa_bt_gpu[:vb].copy_(runner.swa_bt_gpu[:vb])
                    dspark_verify_prep_sm120(
                        runner.out_tokens_gpu[:vr],
                        runner.token_ids_gpu[:vr],
                        runner.positions_gpu[:vr],
                        runner.swa_write_slots_gpu[:vr],
                        self.spec_seq_meta_gpu[:vb],
                        out_acc_lens=self.spec_acc_lens_gpu[:vb],
                        ctx_swa_slots=self.ctx_swa_slots_gpu[:vr],
                        draft_tokens=self.draft_tokens_gpu[:dr],
                        draft_positions=self.draft_positions_gpu[:dr],
                        draft_last_ctx_pos=self.draft_last_ctx_pos_gpu[:vb],
                        b=vb,
                        width=width,
                        k=k,
                        noise_token_id=self.noise_token_id,
                    )
                    self.store_context_kv_graphed(vr, mx)
                    self._run_draft_forward_and_markov(vb)

                capture_stream.wait_stream(torch.cuda.current_stream(runner.device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        _run_post_verify()
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)

                fg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fg, pool=graph_pool, stream=capture_stream):
                    _run_post_verify()
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)
                self.post_verify_draft_graphs[v_bucket] = fg

    def close(self) -> None:
        self.draft_graphs.clear()
        self.post_verify_draft_graphs.clear()

    def _draft_batch(
        self,
        sequences: list[VerifiedSequence],
        *,
        positions_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> dict[int, list[int]]:
        n = len(sequences)
        if n == 0:
            return {}
        runner = self.runner
        k = self.num_draft_tokens
        max_ctx = min(runner.max_model_len, page_table_np.shape[1] * 128)
        sequences = [
            seq
            for seq in sequences
            if int(positions_np[seq.rows[len(seq.accepted_tokens) - 1]]) + 1 < max_ctx
        ]
        n = len(sequences)
        if n == 0:
            return {}

        req_slots = np.array([seq.req_slot for seq in sequences], dtype=np.intp)
        anchors = np.array([seq.accepted_tokens[-1] for seq in sequences], dtype=np.int32)
        last_ctx_pos = np.array(
            [int(positions_np[seq.rows[len(seq.accepted_tokens) - 1]]) for seq in sequences],
            dtype=np.int64,
        )
        pos_next = last_ctx_pos + 1

        bucket = (
            select_decode_bucket(n, self.draft_buckets[-1])
            if self.draft_buckets and n <= self.draft_buckets[-1]
            else 0
        )
        use_graph = bucket in self.draft_graphs
        eff_b = bucket if use_graph else n
        rows = eff_b * k
        actual_rows = n * k

        active_mla_pt = (page_table_np[req_slots, :] + 1).astype(np.int32)
        if runner._swa_pool is not None:
            swa_pt = runner._swa_pool.map_active_windows(
                active_mla_pt, last_ctx_pos, last_ctx_pos
            )
        else:
            swa_pt = active_mla_pt

        swa_bt_np = self.draft_swa_bt_cpu[:eff_b].numpy()
        swa_bt_np[:n] = swa_pt
        if eff_b > n:
            swa_bt_np[n:eff_b] = 0

        lcp_np = self.draft_last_ctx_pos_cpu[:eff_b].numpy()
        lcp_np[:n] = last_ctx_pos.astype(np.int32)
        if eff_b > n:
            lcp_np[n:eff_b] = -1

        tok_np = self.draft_tokens_cpu[:rows].numpy()
        tok_np[:rows] = self.noise_token_id
        tok_np[0:actual_rows:k] = anchors
        if eff_b > n:
            tok_np[actual_rows:rows:k] = 0

        q_pos_2d = np.minimum(
            pos_next[:, None] + np.arange(k, dtype=np.int64)[None, :], max_ctx - 1
        ).astype(np.int32)
        pos_cpu_np = self.draft_positions_cpu[:rows].numpy()
        pos_cpu_np[:actual_rows] = q_pos_2d.reshape(-1)
        if eff_b > n:
            pos_cpu_np[actual_rows:rows] = 1

        self.draft_swa_bt_gpu[:eff_b].copy_(self.draft_swa_bt_cpu[:eff_b], non_blocking=True)
        self.draft_last_ctx_pos_gpu[:eff_b].copy_(
            self.draft_last_ctx_pos_cpu[:eff_b], non_blocking=True
        )
        self.draft_tokens_gpu[:rows].copy_(self.draft_tokens_cpu[:rows], non_blocking=True)
        self.draft_positions_gpu[:rows].copy_(self.draft_positions_cpu[:rows], non_blocking=True)

        if use_graph:
            self.draft_graphs[eff_b].replay()
        else:
            self._run_draft_forward_and_markov(eff_b)

        if not runner.is_result_rank:
            return {}
        self.draft_out_tokens_cpu[:, :n].copy_(
            self.draft_out_tokens_gpu[:, :n, 0], non_blocking=True
        )
        done_ev = runner.draft_copy_done_event
        done_ev.record()
        done_ev.synchronize()
        mat = self._draft_out_tokens_np[:, :n]
        out_map: dict[int, list[int]] = {}
        for i in range(n):
            lim = min(k, max_ctx - int(pos_next[i]))
            out_map[sequences[i].req_slot] = [int(mat[s, i]) for s in range(lim)]
        return out_map

    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        main_x_out: torch.Tensor | None,
        positions_np: np.ndarray,
        req_slot_ids_np: np.ndarray,
        query_start_loc_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> dict[int, list[int]]:
        if main_x_out is None:
            raise RuntimeError("DSpark target forward returned no main_x context tensor")

        by_seq = {seq.batch_index: seq for seq in verified}
        ctx_row_parts: list[np.ndarray] = []
        ctx_slot_parts: list[np.ndarray] = []
        for seq_idx in range(len(query_start_loc_np) - 1):
            begin = int(query_start_loc_np[seq_idx])
            end = int(query_start_loc_np[seq_idx + 1])
            if end <= begin:
                continue
            seq = by_seq.get(seq_idx)
            if seq is None or len(seq.rows) == 1:
                rows_arr = np.arange(begin, end, dtype=np.intp)
                req_slot = int(req_slot_ids_np[begin]) if seq is None else seq.req_slot
            else:
                acc_cnt = len(seq.accepted_tokens)
                rows_arr = np.asarray(seq.rows[:acc_cnt], dtype=np.intp)
                req_slot = seq.req_slot
            if rows_arr.size > 0:
                ctx_row_parts.append(rows_arr)
                ctx_slot_parts.append(np.full(rows_arr.size, req_slot, dtype=np.intp))

        if ctx_row_parts:
            self.store_context_kv(
                main_x_out,
                ctx_rows_np=np.concatenate(ctx_row_parts),
                ctx_slots_np=np.concatenate(ctx_slot_parts),
                positions_np=positions_np,
                page_table_np=page_table_np,
            )

        return self._draft_batch(
            verified,
            positions_np=positions_np,
            page_table_np=page_table_np,
        )
