# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native 3-layer DSpark (`mtp.0..2` + `markov_head`) drafter for Ascend 910C DeepSeek-V4.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from xengine_worker.ascend_config import (
    build_mega_moe_active_mask_slice,
    select_dspark_draft_bucket,
)
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.shm_bridge import DECODE_GRAPH_BUCKETS
from xengine_worker.spec_decode import VerifiedSequence

if TYPE_CHECKING:
    from xengine_worker.models.deepseek_v41_ascend import DeepSeekV41AscendStepRunner


DEVICE_DRAFT_SENTINEL: int = -2


class DeepSeekV41AscendDSparkDrafter:
    """Native 3-layer DSpark MTP + Markov head drafter (`K <= 7`, NPUGraph-captured on Ascend 910C)."""

    def __init__(self, runner: DeepSeekV41AscendStepRunner) -> None:
        self.runner = runner
        self.num_draft_tokens: int = runner.num_spec_tokens
        self.high_batch_threshold: int = runner.spec_high_batch_threshold
        self.high_batch_draft_tokens: int = (
            runner.spec_high_batch_tokens
            if (
                runner.spec_high_batch_threshold > 0
                and 0 < runner.spec_high_batch_tokens < self.num_draft_tokens
            )
            else 0
        )
        self.noise_token_id: int = runner.dspark_noise_token_id
        self.vpr: int = runner.vocab_per_rank
        k = self.num_draft_tokens

        max_draft_rows = min(256, runner.max_step_tokens)
        draft_candidates = sorted({*DECODE_GRAPH_BUCKETS, 5, 6, 12, 24})
        self.draft_buckets: list[int] = [
            b for b in draft_candidates if b <= runner.max_graph_bucket and b * k <= max_draft_rows
        ]
        if not self.draft_buckets:
            self.draft_buckets = [1]
        max_b = max(self.draft_buckets[-1], runner.max_seqs)
        max_rows = max(max_b * k, k)
        dev = runner.device

        self.draft_tokens_cpu = [
            torch.full((max_rows,), self.noise_token_id, dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self.draft_tokens_npu = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, device=dev
        )
        self.draft_positions_cpu = [
            torch.zeros(max_rows, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self.draft_positions_npu = torch.zeros(max_rows, dtype=torch.int32, device=dev)
        self.draft_last_ctx_pos_cpu = [
            torch.zeros(max_b, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self.draft_last_ctx_pos_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.draft_swa_bt_cpu = [
            torch.zeros((max_b, runner.bt_width), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self.draft_swa_bt_npu = torch.zeros((max_b, runner.bt_width), dtype=torch.int32, device=dev)

        ctx_cap = runner._local_max_r
        self.ctx_positions_cpu = torch.zeros(ctx_cap, dtype=torch.int32, pin_memory=True)
        self.ctx_positions_npu = torch.zeros(ctx_cap, dtype=torch.int32, device=dev)
        self.ctx_swa_slots_cpu = torch.zeros(ctx_cap, dtype=torch.int64, pin_memory=True)
        self.ctx_swa_slots_npu = torch.zeros(ctx_cap, dtype=torch.int64, device=dev)
        self.ctx_rows_cpu = torch.zeros(ctx_cap, dtype=torch.int64, pin_memory=True)
        self.ctx_rows_npu = torch.zeros(ctx_cap, dtype=torch.int64, device=dev)

        self.markov_vec_bf16_buf = torch.zeros(
            (max_b, runner.dspark_markov_rank), dtype=torch.bfloat16, device=dev
        )
        self.base_logits_bf16_buf = torch.zeros(
            (max_rows, self.vpr), dtype=torch.bfloat16, device=dev
        )
        self.base_kb_bf16_buf = torch.zeros((k, max_b, self.vpr), dtype=torch.bfloat16, device=dev)
        self.step_logits_bf16_buf = torch.zeros((max_b, self.vpr), dtype=torch.bfloat16, device=dev)
        self.draft_out_tokens_npu = torch.zeros((k, max_b), dtype=torch.int32, device=dev)
        self.draft_out_tokens_cpu = torch.zeros((k, max_b), dtype=torch.int32, pin_memory=True)
        self._draft_out_tokens_np = self.draft_out_tokens_cpu.numpy()
        # DP gathered draft token staging (`[dp_size * k * max_b]` flat int32)
        dp_sz = runner.dp_size
        self.dp_draft_local_flat_npu = (
            torch.zeros(k * max_b, dtype=torch.int32, device=dev) if runner.use_dp_attn else None
        )
        self.dp_draft_all_flat_npu = (
            torch.zeros(dp_sz * k * max_b, dtype=torch.int32, device=dev)
            if runner.use_dp_attn
            else None
        )
        self.dp_draft_all_flat_cpu = (
            torch.zeros(dp_sz * k * max_b, dtype=torch.int32, pin_memory=True)
            if runner.use_dp_attn
            else None
        )
        self._dp_draft_all_flat_np = (
            self.dp_draft_all_flat_cpu.numpy() if self.dp_draft_all_flat_cpu is not None else None
        )

        self._w_offs_128 = torch.arange(128, dtype=torch.int32, device=dev)
        self._k_offs = torch.arange(k, dtype=torch.int32, device=dev)
        self._b_arange_i64 = torch.arange(max_b, dtype=torch.int64, device=dev)
        self.draft_topk_buf = torch.full((max_rows, 128 + k), -1, dtype=torch.int32, device=dev)
        self.draft_done_event = torch.npu.Event(enable_timing=False)
        self.draft_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.draft_graphs_high_batch: dict[int, torch.npu.NPUGraph] = {}
        # Device-resident per-slot draft table + host mirror for zero-sync async draft overlap
        self.slot_draft_tokens_npu = torch.zeros(
            (runner.max_seqs, k), dtype=torch.int32, device=dev
        )
        self._slot_draft_tokens_cpu = np.zeros((runner.max_seqs, k), dtype=np.int32)
        self._scatter_slots_cpu = [
            torch.zeros(max_b, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._scatter_slots_npu = torch.zeros(max_b, dtype=torch.int64, device=dev)
        self._draft_parity: int = 0
        self._draft_d2h_pending: tuple[bool, int, int, list[list[int]]] | None = None
        d_mm_max = int(runner._dspark_mega_moe_max_tok_per_die)
        self._draft_active_mask_npu: torch.Tensor | None = (
            torch.ones((d_mm_max,), dtype=torch.int8, device=dev)
            if runner._dspark_mega_moe_sym_buf is not None and d_mm_max > 0
            else None
        )
        self._draft_active_mask_cpu: list[torch.Tensor] | None = (
            [torch.ones((d_mm_max,), dtype=torch.int8, pin_memory=True) for _ in range(2)]
            if self._draft_active_mask_npu is not None
            else None
        )
        self._last_draft_mask_key: tuple[int, int | None] | None = None

    def _stage_draft_active_mask(
        self, *, pad_rows: int, parity: int, active_rows: int | None = None
    ) -> None:
        """Async H2D stage `[m_chunk]` `DT_INT8` active mask for 3-layer DSpark `MegaMoE`."""
        if self._draft_active_mask_npu is None or self._draft_active_mask_cpu is None:
            return
        runner = self.runner
        m_chunk = (pad_rows + runner.tp_size - 1) // runner.tp_size
        if m_chunk <= 0 or m_chunk > runner._dspark_mega_moe_max_tok_per_die:
            return
        key = (pad_rows, active_rows)
        if self._last_draft_mask_key == key:
            return
        self._last_draft_mask_key = key
        mask_np = build_mega_moe_active_mask_slice(
            pad_rows, runner.tp_size, runner.tp_rank, active_rows=active_rows
        )
        h2d = self._draft_active_mask_cpu[parity][:m_chunk]
        h2d.copy_(torch.from_numpy(mask_np))
        self._draft_active_mask_npu[:m_chunk].copy_(h2d, non_blocking=True)

    def materialize_pending_d2h(self) -> None:
        """Materialize already-landed async draft D2H tokens into `_slot_draft_tokens_cpu`."""
        pending = self._draft_d2h_pending
        if pending is None:
            return
        self._draft_d2h_pending = None
        use_dp, eff_b, k_used, slots_by_dp = pending
        if use_dp:
            assert self._dp_draft_all_flat_np is not None
            flat_n = k_used * eff_b
            for d, d_slots in enumerate(slots_by_dp):
                if d_slots:
                    mat_d = self._dp_draft_all_flat_np[d * flat_n : (d + 1) * flat_n].reshape(
                        k_used, eff_b
                    )
                    self._slot_draft_tokens_cpu[d_slots, :k_used] = mat_d[:, : len(d_slots)].T
        elif slots_by_dp and slots_by_dp[0]:
            s0 = slots_by_dp[0]
            mat = self._draft_out_tokens_np[:k_used, : len(s0)]
            self._slot_draft_tokens_cpu[s0, :k_used] = mat.T

    def resolve_host_tokens(
        self, tok_np: np.ndarray, slot_np: np.ndarray, q_start_np: np.ndarray
    ) -> np.ndarray:
        """Replace `DEVICE_DRAFT_SENTINEL` (`-2`) entries in `tok_np` with host-mirrored drafts."""
        if not np.any(tok_np == DEVICE_DRAFT_SENTINEL):
            return tok_np
        out = tok_np.copy()
        num_seqs = len(q_start_np) - 1
        for seq_idx in range(num_seqs):
            sb = int(q_start_np[seq_idx])
            se = int(q_start_np[seq_idx + 1])
            for r in range(sb + 1, se):
                if out[r] == DEVICE_DRAFT_SENTINEL:
                    out[r] = int(self._slot_draft_tokens_cpu[int(slot_np[r]), r - sb - 1])
        if np.any(out == DEVICE_DRAFT_SENTINEL):
            raise RuntimeError(
                "unresolved DEVICE_DRAFT_SENTINEL (-2) remained after host draft resolution"
            )
        return out

    def resolve_device_tokens(
        self,
        token_ids_npu: torch.Tensor,
        row_comp_slots_npu: torch.Tensor,
        row_rel_pos_npu: torch.Tensor,
    ) -> None:
        """Resolve `DEVICE_DRAFT_SENTINEL` (`-2`) tokens directly on NPU (zero host sync).

        `row_comp_slots_npu` encodes `req_slot + 1` for active rows and `0` for padding
        rows, guaranteeing padding rows are never resolved to slot 0.
        """
        valid_slot = row_comp_slots_npu > 0
        row_slots = (row_comp_slots_npu - 1).clamp(min=0, max=self.runner.max_seqs - 1)
        draft_col = (row_rel_pos_npu - 1).clamp(min=0, max=self.num_draft_tokens - 1)
        dev_drafts = self.slot_draft_tokens_npu[row_slots, draft_col]
        is_dev = (token_ids_npu == DEVICE_DRAFT_SENTINEL) & (row_rel_pos_npu >= 1) & valid_slot
        token_ids_npu.copy_(torch.where(is_dev, dev_drafts, token_ids_npu))

    @torch.inference_mode()
    def store_context_kv(
        self,
        main_x: torch.Tensor,
        *,
        ctx_rows_np: np.ndarray,
        ctx_slots_np: np.ndarray,
        positions_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> None:
        """Project target `main_x` into the 3 MTP SWA KV layers at accepted context slots."""
        runner = self.runner
        n_ctx = int(ctx_rows_np.size)
        if n_ctx <= 0:
            return
        pos_sel = positions_np[ctx_rows_np].astype(np.int64, copy=False)
        c_hi = np.clip(pos_sel // 128, 0, runner.bt_width - 1)
        mla_vb = (page_table_np[ctx_slots_np, c_hi] + 1).astype(np.int32)
        phys_vb = (
            runner.swa_pool.lookup(mla_vb) if runner.swa_pool is not None else mla_vb
        ).astype(np.int64)
        base_slots = np.where(phys_vb > 0, phys_vb * 128 + (pos_sel % 128), 0).astype(np.int64)

        np.copyto(self.ctx_positions_cpu[:n_ctx].numpy(), pos_sel.astype(np.int32))
        np.copyto(self.ctx_swa_slots_cpu[:n_ctx].numpy(), base_slots)
        self.ctx_positions_npu[:n_ctx].copy_(self.ctx_positions_cpu[:n_ctx], non_blocking=True)
        self.ctx_swa_slots_npu[:n_ctx].copy_(self.ctx_swa_slots_cpu[:n_ctx], non_blocking=True)

        if n_ctx == main_x.shape[0] and bool(np.array_equal(ctx_rows_np, np.arange(n_ctx))):
            mx = main_x
        else:
            np.copyto(self.ctx_rows_cpu[:n_ctx].numpy(), ctx_rows_np.astype(np.int64))
            self.ctx_rows_npu[:n_ctx].copy_(self.ctx_rows_cpu[:n_ctx], non_blocking=True)
            mx = main_x.index_select(0, self.ctx_rows_npu[:n_ctx])

        pos_i32 = self.ctx_positions_npu[:n_ctx]
        base_s = self.ctx_swa_slots_npu[:n_ctx]
        kv_2d = runner.kv_arena.view(-1, runner.head_dim)
        ext_ctx_kv = (
            ascend_ops.get_ascend_ops_extension() if runner.ascend_cfg.enable_ascendc_ops else None
        )
        can_triton_ctx_kv = (
            ext_ctx_kv is None
            and n_ctx >= 1
            and runner.head_dim in (128, 256, 512)
            and runner.rope_dim == 64
        )
        if can_triton_ctx_kv:
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_kv_norm_rope_scatter,
                triton_mtp3_kv_norm_rope_scatter,
            )

            can_triton_ctx_kv = is_triton_mhc_available()
        kv3_ctx: torch.Tensor | None = None
        if runner.mtp_wkv_fused_mxfp8 is not None and runner.mtp_wkv_fused_mxfp8_sf is not None:
            kv3_ctx = ascend_ops.dense_mxfp8_gemm(
                mx, runner.mtp_wkv_fused_mxfp8, runner.mtp_wkv_fused_mxfp8_sf
            )
        elif (
            runner.mtp_wkv_fused_bf16 is not None
            and runner._mtp_kv3_buf is not None
            and n_ctx <= int(runner._mtp_kv3_buf.shape[0])
        ):
            kv3_ctx = runner._mtp_kv3_buf[:n_ctx]
            ascend_ops.dense_bf16_gemm(mx, runner.mtp_wkv_fused_bf16, out=kv3_ctx)
        if kv3_ctx is not None:
            kv3 = kv3_ctx
            if (
                can_triton_ctx_kv
                and len(runner.mtp_layers) == 3
                and kv3.dtype == torch.bfloat16
                and kv3.is_contiguous()
            ):
                triton_mtp3_kv_norm_rope_scatter(
                    kv3[:n_ctx],
                    runner.mtp_layers[0].kv_norm_weight,
                    runner.mtp_layers[1].kv_norm_weight,
                    runner.mtp_layers[2].kv_norm_weight,
                    runner.swa_cos_sin_npu,
                    pos_i32,
                    base_s,
                    runner.kv_arena,
                    base0=runner.swa_arena_base[runner.mtp_layers[0].arena_swa_layer_idx],
                    base1=runner.swa_arena_base[runner.mtp_layers[1].arena_swa_layer_idx],
                    base2=runner.swa_arena_base[runner.mtp_layers[2].arena_swa_layer_idx],
                    norm_eps=runner.norm_eps,
                    arena_scale=runner.kv_arena_scale,
                )
                return
            for stg_i, stage in enumerate(runner.mtp_layers):
                kv = runner.kv_buf[:n_ctx]
                kv.copy_(kv3[:, stg_i * runner.head_dim : (stg_i + 1) * runner.head_dim])
                layer_base = runner.swa_arena_base[stage.arena_swa_layer_idx]
                if can_triton_ctx_kv and kv.dtype == torch.bfloat16 and kv.is_contiguous():
                    triton_kv_norm_rope_scatter(
                        kv,
                        stage.kv_norm_weight,
                        runner.swa_cos_sin_npu,
                        pos_i32,
                        base_s,
                        runner.kv_arena,
                        arena_base=layer_base,
                        norm_eps=runner.norm_eps,
                        arena_scale=runner.kv_arena_scale,
                    )
                else:
                    ascend_ops.rmsnorm_bf16(kv, stage.kv_norm_weight, eps=runner.norm_eps, out=kv)
                    ascend_ops.apply_rope_inplace(
                        kv.unsqueeze(1),
                        runner.swa_cos_sin_npu,
                        pos_i32,
                        rope_dim=runner.rope_dim,
                        inverse=False,
                    )
                    ctx_slots_i64 = (layer_base + base_s).to(torch.int64)
                    if runner.kv_arena_scale is not None:
                        ascend_ops.quant_scatter_fp8_kv_rows(
                            kv, ctx_slots_i64, runner.kv_arena, runner.kv_arena_scale
                        )
                    else:
                        kv_2d.index_copy_(0, ctx_slots_i64, kv)
            return
        for stage in runner.mtp_layers:
            kv = runner.kv_buf[:n_ctx]
            if stage.wkv_bf16.shape[0] == runner.hidden_size:
                ascend_ops.dense_bf16_gemm(mx, stage.wkv_bf16, out=kv)
            else:
                ascend_ops.dense_bf16_gemm(mx, stage.wkv_bf16.t(), out=kv)
            layer_base = runner.swa_arena_base[stage.arena_swa_layer_idx]
            if can_triton_ctx_kv and kv.dtype == torch.bfloat16 and kv.is_contiguous():
                triton_kv_norm_rope_scatter(
                    kv,
                    stage.kv_norm_weight,
                    runner.swa_cos_sin_npu,
                    pos_i32,
                    base_s,
                    runner.kv_arena,
                    arena_base=layer_base,
                    norm_eps=runner.norm_eps,
                    arena_scale=runner.kv_arena_scale,
                )
            else:
                ascend_ops.rmsnorm_bf16(kv, stage.kv_norm_weight, eps=runner.norm_eps, out=kv)
                ascend_ops.apply_rope_inplace(
                    kv.unsqueeze(1),
                    runner.swa_cos_sin_npu,
                    pos_i32,
                    rope_dim=runner.rope_dim,
                    inverse=False,
                )
                ctx_slots_i64 = (layer_base + base_s).to(torch.int64)
                if runner.kv_arena_scale is not None:
                    ascend_ops.quant_scatter_fp8_kv_rows(
                        kv, ctx_slots_i64, runner.kv_arena, runner.kv_arena_scale
                    )
                else:
                    kv_2d.index_copy_(0, ctx_slots_i64, kv)

    def _run_draft_forward_and_markov(self, b: int, k_override: int | None = None) -> None:
        runner = self.runner
        k = k_override if k_override is not None else self.num_draft_tokens
        k_offs = self._k_offs[:k]
        rows = b * k

        toks_i64 = (
            self.draft_tokens_npu[:rows].to(torch.int64).clamp(min=0, max=runner.vocab_size - 1)
        )
        tp_sz = runner.tp_size
        m_chunk = (rows + tp_sz - 1) // tp_sz
        rows_pad = m_chunk * tp_sz
        tok_beg = runner.tp_rank * m_chunk
        tok_end = tok_beg + m_chunk
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes
        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        use_sp8_ep8 = (
            runner._ep8_sp_moe_enabled
            and is_triton_mhc_available()
            and rows >= runner.ascend_cfg.ep8_sp_moe_min_rows
            and runner._mm_x_pad_buf is not None
            and runner._mm_out_ag_buf is not None
            and runner._ep8_sp_packed_dp2_buf is not None
            and rows_pad <= int(runner._mm_out_ag_buf.shape[0])
            and bool(runner.mtp_layers)
            and runner.mtp_layers[0].shared_w13_sp_bf16 is not None
            and runner.mtp_layers[0].shared_w2_sp_bf16 is not None
            and runner.mtp_layers[0].experts_w13_mxfp4_nz is not None
            and runner.mtp_layers[0].experts_w2_mxfp4_nz is not None
            and (
                m_chunk
                * runner.dp_size
                * mxfp8_router_packed_bytes(runner.hidden_size, runner.mtp_layers[0].top_k)
                <= int(runner._ep8_sp_packed_dp2_buf.numel())
            )
            and runner._moe_dp_packed_loc_buf is not None
            and runner._moe_dp_packed_all_buf is not None
            and runner._moe_pre_x_fp8_buf is not None
            and runner._moe_pre_x_sf_buf is not None
            and runner._moe_pre_topk_ids_buf is not None
            and runner._moe_pre_topk_w_buf is not None
            and (
                m_chunk * runner.world_size * runner.mtp_layers[0].top_k
                <= int(runner._moe_pre_topk_ids_buf.numel())
            )
        )
        use_sp8 = use_sp8_ep8 or (
            (runner._mega_moe_enabled or runner._cube_moe_enabled)
            and runner._mega_moe_op is not None
            and runner._dspark_mega_moe_sym_buf is not None
            and runner._mm_x_pad_buf is not None
            and runner._mm_out_ag_buf is not None
            and m_chunk <= runner._dspark_mega_moe_max_tok_per_die
            and bool(runner.mtp_layers)
            and runner.mtp_layers[0].mega_moe_w13_list is not None
            and (
                runner.mtp_layers[0].shared_w13_bf16.numel() > 0
                or runner.mtp_layers[0].shared_w13_i8 is not None
            )
        )
        sp_active_mask_i8: torch.Tensor | None = None
        if use_sp8:
            if self._draft_active_mask_npu is not None:
                sp_active_mask_i8 = self._draft_active_mask_npu[:m_chunk]
            elif rows < rows_pad:
                if tok_beg >= rows:
                    sp_active_mask_i8 = torch.zeros(m_chunk, dtype=torch.int8, device=runner.device)
                elif tok_end > rows:
                    sp_active_mask_i8 = (
                        torch.arange(m_chunk, dtype=torch.int32, device=runner.device)
                        < (rows - tok_beg)
                    ).to(torch.int8)
                else:
                    sp_active_mask_i8 = torch.ones(m_chunk, dtype=torch.int8, device=runner.device)

        # Build `[b, 128]` base SWA context slots for `last_ctx_pos - 127 .. last_ctx_pos`
        last_p = self.draft_last_ctx_pos_npu[:b]
        win_p = last_p[:, None] - 127 + self._w_offs_128[None, :]
        valid_win = win_p >= 0
        safe_wp = win_p.clamp(min=0)
        phys_p = self.draft_swa_bt_npu[:b].gather(1, (safe_wp // 128).to(torch.int64))
        valid_ctx = valid_win & (phys_p > 0)
        base_ctx_slots = (phys_p * 128 + (safe_wp % 128)).to(torch.int32)

        pos_i32 = self.draft_positions_npu[:rows]
        use_ascendc = runner.ascend_cfg.enable_ascendc_ops
        attn_backend = runner._sparse_attn_backend
        moe_backend = runner.ascend_cfg.moe_backend
        kv_2d = runner.kv_arena.view(-1, runner.head_dim)
        zero_i32 = torch.zeros((), dtype=torch.int32, device=runner.device)
        has_aux_stream = (
            runner._aux_stream is not None
            and runner._aux_ev_start is not None
            and runner._aux_ev_done is not None
        )
        # Schedule Attention Sinkhorn strictly between tp_comm.all_gather_bf16 and
        # tp_comm.reduce_scatter_bf16 so it never contends with 40-AIV HCCS P2P.
        can_aux_overlap_attn = has_aux_stream
        # FFN Sinkhorn + Shared Experts overlap strictly with MegaMoE (non-P2P) and sync before P2P.
        can_aux_overlap_ffn = has_aux_stream
        use_seq_shared = (
            k > 1 and runner.device.type == "npu" and attn_backend in ("auto", "eager_bf16")
        )
        if use_seq_shared:
            valid_draft = torch.ones((b, k), dtype=torch.bool, device=runner.device)
            seq_all_valid_3d = (
                torch.cat((valid_ctx, valid_draft), dim=-1)[:, None, :]
                .expand(b, k, 128 + k)
                .contiguous()
            )
            has_any_c = seq_all_valid_3d.any(dim=-1)
            mask_b = ~seq_all_valid_3d
            mask_b[:, :, 0] = mask_b[:, :, 0] & has_any_c
            attn_mask_c = mask_b.unsqueeze(1)
        else:
            seq_all_valid_3d = None
            has_any_c = None
            attn_mask_c = None

        if use_sp8:
            assert (
                runner._mm_x_pad_buf is not None
                and runner._mm_out_ag_buf is not None
                and (
                    use_sp8_ep8
                    or (
                        runner._mega_moe_op is not None
                        and runner._dspark_mega_moe_sym_buf is not None
                    )
                )
            )
            if tok_end <= rows:
                toks_sp = toks_i64[tok_beg:tok_end]
            elif tok_beg >= rows:
                toks_sp = torch.zeros(m_chunk, dtype=torch.int64, device=runner.device)
            else:
                toks_sp = F.pad(toks_i64[tok_beg:rows], (0, tok_end - rows))
            emb_sp = F.embedding(toks_sp, runner.dspark_embed_weight)
            h_sp = runner.h_stream_buf[0][:m_chunk]
            h_sp.copy_(emb_sp.unsqueeze(1).expand(m_chunk, runner.hc_mult, runner.hidden_size))
            h_mid_sp = runner.h_stream_buf[1][:m_chunk]
            pm_sp = runner.pre_mix_buf[0][:m_chunk]
            pm_sp.zero_()
            pm_sp[:, 0] = 1.0
            pm_nxt_sp = runner.pre_mix_buf[1][:m_chunk]
            attn_pre_sp = runner.tmp_pre_buf[:m_chunk]
            attn_post_sp = runner.tmp_post_buf[:m_chunk]
            attn_comb_sp = runner.tmp_comb_buf[:m_chunk]
            mhc_rstd_sp = runner.tmp_mhc_rstd_buf[:m_chunk]
            mhc_proj_sp = runner.tmp_mhc_proj_buf[:m_chunk]
            x_norm_sp = runner.normed_buf[:m_chunk]
            stage0 = runner.mtp_layers[0]
            ascend_ops.mhc_pre_rmsnorm(
                h_sp,
                pm_sp,
                stage0.attn_norm_weight,
                normed_out=x_norm_sp,
                norm_eps=runner.norm_eps,
                rstd_out=mhc_rstd_sp,
            )
            ag_out = runner._mm_out_ag_buf[:rows_pad]
            runner.tp_comm.all_gather_bf16(x_norm_sp, output=ag_out)
            x_norm = ag_out[:rows]
            if can_aux_overlap_attn:
                assert (
                    runner._aux_stream is not None
                    and runner._aux_ev_start is not None
                    and runner._aux_ev_done is not None
                )
                cur_s = torch.npu.current_stream(runner.device)
                runner._aux_ev_start.record(cur_s)
                with torch.npu.stream(runner._aux_stream):
                    runner._aux_stream.wait_event(runner._aux_ev_start)
                    ascend_ops.mhc_mixes_sinkhorn(
                        h_sp,
                        stage0.hc_attn_fn_f32,
                        stage0.hc_attn_scale_f32,
                        stage0.hc_attn_base_f32,
                        pre_out=attn_pre_sp,
                        post_out=attn_post_sp,
                        comb_out=attn_comb_sp,
                        norm_eps=runner.norm_eps,
                        hc_eps=runner.hc_eps,
                        sinkhorn_iters=runner.hc_sinkhorn_iters,
                        rstd_in=mhc_rstd_sp,
                        proj_out=mhc_proj_sp,
                        hc_fn_kn_nd=stage0.hc_attn_fn_kn_nd,
                        aiv_max_rows=runner._aux_mhc_aiv_max_rows,
                        allow_split=runner._aux_mhc_allow_split,
                    )
                    runner._aux_ev_done.record(runner._aux_stream)
            else:
                ascend_ops.mhc_mixes_sinkhorn(
                    h_sp,
                    stage0.hc_attn_fn_f32,
                    stage0.hc_attn_scale_f32,
                    stage0.hc_attn_base_f32,
                    pre_out=attn_pre_sp,
                    post_out=attn_post_sp,
                    comb_out=attn_comb_sp,
                    norm_eps=runner.norm_eps,
                    hc_eps=runner.hc_eps,
                    sinkhorn_iters=runner.hc_sinkhorn_iters,
                    rstd_in=mhc_rstd_sp,
                    proj_out=mhc_proj_sp,
                    hc_fn_kn_nd=stage0.hc_attn_fn_kn_nd,
                )
        else:
            emb = F.embedding(toks_i64, runner.dspark_embed_weight)
            h = runner.h_stream_buf[0][:rows]
            h.copy_(emb.unsqueeze(1).expand(rows, runner.hc_mult, runner.hidden_size))
            pre_mix = runner.pre_mix_buf[0][:rows]
            pre_mix.zero_()
            pre_mix[:, 0] = 1.0

        cur_idx = 0
        n_mtp = len(runner.mtp_layers)
        ext_attn = ascend_ops.get_ascend_ops_extension() if use_ascendc else None
        next_stage_qx: torch.Tensor | None = None
        next_stage_sx: torch.Tensor | None = None
        head_qx: torch.Tensor | None = None
        head_sx: torch.Tensor | None = None
        head_hidden: torch.Tensor | None = None
        ctx_rel_i32 = (
            torch.where(
                valid_ctx,
                base_ctx_slots,
                torch.full((), -1, dtype=torch.int32, device=runner.device),
            )
            if use_seq_shared
            else None
        )
        scratch_rel = (self._b_arange_i64[:b, None] * 8 + k_offs[None, :].to(torch.int64)).reshape(
            -1
        )
        for stage_idx, stage in enumerate(runner.mtp_layers):
            if not use_sp8:
                h_cur = runner.h_stream_buf[cur_idx][:rows]
                h_nxt = runner.h_stream_buf[1 - cur_idx][:rows]
                pm_cur = runner.pre_mix_buf[cur_idx][:rows]
                pm_nxt = runner.pre_mix_buf[1 - cur_idx][:rows]

                attn_pre = runner.tmp_pre_buf[:rows]
                attn_post = runner.tmp_post_buf[:rows]
                attn_comb = runner.tmp_comb_buf[:rows]
                mhc_rstd = runner.tmp_mhc_rstd_buf[:rows]
                mhc_proj = runner.tmp_mhc_proj_buf[:rows]
                x_norm = runner.normed_buf[:rows]
                ascend_ops.mhc_pre_rmsnorm(
                    h_cur,
                    pm_cur,
                    stage.attn_norm_weight,
                    normed_out=x_norm,
                    norm_eps=runner.norm_eps,
                    rstd_out=mhc_rstd,
                )
                if can_aux_overlap_attn:
                    assert (
                        runner._aux_stream is not None
                        and runner._aux_ev_start is not None
                        and runner._aux_ev_done is not None
                    )
                    cur_s = torch.npu.current_stream(runner.device)
                    runner._aux_ev_start.record(cur_s)
                    with torch.npu.stream(runner._aux_stream):
                        runner._aux_stream.wait_event(runner._aux_ev_start)
                        ascend_ops.mhc_mixes_sinkhorn(
                            h_cur,
                            stage.hc_attn_fn_f32,
                            stage.hc_attn_scale_f32,
                            stage.hc_attn_base_f32,
                            pre_out=attn_pre,
                            post_out=attn_post,
                            comb_out=attn_comb,
                            norm_eps=runner.norm_eps,
                            hc_eps=runner.hc_eps,
                            sinkhorn_iters=runner.hc_sinkhorn_iters,
                            rstd_in=mhc_rstd,
                            proj_out=mhc_proj,
                            hc_fn_kn_nd=stage.hc_attn_fn_kn_nd,
                            aiv_max_rows=runner._aux_mhc_aiv_max_rows,
                            allow_split=runner._aux_mhc_allow_split,
                        )
                        runner._aux_ev_done.record(runner._aux_stream)
                else:
                    ascend_ops.mhc_mixes_sinkhorn(
                        h_cur,
                        stage.hc_attn_fn_f32,
                        stage.hc_attn_scale_f32,
                        stage.hc_attn_base_f32,
                        pre_out=attn_pre,
                        post_out=attn_post,
                        comb_out=attn_comb,
                        norm_eps=runner.norm_eps,
                        hc_eps=runner.hc_eps,
                        sinkhorn_iters=runner.hc_sinkhorn_iters,
                        rstd_in=mhc_rstd,
                        proj_out=mhc_proj,
                        hc_fn_kn_nd=stage.hc_attn_fn_kn_nd,
                    )

            scratch_base = runner.dspark_scratch_arena_base[stage_idx]
            qr = runner.qr_buf[:rows]
            dkv = runner.kv_buf[:rows]
            use_wq_b_i8 = stage.wq_b_i8 is not None and stage.wq_b_i8_scale is not None
            qr_i8 = runner._qr_i8_buf[:rows]
            qr_sc = runner._qr_sc_buf[:rows]
            fused_qkv_done = False
            fused_qr_quant_done = False
            qkv_in: torch.Tensor | None = None
            if stage.wq_kv_i8 is not None and stage.wq_kv_i8_scale is not None:
                if next_stage_qx is not None and next_stage_sx is not None:
                    qkv_qx_m, qkv_sx_m = next_stage_qx, next_stage_sx
                else:
                    qkv_qx_m, qkv_sx_m = ascend_ops.dense_dynamic_quant_i8(x_norm)
                qkv_in = ascend_ops.dense_w8a8_gemm(
                    qkv_qx_m,
                    stage.wq_kv_i8,
                    stage.wq_kv_i8_scale,
                    qkv_sx_m,
                )
            elif stage.wq_kv_mxfp8 is not None and stage.wq_kv_mxfp8_sf is not None:
                qkv_in = ascend_ops.dense_mxfp8_gemm(
                    x_norm, stage.wq_kv_mxfp8, stage.wq_kv_mxfp8_sf
                )
            elif stage.wq_kv_t_bf16 is not None:
                qkv_in = runner.qkv_in_buf[:rows]
                ascend_ops.dense_bf16_gemm(x_norm, stage.wq_kv_t_bf16, out=qkv_in)
            next_stage_qx = None
            next_stage_sx = None
            if qkv_in is not None:
                if ext_attn is not None and runner.kv_arena.dtype == torch.bfloat16:
                    want_qr_q = use_wq_b_i8 and ext_attn.has_qkv_norm_rope_scatter_v2()
                    ext_attn.qkv_norm_rope_scatter(
                        qkv_in,
                        stage.q_norm_weight,
                        stage.kv_norm_weight,
                        runner.swa_cos_sin_npu,
                        pos_i32,
                        scratch_rel,
                        None if want_qr_q else qr,
                        runner.kv_arena,
                        q_dim=runner.q_lora_rank,
                        kv_dim=runner.head_dim,
                        layer_swa_base=scratch_base,
                        eps=runner.norm_eps,
                        qr_i8=qr_i8 if want_qr_q else None,
                        qr_sc=qr_sc if want_qr_q else None,
                    )
                    fused_qkv_done = True
                    fused_qr_quant_done = want_qr_q
                elif (
                    runner.q_lora_rank > 0
                    and (runner.q_lora_rank % 256) == 0
                    and rows >= 1
                    and runner.head_dim in (128, 256, 512)
                    and runner.rope_dim == 64
                    and qkv_in.is_contiguous()
                    and qr.is_contiguous()
                    and qkv_in.dtype == torch.bfloat16
                    and qr.dtype == torch.bfloat16
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_qkv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        triton_qkv_norm_rope_scatter(
                            qkv_in,
                            stage.q_norm_weight,
                            stage.kv_norm_weight,
                            runner.swa_cos_sin_npu,
                            pos_i32,
                            scratch_rel,
                            qr,
                            runner.kv_arena,
                            layer_swa_base=scratch_base,
                            norm_eps=runner.norm_eps,
                            kv_arena_scale=runner.kv_arena_scale,
                        )
                        fused_qkv_done = True
                    else:
                        ascend_ops.rmsnorm_bf16(
                            qkv_in[:, : runner.q_lora_rank],
                            stage.q_norm_weight,
                            eps=runner.norm_eps,
                            out=qr,
                        )
                        ascend_ops.rmsnorm_bf16(
                            qkv_in[:, runner.q_lora_rank :],
                            stage.kv_norm_weight,
                            eps=runner.norm_eps,
                            out=dkv,
                        )
                else:
                    ascend_ops.rmsnorm_bf16(
                        qkv_in[:, : runner.q_lora_rank],
                        stage.q_norm_weight,
                        eps=runner.norm_eps,
                        out=qr,
                    )
                    ascend_ops.rmsnorm_bf16(
                        qkv_in[:, runner.q_lora_rank :],
                        stage.kv_norm_weight,
                        eps=runner.norm_eps,
                        out=dkv,
                    )
            else:
                torch.matmul(x_norm, stage.wq_a_bf16.t(), out=qr)
                ascend_ops.rmsnorm_bf16(qr, stage.q_norm_weight, eps=runner.norm_eps, out=qr)
                if stage.wkv_bf16.shape[0] == runner.hidden_size:
                    torch.mm(x_norm, stage.wkv_bf16, out=dkv)
                else:
                    torch.matmul(x_norm, stage.wkv_bf16.t(), out=dkv)
                ascend_ops.rmsnorm_bf16(dkv, stage.kv_norm_weight, eps=runner.norm_eps, out=dkv)

            if use_wq_b_i8 and stage.wq_b_i8 is not None and stage.wq_b_i8_scale is not None:
                if not fused_qr_quant_done:
                    qr_i8_in, qr_sc_in = ascend_ops.dense_dynamic_quant_i8(qr)
                else:
                    qr_i8_in, qr_sc_in = qr_i8, qr_sc
                q_out = ascend_ops.dense_w8a8_gemm(
                    qr_i8_in,
                    stage.wq_b_i8,
                    stage.wq_b_i8_scale,
                    qr_sc_in,
                )
                q = q_out.view(rows, runner.local_heads, runner.head_dim)
            elif stage.wq_b_mxfp8 is not None and stage.wq_b_mxfp8_sf is not None:
                q_flat = ascend_ops.dense_mxfp8_gemm(qr, stage.wq_b_mxfp8, stage.wq_b_mxfp8_sf)
                q = q_flat.view(rows, runner.local_heads, runner.head_dim)
            else:
                q_flat = runner.q_buf[:rows].view(rows, -1)
                if stage.wq_b_bf16.shape[0] == runner.q_lora_rank:
                    ascend_ops.dense_bf16_gemm(qr, stage.wq_b_bf16, out=q_flat)
                else:
                    ascend_ops.dense_bf16_gemm(qr, stage.wq_b_bf16.t(), out=q_flat)
                q = q_flat.view(rows, runner.local_heads, runner.head_dim)
            use_mix_d_pre = (
                use_ascendc
                and runner.rope_dim == 64
                and use_seq_shared
                and seq_all_valid_3d is not None
                and runner._mix_mla_enabled
                and runner._mla_mix_ws_buf is not None
                and ctx_rel_i32 is not None
                and runner.local_heads <= 16
                and int(seq_all_valid_3d.shape[2]) <= 640
                and ext_attn is not None
                and ext_attn.has_mix_seq_shared_mla_v2()
            )
            if not use_mix_d_pre:
                ascend_ops.apply_rope_inplace(
                    q, runner.swa_cos_sin_npu, pos_i32, rope_dim=runner.rope_dim, inverse=False
                )
            if not fused_qkv_done:
                ascend_ops.apply_rope_inplace(
                    dkv.unsqueeze(1),
                    runner.swa_cos_sin_npu,
                    pos_i32,
                    rope_dim=runner.rope_dim,
                    inverse=False,
                )
                draft_slots_i64 = scratch_base + scratch_rel
                if runner.kv_arena_scale is not None:
                    ascend_ops.quant_scatter_fp8_kv_rows(
                        dkv, draft_slots_i64, runner.kv_arena, runner.kv_arena_scale
                    )
                else:
                    kv_2d.index_copy_(0, draft_slots_i64, dkv)

            attn_o = runner.attn_out_buf[:rows]
            use_wo_a_i8 = stage.wo_a_i8_groups is not None
            attn_o_i8 = runner._attn_o_i8_buf[:, :rows, :] if use_wo_a_i8 else None
            attn_o_sc = runner._attn_o_sc_buf[:, :rows] if use_wo_a_i8 else None
            draft_s2d = (
                scratch_base + self._b_arange_i64[:b, None].to(torch.int32) * 8 + k_offs[None, :]
            )
            if use_seq_shared and seq_all_valid_3d is not None:
                stage_swa_base = runner.swa_arena_base[stage.arena_swa_layer_idx]
                use_mix_d = (
                    runner._mix_mla_enabled
                    and runner._mla_mix_ws_buf is not None
                    and ctx_rel_i32 is not None
                    and runner.local_heads <= 16
                    and int(seq_all_valid_3d.shape[2]) <= 640
                )
                if use_mix_d:
                    kv_seq_d = None
                    seq_all_slots = None
                elif (
                    ext_attn is not None
                    and runner.kv_arena.dtype == torch.bfloat16
                    and ext_attn.has_swa_mla_kv_gather()
                    and ctx_rel_i32 is not None
                    and runner._mla_gather_kv_buf is not None
                ):
                    kv_seq_d = ext_attn.swa_mla_kv_gather(
                        runner.kv_arena,
                        ctx_rel_i32,
                        draft_s2d,
                        runner._mla_gather_kv_buf,
                        layer_swa_base=stage_swa_base,
                        copy_mla=1,
                    )
                    seq_all_slots = None
                else:
                    triton_kv_d = False
                    if (
                        ctx_rel_i32 is not None
                        and runner._mla_gather_kv_buf is not None
                        and int(ctx_rel_i32.shape[0]) >= 1
                        and int(runner.kv_arena.shape[-1]) == 512
                        and (
                            runner.kv_arena.dtype == torch.bfloat16
                            or (runner._kv_fp8_enabled and runner.kv_arena_scale is not None)
                        )
                        and runner._mla_gather_kv_buf.dtype == torch.bfloat16
                        and runner.kv_arena.storage_offset() == 0
                        and runner._mla_gather_kv_buf.storage_offset() == 0
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            is_triton_mhc_available,
                            triton_swa_mla_kv_gather,
                        )

                        if is_triton_mhc_available():
                            kv_seq_d = triton_swa_mla_kv_gather(
                                runner.kv_arena,
                                ctx_rel_i32,
                                draft_s2d,
                                runner._mla_gather_kv_buf,
                                layer_swa_base=stage_swa_base,
                                copy_mla=1,
                                kv_arena_scale=runner.kv_arena_scale,
                            )
                            seq_all_slots = None
                            triton_kv_d = True
                    if not triton_kv_d:
                        kv_seq_d = None
                        ctx_slots_safe = torch.where(
                            valid_ctx,
                            stage_swa_base + base_ctx_slots,
                            zero_i32,
                        )
                        seq_all_slots = torch.cat((ctx_slots_safe, draft_s2d), dim=-1)
                _, inv_done = ascend_ops.sparse_mla_seq_shared_npu(
                    q,
                    runner.kv_arena,
                    stage.attn_sink_f32,
                    seq_all_slots,
                    seq_all_valid_3d,
                    out=attn_o,
                    sm_scale=runner.sm_scale,
                    kv_gather_buf=runner._mla_gather_kv_buf,
                    cos_sin=runner.swa_cos_sin_npu,
                    positions_i32=pos_i32,
                    attn_mask_pre=attn_mask_c,
                    has_any_pre=has_any_c,
                    kv_seq_pre=kv_seq_d,
                    out_i8=attn_o_i8,
                    out_sc=attn_o_sc,
                    heads_per_group=8,
                    mix_ws_buf=runner._mla_mix_ws_buf if use_mix_d else None,
                    swa_rel_i32=ctx_rel_i32 if use_mix_d else None,
                    mla_slots_i32=draft_s2d if use_mix_d else None,
                    layer_swa_base=stage_swa_base,
                    use_mix_mla=use_mix_d,
                    fuse_q_rope=use_mix_d_pre,
                    kv_arena_scale=runner.kv_arena_scale,
                )
            else:
                topk_view = self.draft_topk_buf[:rows, : 128 + k].contiguous()
                topk_3d = topk_view.view(b, k, 128 + k)
                ctx_slots = torch.where(
                    valid_ctx,
                    runner.swa_arena_base[stage.arena_swa_layer_idx] + base_ctx_slots,
                    torch.full_like(base_ctx_slots, -1),
                )
                topk_3d[:, :, :128] = ctx_slots[:, None, :].expand(b, k, 128)
                topk_3d[:, :, 128 : 128 + k] = draft_s2d[:, None, :].expand(b, k, k)
                res_mla = ascend_ops.sparse_mla_forward(
                    q,
                    runner.kv_arena,
                    stage.attn_sink_f32,
                    topk_view,
                    out=attn_o,
                    sm_scale=runner.sm_scale,
                    part_o=runner.mla_part_o,
                    part_m=runner.mla_part_m,
                    part_l=runner.mla_part_l,
                    backend=attn_backend,
                    kv_gather_buf=runner._mla_gather_kv_buf,
                    cos_sin=runner.swa_cos_sin_npu,
                    positions_i32=pos_i32,
                    out_i8=attn_o_i8,
                    out_sc=attn_o_sc,
                    heads_per_group=8,
                    kv_arena_scale=runner.kv_arena_scale,
                )
                inv_done = isinstance(res_mla, tuple) and res_mla[1]
            if not inv_done:
                if (
                    use_wo_a_i8
                    and attn_o_i8 is not None
                    and attn_o_sc is not None
                    and ext_attn is not None
                    and ext_attn.has_inv_rope_quant()
                ):
                    ext_attn.inv_rope_quant(
                        attn_o,
                        runner.swa_cos_sin_npu,
                        pos_i32,
                        attn_o_i8,
                        attn_o_sc,
                        heads_per_group=8,
                    )
                else:
                    ascend_ops.apply_rope_inplace(
                        attn_o,
                        runner.swa_cos_sin_npu,
                        pos_i32,
                        rope_dim=runner.rope_dim,
                        inverse=True,
                    )
                    if use_wo_a_i8 and attn_o_i8 is not None and attn_o_sc is not None:
                        n_og_fb = attn_o_i8.shape[0]
                        heads_per_og_fb = runner.local_heads // n_og_fb
                        for g_i in range(n_og_fb):
                            o_g_fb = (
                                attn_o[
                                    :,
                                    g_i * heads_per_og_fb : (g_i + 1) * heads_per_og_fb,
                                    :,
                                ]
                                .reshape(rows, -1)
                                .contiguous()
                            )
                            qg_fb, sg_fb = ascend_ops.dense_dynamic_quant_i8(o_g_fb)
                            attn_o_i8[g_i].copy_(qg_fb)
                            attn_o_sc[g_i].copy_(sg_fb)
            o_lora = runner.o_lora_buf[:rows]
            if stage.wo_a_i8_groups is not None and attn_o_i8 is not None and attn_o_sc is not None:
                if len(stage.wo_a_i8_groups) == 1:
                    wg_i8, wg_sc = stage.wo_a_i8_groups[0]
                    o_lora = ascend_ops.dense_w8a8_gemm(
                        attn_o_i8[0],
                        wg_i8,
                        wg_sc,
                        attn_o_sc[0],
                    )
                else:
                    grp_outs_i8 = [
                        ascend_ops.dense_w8a8_gemm(
                            attn_o_i8[g_i],
                            wg_i8,
                            wg_sc,
                            attn_o_sc[g_i],
                        )
                        for g_i, (wg_i8, wg_sc) in enumerate(stage.wo_a_i8_groups)
                    ]
                    torch.cat(grp_outs_i8, dim=-1, out=o_lora)
            elif stage.wo_a_mxfp8_groups is not None:
                n_og = len(stage.wo_a_mxfp8_groups)
                if n_og == 1:
                    wg_mx, wg_sf = stage.wo_a_mxfp8_groups[0]
                    o_lora = ascend_ops.dense_mxfp8_gemm(attn_o.view(rows, -1), wg_mx, wg_sf)
                else:
                    heads_per_og = runner.local_heads // n_og
                    if runner._wo_a_grp_bufs is not None and len(runner._wo_a_grp_bufs) == n_og:
                        grp_outs = []
                        for g_i, (wg_mx, wg_sf) in enumerate(stage.wo_a_mxfp8_groups):
                            o_g = attn_o[
                                :, g_i * heads_per_og : (g_i + 1) * heads_per_og, :
                            ].reshape(rows, -1)
                            g_out = runner._wo_a_grp_bufs[g_i][:rows]
                            ascend_ops.dense_mxfp8_gemm(o_g, wg_mx, wg_sf, out=g_out)
                            grp_outs.append(g_out)
                        torch.cat(grp_outs, dim=-1, out=o_lora)
                    else:
                        for g_i, (wg_mx, wg_sf) in enumerate(stage.wo_a_mxfp8_groups):
                            o_g = attn_o[
                                :, g_i * heads_per_og : (g_i + 1) * heads_per_og, :
                            ].reshape(rows, -1)
                            ascend_ops.dense_mxfp8_gemm(
                                o_g,
                                wg_mx,
                                wg_sf,
                                out=o_lora[
                                    :,
                                    g_i * runner.o_lora_rank : (g_i + 1) * runner.o_lora_rank,
                                ],
                            )
            elif stage.wo_a_nz_groups is not None:
                n_og = len(stage.wo_a_nz_groups)
                heads_per_og = runner.local_heads // n_og
                if runner._wo_a_grp_bufs is not None and len(runner._wo_a_grp_bufs) == n_og:
                    grp_outs = []
                    for g_i, wg in enumerate(stage.wo_a_nz_groups):
                        o_g = attn_o[:, g_i * heads_per_og : (g_i + 1) * heads_per_og, :].reshape(
                            rows, -1
                        )
                        g_out = runner._wo_a_grp_bufs[g_i][:rows]
                        ascend_ops.dense_bf16_gemm(o_g, wg, out=g_out)
                        grp_outs.append(g_out)
                    torch.cat(grp_outs, dim=-1, out=o_lora)
                else:
                    for g_i, wg in enumerate(stage.wo_a_nz_groups):
                        o_g = attn_o[:, g_i * heads_per_og : (g_i + 1) * heads_per_og, :].reshape(
                            rows, -1
                        )
                        ascend_ops.dense_bf16_gemm(
                            o_g,
                            wg,
                            out=o_lora[
                                :, g_i * runner.o_lora_rank : (g_i + 1) * runner.o_lora_rank
                            ],
                        )
            elif stage.wo_a_bf16.dim() == 3:
                n_og = stage.wo_a_bf16.shape[0]
                o_grp = attn_o.view(rows, n_og, -1).transpose(0, 1)
                o_lora.copy_(
                    ascend_ops.dense_bf16_gemm(o_grp, stage.wo_a_bf16)
                    .transpose(0, 1)
                    .reshape(rows, -1)
                )
            else:
                o_flat = attn_o.view(rows, -1)
                if stage.wo_a_bf16.shape[0] == o_flat.shape[1]:
                    ascend_ops.dense_bf16_gemm(o_flat, stage.wo_a_bf16, out=o_lora)
                else:
                    ascend_ops.dense_bf16_gemm(o_flat, stage.wo_a_bf16.t(), out=o_lora)
            attn_local = runner.sub_local_buf[:rows]
            if stage.wo_b_mxfp8 is not None and stage.wo_b_mxfp8_sf is not None:
                attn_local = ascend_ops.dense_mxfp8_gemm(
                    o_lora, stage.wo_b_mxfp8, stage.wo_b_mxfp8_sf
                )
            elif stage.wo_b_bf16.shape[1] == runner.hidden_size:
                ascend_ops.dense_bf16_gemm(o_lora, stage.wo_b_bf16, out=attn_local)
            else:
                ascend_ops.dense_bf16_gemm(o_lora, stage.wo_b_bf16.t(), out=attn_local)

            if use_sp8:
                assert runner._mm_x_pad_buf is not None and runner._mm_out_ag_buf is not None
                if rows_pad > rows:
                    rs_in = runner._mm_x_pad_buf[:rows_pad]
                    rs_in[:rows].copy_(attn_local)
                    rs_in[rows:].zero_()
                else:
                    rs_in = attn_local
                if can_aux_overlap_attn:
                    assert runner._aux_ev_done is not None
                    torch.npu.current_stream(runner.device).wait_event(runner._aux_ev_done)
                attn_red_sp = runner.sub_red_buf[:m_chunk]
                runner.tp_comm.reduce_scatter_bf16(rs_in, output=attn_red_sp)
                ffn_post_sp = runner.tmp_post_buf[:m_chunk]
                ffn_comb_sp = runner.tmp_comb_buf[:m_chunk]
                use_fused_w8a8_m = (
                    not use_sp8_ep8
                    and stage.shared_w13_i8 is not None
                    and stage.shared_w13_i8_scale is not None
                    and stage.shared_w2_i8 is not None
                    and stage.shared_w2_i8_scale is not None
                )
                qx_sp = runner._ffn_qx_buf[:m_chunk] if use_fused_w8a8_m else None
                sx_sp = runner._ffn_sx_buf[:m_chunk] if use_fused_w8a8_m else None
                ascend_ops.mhc_post_pre_rmsnorm(
                    attn_red_sp,
                    h_sp,
                    attn_post_sp,
                    attn_comb_sp,
                    attn_pre_sp,
                    stage.ffn_norm_weight,
                    h_out=h_mid_sp,
                    normed_out=x_norm_sp,
                    norm_eps=runner.norm_eps,
                    use_ascendc=use_ascendc,
                    rstd_out=mhc_rstd_sp,
                    qx_out=qx_sp,
                    sx_out=sx_sp,
                )
                if use_sp8_ep8:
                    assert (
                        stage.shared_w13_sp_bf16 is not None and stage.shared_w2_sp_bf16 is not None
                    )
                    aux_ffn_d_sp = (
                        (
                            h_mid_sp,
                            stage.hc_ffn_fn_f32,
                            stage.hc_ffn_scale_f32,
                            stage.hc_ffn_base_f32,
                            pm_nxt_sp,
                            ffn_post_sp,
                            ffn_comb_sp,
                            mhc_rstd_sp,
                            mhc_proj_sp,
                            stage.hc_ffn_fn_kn_nd,
                        )
                        if can_aux_overlap_ffn
                        else None
                    )
                    if not can_aux_overlap_ffn:
                        ascend_ops.mhc_mixes_sinkhorn(
                            h_mid_sp,
                            stage.hc_ffn_fn_f32,
                            stage.hc_ffn_scale_f32,
                            stage.hc_ffn_base_f32,
                            pre_out=pm_nxt_sp,
                            post_out=ffn_post_sp,
                            comb_out=ffn_comb_sp,
                            norm_eps=runner.norm_eps,
                            hc_eps=runner.hc_eps,
                            sinkhorn_iters=runner.hc_sinkhorn_iters,
                            rstd_in=mhc_rstd_sp,
                            proj_out=mhc_proj_sp,
                            hc_fn_kn_nd=stage.hc_ffn_fn_kn_nd,
                        )
                    moe_slice, sh_sp = runner._run_sp8_ep8_moe_block(
                        x_norm_sp,
                        m_chunk=m_chunk,
                        moe_backend=moe_backend,
                        gate_weight_f32=stage.gate_weight_f32,
                        gate_bias_f32=stage.gate_bias_f32,
                        gate_bias_vl_f32=None,
                        shared_w13_sp_bf16=stage.shared_w13_sp_bf16,
                        shared_w2_sp_bf16=stage.shared_w2_sp_bf16,
                        experts_w13_mxfp4_nz=stage.experts_w13_mxfp4_nz,
                        experts_w13_mxfp4_sf=stage.experts_w13_mxfp4_sf,
                        experts_w2_mxfp4_nz=stage.experts_w2_mxfp4_nz,
                        experts_w2_mxfp4_sf=stage.experts_w2_mxfp4_sf,
                        top_k=stage.top_k,
                        expert_start_id=runner.dspark_expert_start_id,
                        expert_end_id=runner.dspark_expert_end_id,
                        sh_buf=runner.shared_out_buf,
                        aux_ffn_sinkhorn=aux_ffn_d_sp,
                        valid_sp_rows=max(0, min(rows, tok_end) - tok_beg),
                    )
                else:
                    assert (
                        runner._mega_moe_op is not None
                        and runner._dspark_mega_moe_sym_buf is not None
                        and stage.mega_moe_w13_list is not None
                        and stage.mega_moe_w2_list is not None
                        and stage.mega_moe_w13_sc_i64_list is not None
                        and stage.mega_moe_w2_sc_i64_list is not None
                    )
                    if can_aux_overlap_ffn:
                        assert (
                            runner._aux_stream is not None
                            and runner._aux_ev_start is not None
                            and runner._aux_ev_done is not None
                        )
                        cur_s = torch.npu.current_stream(runner.device)
                        runner._aux_ev_start.record(cur_s)
                        with torch.npu.stream(runner._aux_stream):
                            runner._aux_stream.wait_event(runner._aux_ev_start)
                            ascend_ops.mhc_mixes_sinkhorn(
                                h_mid_sp,
                                stage.hc_ffn_fn_f32,
                                stage.hc_ffn_scale_f32,
                                stage.hc_ffn_base_f32,
                                pre_out=pm_nxt_sp,
                                post_out=ffn_post_sp,
                                comb_out=ffn_comb_sp,
                                norm_eps=runner.norm_eps,
                                hc_eps=runner.hc_eps,
                                sinkhorn_iters=runner.hc_sinkhorn_iters,
                                rstd_in=mhc_rstd_sp,
                                proj_out=mhc_proj_sp,
                                hc_fn_kn_nd=stage.hc_ffn_fn_kn_nd,
                                aiv_max_rows=runner._aux_mhc_aiv_max_rows,
                                allow_split=runner._aux_mhc_allow_split,
                            )
                            runner._aux_ev_done.record(runner._aux_stream)
                    else:
                        ascend_ops.mhc_mixes_sinkhorn(
                            h_mid_sp,
                            stage.hc_ffn_fn_f32,
                            stage.hc_ffn_scale_f32,
                            stage.hc_ffn_base_f32,
                            pre_out=pm_nxt_sp,
                            post_out=ffn_post_sp,
                            comb_out=ffn_comb_sp,
                            norm_eps=runner.norm_eps,
                            hc_eps=runner.hc_eps,
                            sinkhorn_iters=runner.hc_sinkhorn_iters,
                            rstd_in=mhc_rstd_sp,
                            proj_out=mhc_proj_sp,
                            hc_fn_kn_nd=stage.hc_ffn_fn_kn_nd,
                        )
                    sh_sp = runner.shared_out_buf[:m_chunk]
                    valid_sp_rows = max(0, min(m_chunk, rows - tok_beg))
                    router_done_m = False
                    if (
                        use_fused_w8a8_m
                        and ext_attn is not None
                        and ext_attn.has_swiglu_quant_router_topk()
                        and qx_sp is not None
                        and sx_sp is not None
                        and stage.shared_w2_i8 is not None
                        and stage.shared_w2_i8_scale is not None
                    ):
                        qa_sh = runner._sh_qa_buf[:m_chunk]
                        sa_sh = runner._sh_sa_buf[:m_chunk]
                        topk_w_s = runner._dspark_sh_topk_w_buf[:m_chunk]
                        topk_ids_s = runner._dspark_sh_topk_ids_buf[:m_chunk]
                        assert (
                            stage.shared_w13_i8 is not None
                            and stage.shared_w13_i8_scale is not None
                        )
                        sh_gu = ascend_ops.dense_w8a8_gemm(
                            qx_sp,
                            stage.shared_w13_i8,
                            stage.shared_w13_i8_scale,
                            sx_sp,
                        )
                        r_logits = ascend_ops.dense_bf16_gemm(x_norm_sp, stage.gate_weight_f32)
                        ext_attn.swiglu_quant_router_topk(
                            sh_gu,
                            qa_sh,
                            sa_sh,
                            inter_dim=runner.moe_inter_size,
                            swiglu_limit=runner.swiglu_limit,
                            logits=r_logits,
                            bias=stage.gate_bias_f32,
                            topk_w=topk_w_s,
                            topk_ids=topk_ids_s,
                            logits_col_off=0,
                            num_experts=runner.dspark_n_experts,
                            top_k=stage.top_k,
                            valid_rows=valid_sp_rows,
                            route_scale=runner.routed_scaling_factor,
                        )
                        sh_sp = ascend_ops.dense_w8a8_gemm(
                            qa_sh,
                            stage.shared_w2_i8,
                            stage.shared_w2_i8_scale,
                            sa_sh,
                        )
                        router_done_m = True
                    elif stage.shared_w13_bf16.numel() > 0:
                        sh_gu = (
                            ascend_ops.dense_bf16_gemm(x_norm_sp, stage.shared_w13_bf16)
                            if stage.shared_w13_bf16.shape[0] == runner.hidden_size
                            else ascend_ops.dense_bf16_gemm(x_norm_sp, stage.shared_w13_bf16.t())
                        )
                        sh_act = ascend_ops.dsv41_swiglu_limited(
                            sh_gu, swiglu_limit=runner.swiglu_limit
                        )
                        if stage.shared_w2_bf16.shape[1] == runner.hidden_size:
                            ascend_ops.dense_bf16_gemm(sh_act, stage.shared_w2_bf16, out=sh_sp)
                        else:
                            ascend_ops.dense_bf16_gemm(sh_act, stage.shared_w2_bf16.t(), out=sh_sp)
                    else:
                        assert (
                            stage.shared_w13_i8 is not None
                            and stage.shared_w13_i8_scale is not None
                            and stage.shared_w2_i8 is not None
                            and stage.shared_w2_i8_scale is not None
                        )
                        qx_sh, sx_sh = ascend_ops.dense_dynamic_quant_i8(x_norm_sp)
                        sh_gu = ascend_ops.dense_w8a8_gemm(
                            qx_sh,
                            stage.shared_w13_i8,
                            stage.shared_w13_i8_scale,
                            sx_sh,
                        )
                        sh_act = ascend_ops.dsv41_swiglu_limited(
                            sh_gu, swiglu_limit=runner.swiglu_limit
                        )
                        qa_sh, sa_sh = ascend_ops.dense_dynamic_quant_i8(sh_act)
                        sh_sp = ascend_ops.dense_w8a8_gemm(
                            qa_sh,
                            stage.shared_w2_i8,
                            stage.shared_w2_i8_scale,
                            sa_sh,
                        )
                    if not router_done_m:
                        topk_w_s, topk_ids_s = ascend_ops.dsv41_router_topk(
                            x_norm_sp,
                            stage.gate_weight_f32,
                            stage.gate_bias_f32,
                            top_k=stage.top_k,
                            route_scale=runner.routed_scaling_factor,
                        )
                        if tok_beg >= rows:
                            topk_w_s = torch.zeros_like(topk_w_s)
                        elif tok_end > rows:
                            topk_w_s = topk_w_s.clone()
                            topk_w_s[rows - tok_beg :].zero_()
                    if can_aux_overlap_ffn:
                        assert runner._aux_ev_done is not None
                        torch.npu.current_stream(runner.device).wait_event(runner._aux_ev_done)
                    wt_mm = (
                        296
                        if runner._mega_mxfp4_enabled
                        else (None if stage.mega_moe_b13_list is not None else 258)
                    )
                    mm_active_mask = None if runner._mega_mxfp4_enabled else sp_active_mask_i8
                    moe_slice, _ = runner._mega_moe_op(
                        x_norm_sp,
                        topk_ids_s,
                        topk_w_s,
                        stage.mega_moe_w13_list,
                        stage.mega_moe_w2_list,
                        runner._dspark_mega_moe_sym_buf,
                        l1_weights_sf=stage.mega_moe_w13_sc_i64_list,
                        l2_weights_sf=stage.mega_moe_w2_sc_i64_list,
                        l1_bias=stage.mega_moe_b13_list,
                        l2_bias=stage.mega_moe_b2_list,
                        x_active_mask=mm_active_mask,
                        weight1_type=wt_mm,
                        weight2_type=wt_mm,
                        activation="swiglu",
                        activation_clamp=runner.swiglu_limit,
                    )
                if stage_idx + 1 < n_mtp:
                    nxt_stage = runner.mtp_layers[stage_idx + 1]
                    nxt_use_wq_kv_i8 = bool(
                        nxt_stage.wq_kv_i8 is not None
                        and nxt_stage.wq_kv_i8_scale is not None
                        and runner.tp_comm.has_p2p_qx_sx
                    )
                    ascend_ops.mhc_post_pre_rmsnorm(
                        moe_slice,
                        h_mid_sp,
                        ffn_post_sp,
                        ffn_comb_sp,
                        pm_nxt_sp,
                        nxt_stage.attn_norm_weight,
                        h_out=h_sp,
                        normed_out=None if nxt_use_wq_kv_i8 else x_norm_sp,
                        norm_eps=runner.norm_eps,
                        use_ascendc=use_ascendc,
                        rstd_out=mhc_rstd_sp,
                        qx_out=runner._ffn_qx_buf[:m_chunk] if nxt_use_wq_kv_i8 else None,
                        sx_out=runner._ffn_sx_buf[:m_chunk] if nxt_use_wq_kv_i8 else None,
                        sub2_out=sh_sp,
                    )
                    if nxt_use_wq_kv_i8:
                        qx_ag_m = runner._attn_qx_ag_buf[:rows_pad]
                        sx_ag_m = runner._attn_sx_ag_buf[:rows_pad]
                        runner.tp_comm.all_gather_qx_sx(
                            runner._ffn_qx_buf[:m_chunk],
                            runner._ffn_sx_buf[:m_chunk],
                            out_qx=qx_ag_m,
                            out_sx=sx_ag_m,
                        )
                        next_stage_qx = qx_ag_m[:rows]
                        next_stage_sx = sx_ag_m[:rows]
                    else:
                        ag_out = runner._mm_out_ag_buf[:rows_pad]
                        runner.tp_comm.all_gather_bf16(x_norm_sp, output=ag_out)
                        x_norm = ag_out[:rows]
                    if can_aux_overlap_attn:
                        assert (
                            runner._aux_stream is not None
                            and runner._aux_ev_start is not None
                            and runner._aux_ev_done is not None
                        )
                        cur_s = torch.npu.current_stream(runner.device)
                        runner._aux_ev_start.record(cur_s)
                        with torch.npu.stream(runner._aux_stream):
                            runner._aux_stream.wait_event(runner._aux_ev_start)
                            ascend_ops.mhc_mixes_sinkhorn(
                                h_sp,
                                nxt_stage.hc_attn_fn_f32,
                                nxt_stage.hc_attn_scale_f32,
                                nxt_stage.hc_attn_base_f32,
                                pre_out=attn_pre_sp,
                                post_out=attn_post_sp,
                                comb_out=attn_comb_sp,
                                norm_eps=runner.norm_eps,
                                hc_eps=runner.hc_eps,
                                sinkhorn_iters=runner.hc_sinkhorn_iters,
                                rstd_in=mhc_rstd_sp,
                                proj_out=mhc_proj_sp,
                                hc_fn_kn_nd=nxt_stage.hc_attn_fn_kn_nd,
                                aiv_max_rows=runner._aux_mhc_aiv_max_rows,
                                allow_split=runner._aux_mhc_allow_split,
                            )
                            runner._aux_ev_done.record(runner._aux_stream)
                    else:
                        ascend_ops.mhc_mixes_sinkhorn(
                            h_sp,
                            nxt_stage.hc_attn_fn_f32,
                            nxt_stage.hc_attn_scale_f32,
                            nxt_stage.hc_attn_base_f32,
                            pre_out=attn_pre_sp,
                            post_out=attn_post_sp,
                            comb_out=attn_comb_sp,
                            norm_eps=runner.norm_eps,
                            hc_eps=runner.hc_eps,
                            sinkhorn_iters=runner.hc_sinkhorn_iters,
                            rstd_in=mhc_rstd_sp,
                            proj_out=mhc_proj_sp,
                            hc_fn_kn_nd=nxt_stage.hc_attn_fn_kn_nd,
                        )
                else:
                    use_head_q = bool(
                        runner.dspark_lm_head_i8 is not None
                        and runner.dspark_lm_head_i8_scale is not None
                        and runner.tp_comm.has_p2p_qx_sx
                    )
                    ascend_ops.mhc_post_pre_rmsnorm(
                        moe_slice,
                        h_mid_sp,
                        ffn_post_sp,
                        ffn_comb_sp,
                        pm_nxt_sp,
                        runner.dspark_final_norm_weight,
                        h_out=h_sp,
                        normed_out=None if use_head_q else x_norm_sp,
                        norm_eps=runner.norm_eps,
                        use_ascendc=use_ascendc,
                        qx_out=runner._ffn_qx_buf[:m_chunk] if use_head_q else None,
                        sx_out=runner._ffn_sx_buf[:m_chunk] if use_head_q else None,
                        sub2_out=sh_sp,
                    )
                    if use_head_q:
                        qx_ag_h = runner._attn_qx_ag_buf[:rows_pad]
                        sx_ag_h = runner._attn_sx_ag_buf[:rows_pad]
                        runner.tp_comm.all_gather_qx_sx(
                            runner._ffn_qx_buf[:m_chunk],
                            runner._ffn_sx_buf[:m_chunk],
                            out_qx=qx_ag_h,
                            out_sx=sx_ag_h,
                        )
                        head_qx = qx_ag_h[:rows]
                        head_sx = sx_ag_h[:rows]
                    else:
                        ag_out = runner._mm_out_ag_buf[:rows_pad]
                        runner.tp_comm.all_gather_bf16(x_norm_sp, output=ag_out)
                        head_hidden = ag_out[:rows]
                continue

            if can_aux_overlap_attn:
                assert runner._aux_ev_done is not None
                torch.npu.current_stream(runner.device).wait_event(runner._aux_ev_done)
            attn_red = runner.sub_red_buf[:rows]
            runner.tp_comm.all_reduce_bf16(attn_local, output=attn_red)
            ffn_post = runner.tmp_post_buf[:rows]
            ffn_comb = runner.tmp_comb_buf[:rows]
            ascend_ops.mhc_post_pre_rmsnorm(
                attn_red,
                h_cur,
                attn_post,
                attn_comb,
                attn_pre,
                stage.ffn_norm_weight,
                h_out=h_nxt,
                normed_out=x_norm,
                norm_eps=runner.norm_eps,
                use_ascendc=use_ascendc,
                rstd_out=mhc_rstd,
            )
            defer_ffn_sinkhorn = bool(runner.use_dp_attn and can_aux_overlap_ffn)
            if not defer_ffn_sinkhorn:
                ascend_ops.mhc_mixes_sinkhorn(
                    h_nxt,
                    stage.hc_ffn_fn_f32,
                    stage.hc_ffn_scale_f32,
                    stage.hc_ffn_base_f32,
                    pre_out=pm_nxt,
                    post_out=ffn_post,
                    comb_out=ffn_comb,
                    norm_eps=runner.norm_eps,
                    hc_eps=runner.hc_eps,
                    sinkhorn_iters=runner.hc_sinkhorn_iters,
                    rstd_in=mhc_rstd,
                    proj_out=mhc_proj,
                    hc_fn_kn_nd=stage.hc_ffn_fn_kn_nd,
                )
            if runner.use_dp_attn:
                aux_ffn_args = (
                    (
                        h_nxt,
                        stage.hc_ffn_fn_f32,
                        stage.hc_ffn_scale_f32,
                        stage.hc_ffn_base_f32,
                        pm_nxt,
                        ffn_post,
                        ffn_comb,
                        mhc_rstd,
                        mhc_proj,
                        stage.hc_ffn_fn_kn_nd,
                    )
                    if defer_ffn_sinkhorn
                    else None
                )
                moe_red = runner._run_dp_ep_moe_block(
                    x_norm,
                    rows=rows,
                    moe_backend=moe_backend,
                    gate_weight_f32=stage.gate_weight_f32,
                    gate_bias_f32=stage.gate_bias_f32,
                    gate_bias_vl_f32=None,
                    shared_w13_bf16=stage.shared_w13_bf16,
                    shared_w2_bf16=stage.shared_w2_bf16,
                    experts_w13_bf16=stage.experts_w13_bf16,
                    experts_w2_bf16=stage.experts_w2_bf16,
                    experts_w13_packed=stage.experts_w13_packed,
                    experts_w13_scale=stage.experts_w13_scale,
                    experts_w2_packed=stage.experts_w2_packed,
                    experts_w2_scale=stage.experts_w2_scale,
                    experts_w13_i8=stage.experts_w13_i8,
                    experts_w13_i8_scale=stage.experts_w13_i8_scale,
                    experts_w13_i8_scale_f32=stage.experts_w13_i8_scale_f32,
                    experts_w13_i8_offset=stage.experts_w13_i8_offset,
                    experts_w2_i8=stage.experts_w2_i8,
                    experts_w2_i8_scale=stage.experts_w2_i8_scale,
                    experts_w2_i8_offset=stage.experts_w2_i8_offset,
                    experts_w13_mxfp4_nz=stage.experts_w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=stage.experts_w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=stage.experts_w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=stage.experts_w2_mxfp4_sf,
                    top_k=stage.top_k,
                    expert_start_id=runner.dspark_expert_start_id if runner.moe_ep_size > 1 else 0,
                    expert_end_id=runner.dspark_expert_end_id if runner.moe_ep_size > 1 else 0,
                    sh_buf=runner.sub_local_buf,
                    aux_ffn_sinkhorn=aux_ffn_args,
                )
            else:
                moe_local = runner.sub_local_buf[:rows]
                ascend_ops.dsv41_moe_forward(
                    x_norm,
                    gate_weight_f32=stage.gate_weight_f32,
                    gate_bias_f32=stage.gate_bias_f32,
                    shared_w13_bf16=stage.shared_w13_bf16,
                    shared_w2_bf16=stage.shared_w2_bf16,
                    experts_w13_bf16=stage.experts_w13_bf16,
                    experts_w2_bf16=stage.experts_w2_bf16,
                    experts_w13_packed=stage.experts_w13_packed,
                    experts_w13_scale=stage.experts_w13_scale,
                    experts_w2_packed=stage.experts_w2_packed,
                    experts_w2_scale=stage.experts_w2_scale,
                    experts_w13_i8=stage.experts_w13_i8,
                    experts_w13_i8_scale=stage.experts_w13_i8_scale,
                    experts_w13_i8_scale_f32=stage.experts_w13_i8_scale_f32,
                    experts_w13_i8_offset=stage.experts_w13_i8_offset,
                    experts_w2_i8=stage.experts_w2_i8,
                    experts_w2_i8_scale=stage.experts_w2_i8_scale,
                    experts_w2_i8_offset=stage.experts_w2_i8_offset,
                    experts_w13_mxfp4_nz=stage.experts_w13_mxfp4_nz,
                    experts_w13_mxfp4_sf=stage.experts_w13_mxfp4_sf,
                    experts_w2_mxfp4_nz=stage.experts_w2_mxfp4_nz,
                    experts_w2_mxfp4_sf=stage.experts_w2_mxfp4_sf,
                    top_k=stage.top_k,
                    route_scale=runner.routed_scaling_factor,
                    swiglu_limit=runner.swiglu_limit,
                    out=moe_local,
                    moe_backend=moe_backend,
                    expert_start_id=runner.dspark_expert_start_id if runner.moe_ep_size > 1 else 0,
                    expert_end_id=runner.dspark_expert_end_id if runner.moe_ep_size > 1 else 0,
                    run_shared=(runner.ep_rank == 0),
                )
                moe_red = runner.sub_red_buf[:rows]
                runner.comm.all_reduce_bf16(moe_local, output=moe_red)
            ascend_ops.mhc_post(
                moe_red, h_nxt, ffn_post, ffn_comb, out=h_cur, use_ascendc=use_ascendc
            )
            pm_cur.copy_(pm_nxt)

        # Collapse final DSpark stream + norm + base logits + K-step Markov chain
        if not use_sp8:
            head_hidden = runner.normed_buf[:rows]
            ascend_ops.mhc_pre_rmsnorm(
                runner.h_stream_buf[0][:rows],
                runner.pre_mix_buf[0][:rows],
                runner.dspark_final_norm_weight,
                normed_out=head_hidden,
                norm_eps=runner.norm_eps,
            )
        base_bf16 = runner._compute_lm_head(
            head_hidden,
            out=self.base_logits_bf16_buf[:rows],
            qx=head_qx,
            sx=head_sx,
            for_dspark=True,
        )

        step_bf16 = self.step_logits_bf16_buf[:b]
        m_vec = self.markov_vec_bf16_buf[:b]
        w2_t = runner.dspark_markov_head_bf16_t
        prev_tok = (
            self.draft_tokens_npu[0:rows:k].to(torch.int64).clamp(min=0, max=runner.vocab_size - 1)
        )
        b_stride = k * self.vpr
        for s_idx in range(k):
            torch.index_select(runner.dspark_markov_embed_bf16, 0, prev_tok, out=m_vec)
            ascend_ops.dense_bf16_gemm(m_vec, w2_t, out=step_bf16)
            runner.tp_comm.top1_add_argmax(
                step_bf16,
                base_bf16,
                vocab_per_rank=self.vpr,
                b_row_stride=b_stride,
                b_col_off=s_idx * self.vpr,
                out_tokens=self.draft_out_tokens_npu[s_idx, :b],
            )
            if s_idx + 1 < k:
                prev_tok = (
                    self.draft_out_tokens_npu[s_idx, :b]
                    .to(torch.int64)
                    .clamp(min=0, max=runner.vocab_size - 1)
                )
        if runner.use_dp_attn:
            assert (
                self.dp_draft_local_flat_npu is not None and self.dp_draft_all_flat_npu is not None
            )
            flat_n = k * b
            self.dp_draft_local_flat_npu[:flat_n].copy_(
                self.draft_out_tokens_npu[:k, :b].reshape(-1)
            )
            runner.dp_comm.all_gather_i32(
                self.dp_draft_local_flat_npu[:flat_n],
                output=self.dp_draft_all_flat_npu[: runner.dp_size * flat_n],
            )

    @torch.inference_mode()
    def capture_graphs(self, graph_pool: Any, capture_stream: Any) -> None:
        runner = self.runner
        k = self.num_draft_tokens
        for b in self.draft_buckets:
            rows = b * k
            self.draft_tokens_npu[:rows].fill_(self.noise_token_id)
            self.draft_tokens_npu[0:rows:k].zero_()
            self.draft_positions_npu[:rows].copy_(
                torch.arange(rows, dtype=torch.int32, device=runner.device) % k + 1
            )
            self.draft_last_ctx_pos_npu[:b].zero_()
            self.draft_swa_bt_npu[:b].zero_()

            with torch.npu.stream(capture_stream):
                self._stage_draft_active_mask(pad_rows=rows, parity=0)
                for _ in range(2):
                    self._run_draft_forward_and_markov(b)
            torch.npu.synchronize(runner.device)
            torch.npu.empty_cache()

            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_draft_forward_and_markov(b)
            self.draft_graphs[b] = g
        if self.high_batch_draft_tokens > 0:
            k_hi = self.high_batch_draft_tokens
            dp_min_b = max(1, (self.high_batch_threshold + runner.dp_size - 1) // runner.dp_size)
            for b in self.draft_buckets:
                if b < min(8, dp_min_b):
                    continue
                rows_hi = b * k_hi
                self.draft_tokens_npu[:rows_hi].fill_(self.noise_token_id)
                self.draft_tokens_npu[0:rows_hi:k_hi].zero_()
                self.draft_positions_npu[:rows_hi].copy_(
                    torch.arange(rows_hi, dtype=torch.int32, device=runner.device) % k_hi + 1
                )
                self.draft_last_ctx_pos_npu[:b].zero_()
                self.draft_swa_bt_npu[:b].zero_()

                with torch.npu.stream(capture_stream):
                    self._stage_draft_active_mask(pad_rows=rows_hi, parity=0)
                    for _ in range(2):
                        self._run_draft_forward_and_markov(b, k_override=k_hi)
                torch.npu.synchronize(runner.device)
                torch.npu.empty_cache()

                g_hi = torch.npu.NPUGraph()
                with torch.npu.graph(g_hi, pool=graph_pool, stream=capture_stream):
                    self._run_draft_forward_and_markov(b, k_override=k_hi)
                self.draft_graphs_high_batch[b] = g_hi
        self._last_draft_mask_key = None
        torch.npu.synchronize(runner.device)

    @torch.inference_mode()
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
        runner = self.runner
        # Context KV for the 3 MTP SWA layers is already projected and written
        # inside `_forward_backbone` (both inside verify NPUGraph and eager prefill).
        max_ctx = runner.max_model_len
        sequences: list[VerifiedSequence] = []
        pos_next_list: list[int] = []
        last_ctx_list: list[int] = []
        anchors_list: list[int] = []
        for seq in verified:
            acc = len(seq.accepted_tokens)
            if acc <= 0:
                continue
            last_acc_row = int(seq.rows[acc - 1])
            last_ctx_pos = int(positions_np[last_acc_row])
            pos_next = last_ctx_pos + 1
            if pos_next >= max_ctx:
                continue
            sequences.append(seq)
            last_ctx_list.append(last_ctx_pos)
            pos_next_list.append(pos_next)
            anchors_list.append(int(seq.accepted_tokens[-1]))

        n_global = len(sequences)
        if n_global == 0:
            return {}

        use_hi = self.high_batch_draft_tokens > 0 and n_global >= self.high_batch_threshold
        k = self.high_batch_draft_tokens if use_hi else self.num_draft_tokens
        active_graphs = self.draft_graphs_high_batch if use_hi else self.draft_graphs
        if runner.use_dp_attn:
            dp_sz = runner.dp_size
            idxs_by_dp = [
                [i for i, s in enumerate(sequences) if (s.req_slot % dp_sz) == d]
                for d in range(dp_sz)
            ]
            dp_n = max((len(ix) for ix in idxs_by_dp), default=1)
            dp_n = max(dp_n, 1)
            local_idxs = idxs_by_dp[runner.dp_rank]
            n = len(local_idxs)
            cand_b = select_dspark_draft_bucket(dp_n, self.draft_buckets)
            use_graph = cand_b in active_graphs
            eff_b = cand_b if use_graph else dp_n
            loc_seqs = [sequences[i] for i in local_idxs]
            loc_last_ctx = [last_ctx_list[i] for i in local_idxs]
            loc_pos_next = [pos_next_list[i] for i in local_idxs]
            loc_anchors = [anchors_list[i] for i in local_idxs]
        else:
            idxs_by_dp = []
            n = n_global
            cand_b = select_dspark_draft_bucket(n, self.draft_buckets)
            use_graph = cand_b in active_graphs
            eff_b = cand_b if use_graph else n
            loc_seqs = sequences
            loc_last_ctx = last_ctx_list
            loc_pos_next = pos_next_list
            loc_anchors = anchors_list

        if self._draft_d2h_pending is not None:
            # Fail-closed guard: if draft() is ever invoked twice without an intervening
            # finish() sync, drain the previous async D2H before reusing the staging buffer.
            self.draft_done_event.synchronize()
            self.materialize_pending_d2h()

        dp = self._draft_parity
        self._draft_parity ^= 1

        rows = eff_b * k
        actual_rows = n * k

        swa_bt_np = self.draft_swa_bt_cpu[dp][:eff_b].numpy()
        lcp_np = self.draft_last_ctx_pos_cpu[dp][:eff_b].numpy()
        tok_np = self.draft_tokens_cpu[dp][:rows].numpy()
        pos_cpu_np = self.draft_positions_cpu[dp][:rows].numpy()
        tok_np[:rows] = self.noise_token_id

        if n > 0:
            slots = np.array([s.req_slot for s in loc_seqs], dtype=np.intp)
            last_ctx_pos_arr = np.array(loc_last_ctx, dtype=np.int64)
            pos_next_arr = np.array(loc_pos_next, dtype=np.int64)
            anchors = np.array(loc_anchors, dtype=np.int32)
            active_mla_pt = (page_table_np[slots, : runner.bt_width] + 1).astype(np.int32)
            p_min = np.maximum(0, last_ctx_pos_arr - 127)
            swa_pt = (
                runner.swa_pool.map_active_windows(active_mla_pt, p_min, last_ctx_pos_arr)
                if runner.swa_pool is not None
                else active_mla_pt
            )
            swa_bt_np[:n] = swa_pt
            lcp_np[:n] = last_ctx_pos_arr.astype(np.int32)
            tok_np[0:actual_rows:k] = anchors
            q_pos_2d = np.minimum(
                pos_next_arr[:, None] + np.arange(k, dtype=np.int64)[None, :], max_ctx - 1
            ).astype(np.int32)
            pos_cpu_np[:actual_rows] = q_pos_2d.reshape(-1)
        if eff_b > n:
            swa_bt_np[n:eff_b] = 0
            lcp_np[n:eff_b] = -1
            tok_np[actual_rows:rows:k] = 0
            pos_cpu_np[actual_rows:rows] = 1

        self.draft_swa_bt_npu[:eff_b].copy_(self.draft_swa_bt_cpu[dp][:eff_b], non_blocking=True)
        self.draft_last_ctx_pos_npu[:eff_b].copy_(
            self.draft_last_ctx_pos_cpu[dp][:eff_b], non_blocking=True
        )
        self.draft_tokens_npu[:rows].copy_(self.draft_tokens_cpu[dp][:rows], non_blocking=True)
        self.draft_positions_npu[:rows].copy_(
            self.draft_positions_cpu[dp][:rows], non_blocking=True
        )
        self._stage_draft_active_mask(pad_rows=rows, parity=dp, active_rows=actual_rows)

        if use_graph:
            active_graphs[eff_b].replay()
            runner._npugraph_in_flight = True
        else:
            runner._drain_in_flight_npugraph()
            self._run_draft_forward_and_markov(eff_b, k_override=k)

        # Async zero-sync device-side draft path: scatter local drafts into
        # `slot_draft_tokens_npu`, fire non-blocking D2H for the next step's
        # `verify_batch`, and return `DEVICE_DRAFT_SENTINEL` (-2) immediately
        # so Rust streams SSE tokens and stages the next verify step while
        # `draft_graph` is still executing on the NPU!
        if not runner._has_cpu_engram or not runner.use_dp_attn:
            if n > 0:
                self._scatter_slots_cpu[dp][:n].copy_(
                    torch.from_numpy(slots.astype(np.int64, copy=False))
                )
                self._scatter_slots_npu[:n].copy_(
                    self._scatter_slots_cpu[dp][:n], non_blocking=True
                )
                self.slot_draft_tokens_npu.index_copy_(
                    0,
                    self._scatter_slots_npu[:n],
                    self.draft_out_tokens_npu[:, :n].t().contiguous(),
                )
            if runner.use_dp_attn:
                assert (
                    self.dp_draft_all_flat_cpu is not None
                    and self.dp_draft_all_flat_npu is not None
                )
                flat_n = k * eff_b
                tot_flat = runner.dp_size * flat_n
                self.dp_draft_all_flat_cpu[:tot_flat].copy_(
                    self.dp_draft_all_flat_npu[:tot_flat], non_blocking=True
                )
                self.draft_done_event.record()
                self._draft_d2h_pending = (
                    True,
                    eff_b,
                    k,
                    [[sequences[gi].req_slot for gi in ix] for ix in idxs_by_dp],
                )
            else:
                self.draft_out_tokens_cpu[:k, :n].copy_(
                    self.draft_out_tokens_npu[:k, :n], non_blocking=True
                )
                self.draft_done_event.record()
                self._draft_d2h_pending = (
                    False,
                    eff_b,
                    k,
                    [[s.req_slot for s in sequences]],
                )
            if not runner.is_result_rank:
                return {}
            out_map: dict[int, list[int]] = {}
            for gi in range(n_global):
                lim = min(k, max_ctx - int(pos_next_list[gi]))
                out_map[sequences[gi].req_slot] = [DEVICE_DRAFT_SENTINEL] * lim
            return out_map

        if not runner.is_result_rank:
            return {}
        if runner.use_dp_attn:
            assert (
                self.dp_draft_all_flat_cpu is not None
                and self.dp_draft_all_flat_npu is not None
                and self._dp_draft_all_flat_np is not None
            )
            flat_n = k * eff_b
            tot_flat = runner.dp_size * flat_n
            self.dp_draft_all_flat_cpu[:tot_flat].copy_(
                self.dp_draft_all_flat_npu[:tot_flat], non_blocking=True
            )
            self.draft_done_event.record()
            self.draft_done_event.synchronize()
            runner._npugraph_in_flight = False
            out_map = {}
            for d, ix in enumerate(idxs_by_dp):
                mat_d = self._dp_draft_all_flat_np[d * flat_n : (d + 1) * flat_n].reshape(k, eff_b)
                for li, gi in enumerate(ix):
                    lim = min(k, max_ctx - int(pos_next_list[gi]))
                    out_map[sequences[gi].req_slot] = [int(mat_d[s, li]) for s in range(lim)]
            return out_map
        self.draft_out_tokens_cpu[:k, :n].copy_(
            self.draft_out_tokens_npu[:k, :n], non_blocking=True
        )
        self.draft_done_event.record()
        self.draft_done_event.synchronize()
        runner._npugraph_in_flight = False
        mat = self._draft_out_tokens_np[:k, :n]
        out_map = {}
        for i in range(n):
            lim = min(k, max_ctx - int(pos_next_list[i]))
            out_map[sequences[i].req_slot] = [int(mat[s, i]) for s in range(lim)]
        return out_map
