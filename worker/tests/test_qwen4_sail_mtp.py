# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic CPU unit tests & regression ratchets for Qwen4 SAIL MTP-3
high-concurrency verify/tail CUDA graphs, buffer sizing, and fallback policy."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.models._qwen4_sail_mtp_policy import (
    DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
    QWEN4_MTP_TAIL_BUCKETS,
    QWEN4_VERIFY_GRAPH_BUCKETS,
    are_qwen4_save_slots_chunk_aligned,
    compute_qwen4_active_pages,
    compute_qwen4_sample_capacity,
    compute_sail_ipc_buffer_bytes,
    estimate_qwen4_sail_kv_bytes_per_page,
    find_qwen4_mixed_short_prefix_split,
    find_qwen4_spec_verify_seq_indices,
    is_qwen4_verify_graph_eligible,
    qwen4_longctx_tier_max_batch,
    resolve_qwen4_longctx_seq_tiers,
    resolve_qwen4_mtp_max_batch_size,
    resolve_qwen4_verify_scratch_stride,
    resolve_sail_gdn_state_dtype_name,
    resolve_sail_ple_offload,
    resolve_sail_sp_hc_min_rows,
    select_qwen4_longctx_graph,
    select_qwen4_mtp_full_bucket,
    select_qwen4_mtp_tail_bucket,
    select_qwen4_verify_bucket,
    update_qwen4_mtp_bypass_state,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
QWEN4_SAIL_PATH = MODELS_DIR / "qwen4_exp_sail.py"
QWEN4_MTP_SAIL_PATH = MODELS_DIR / "qwen4_mtp_sail.py"


def test_sample_capacity_covers_high_concurrency_spec_verify() -> None:
    # c=32 with MTP-3 produces 128 verify rows; c=64 produces 256 verify rows.
    cap = compute_qwen4_sample_capacity(
        max_seqs=64,
        max_step_tokens=16384,
        spec_method="mtp",
        num_spec_tokens=3,
    )
    assert cap == 256
    assert cap >= 32 * 4
    assert cap >= 64 * 4

    # Non-speculative keeps >= max(max_seqs, 128).
    assert (
        compute_qwen4_sample_capacity(
            max_seqs=64,
            max_step_tokens=16384,
            spec_method="none",
            num_spec_tokens=0,
        )
        == 128
    )
    assert (
        compute_qwen4_sample_capacity(
            max_seqs=256,
            max_step_tokens=16384,
            spec_method="none",
            num_spec_tokens=0,
        )
        == 256
    )

    # Tight max_step_tokens clamps capacity cleanly.
    assert (
        compute_qwen4_sample_capacity(
            max_seqs=64,
            max_step_tokens=96,
            spec_method="mtp",
            num_spec_tokens=3,
        )
        == 96
    )


def test_verify_and_tail_bucket_selection_covers_1_to_128_without_gaps() -> None:
    assert QWEN4_VERIFY_GRAPH_BUCKETS == (
        1,
        2,
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        36,
        40,
        48,
        56,
        64,
        80,
        96,
        112,
        128,
    )
    assert QWEN4_MTP_TAIL_BUCKETS == QWEN4_VERIFY_GRAPH_BUCKETS

    captured = {b: object() for b in QWEN4_VERIFY_GRAPH_BUCKETS}
    for num_seqs in range(1, 129):
        v_b = select_qwen4_verify_bucket(num_seqs, captured)
        t_b = select_qwen4_mtp_tail_bucket(num_seqs, captured)
        assert v_b == t_b
        assert v_b >= num_seqs
        assert v_b in captured

    # Exact & padded boundary checks (c=3, 5, 16, 17, 32, 33, 34, 40, 41, 64, 65, 128, 129)
    assert select_qwen4_verify_bucket(0, captured) == 0
    assert select_qwen4_verify_bucket(-1, captured) == 0
    assert select_qwen4_verify_bucket(3, captured) == 4
    assert select_qwen4_verify_bucket(5, captured) == 8
    assert select_qwen4_verify_bucket(9, captured) == 12
    assert select_qwen4_verify_bucket(16, captured) == 16
    assert select_qwen4_verify_bucket(17, captured) == 20
    assert select_qwen4_verify_bucket(32, captured) == 32
    assert select_qwen4_verify_bucket(33, captured) == 36
    assert select_qwen4_verify_bucket(34, captured) == 36
    assert select_qwen4_verify_bucket(40, captured) == 40
    assert select_qwen4_verify_bucket(41, captured) == 48
    assert select_qwen4_verify_bucket(56, captured) == 56
    assert select_qwen4_verify_bucket(64, captured) == 64
    assert select_qwen4_verify_bucket(65, captured) == 80
    assert select_qwen4_verify_bucket(96, captured) == 96
    assert select_qwen4_verify_bucket(128, captured) == 128
    assert select_qwen4_verify_bucket(129, captured) == 0

    # Partial captured subset (e.g., max_batch_size=16)
    partial = (1, 2, 4, 8, 12, 16)
    assert select_qwen4_verify_bucket(15, partial) == 16
    assert select_qwen4_verify_bucket(17, partial) == 0
    assert select_qwen4_mtp_tail_bucket(17, partial) == 0


def test_resolve_mtp_max_batch_size_defaults_and_overrides() -> None:
    # Auto mode caps at min(max_seqs, max_step_tokens // (1+K), DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE)
    assert DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE == 128
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=256, max_step_tokens=16384, num_spec_tokens=3
        )
        == 128
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=128, max_step_tokens=16384, num_spec_tokens=3
        )
        == 128
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=64, max_step_tokens=16384, num_spec_tokens=3
        )
        == 64
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=8, max_step_tokens=16384, num_spec_tokens=3
        )
        == 8
    )
    # Explicit override lowers or raises the active MTP cap within the hard step cap
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=64,
            max_step_tokens=16384,
            num_spec_tokens=3,
            configured_max_batch=16,
        )
        == 16
    )
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=128,
            max_step_tokens=16384,
            num_spec_tokens=3,
            configured_max_batch=96,
        )
        == 96
    )
    # Tight max_step_tokens limits hard cap
    assert (
        resolve_qwen4_mtp_max_batch_size(
            max_seqs=64,
            max_step_tokens=48,
            num_spec_tokens=3,
            configured_max_batch=32,
        )
        == 12
    )


def test_mtp_bypass_state_transitions_are_kv_safe_and_recover_cleanly() -> None:
    bypassed: set[int] = set()

    # 1. Normal concurrency within cap -> no bypass
    out = update_qwen4_mtp_bypass_state(
        step_slots=[0, 1, 2, 3],
        start_positions=[0, 0, 0, 0],
        verified_slots=[0, 1, 2, 3],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set()
    assert bypassed == set()

    # 2. Spike above max_batch_size (18 active, including 1 chunked prefill slot=17)
    spike_slots = list(range(18))
    out = update_qwen4_mtp_bypass_state(
        step_slots=spike_slots,
        start_positions=[10] * 17 + [0],
        verified_slots=list(range(17)),
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set(spike_slots)
    assert bypassed == set(spike_slots)

    # 3. Draining wave (concurrency drops to 8, all slots were previously bypassed):
    #    must stay bypassed so no KV-gapped slot re-enters MTP.
    draining = list(range(8))
    out = update_qwen4_mtp_bypass_state(
        step_slots=draining,
        start_positions=[25] * 8,
        verified_slots=draining,
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set(draining)

    # 4. Chunked prefill continuation on an already-bypassed slot stays skipped.
    out = update_qwen4_mtp_bypass_state(
        step_slots=[17],
        start_positions=[16384],
        verified_slots=[],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == {17}

    # 5. Fresh request arrives at start_pos=0 on reused slot=10 while bypassed slot=0 drains:
    #    slot=10 clears its bypass mark and resumes MTP; slot=0 stays bypassed.
    out = update_qwen4_mtp_bypass_state(
        step_slots=[0, 10],
        start_positions=[40, 0],
        verified_slots=[0, 10],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == {0}
    assert 10 not in bypassed
    assert 0 in bypassed

    # 6. Once slot=0 finishes, fresh traffic runs full MTP cleanly.
    out = update_qwen4_mtp_bypass_state(
        step_slots=[10],
        start_positions=[512],
        verified_slots=[10],
        bypassed_slots=bypassed,
        max_batch_size=16,
    )
    assert out == set()


def test_env_config_qwen4_mtp_max_batch_size() -> None:
    cfg_default = WorkerRuntimeConfig.from_env({})
    assert cfg_default.qwen4_mtp_max_batch_size == 0

    cfg_override = WorkerRuntimeConfig.from_env({"XENGINE_QWEN4_MTP_MAX_BATCH_SIZE": "24"})
    assert cfg_override.qwen4_mtp_max_batch_size == 24

    with pytest.raises(ValueError, match="XENGINE_QWEN4_MTP_MAX_BATCH_SIZE"):
        WorkerRuntimeConfig.from_env({"XENGINE_QWEN4_MTP_MAX_BATCH_SIZE": "-1"})


def test_qwen4_sail_slots_buffers_sized_to_max_step_tokens_ratchet() -> None:
    """Guard against reverting `slots_cpu`/`slots_gpu` back to `max_b` (which
    overflows when `num_sample = active_seqs * (1 + K) > max_seqs`)."""
    tree = ast.parse(QWEN4_SAIL_PATH.read_text(encoding="utf-8"), filename=str(QWEN4_SAIL_PATH))
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        tgt = node.targets[0]
        if (
            isinstance(tgt, ast.Attribute)
            and isinstance(tgt.value, ast.Name)
            and tgt.value.id == "self"
            and tgt.attr in {"slots_cpu", "slots_gpu"}
            and isinstance(node.value, ast.Call)
            and node.value.args
        ):
            found[tgt.attr] = ast.unparse(node.value.args[0])

    assert found == {"slots_cpu": "max_t", "slots_gpu": "max_t"}, (
        "[XEngine-Qwen4-MTP-01] `self.slots_cpu` and `self.slots_gpu` in `qwen4_exp_sail.py` "
        f"must be sized to `max_t` (found {found!r}) "
        "| sizing them to `max_b` crashes MTP verify when `active_seqs * (1 + K) > max_seqs` "
        "| Fix: allocate `torch.zeros(max_t, dtype=torch.int64, ...)` for both buffers."
    )


def test_qwen4_sail_dummy_kv_page_isolation_ratchet() -> None:
    """Verify both backbone and MTP drafter isolate padded graph rows onto `dummy_kv_page`."""
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    mtp_src = QWEN4_MTP_SAIL_PATH.read_text(encoding="utf-8")

    assert "self.dummy_kv_page = self.num_kv_pages" in sail_src
    assert "kv_alloc_pages = self.num_kv_pages + 1" in sail_src
    assert "bt_c[num_seqs:copy_seqs] = self.dummy_kv_page" in sail_src
    assert "bt_c[num_seqs:bucket] = self.dummy_kv_page" in sail_src
    assert "capture_multi_hidden=capture_mtp_h" in sail_src

    assert "bt_t[n_active:b] = self.dummy_kv_page" in mtp_src
    assert "bt_t[n_active:b] = 0" not in mtp_src
    assert "update_qwen4_mtp_bypass_state(" in mtp_src


def test_ragged_verify_graph_eligibility_and_active_pages() -> None:
    # Uniform and ragged tail batches (1 <= q_len <= width) stay on CUDA Graph
    assert is_qwen4_verify_graph_eligible([4, 4, 4, 4], width=4)
    assert is_qwen4_verify_graph_eligible([4, 4, 3, 2, 1], width=4)
    assert is_qwen4_verify_graph_eligible([1], width=4)
    # Empty, zero-length, or prefill-length sequences (> width) reject verify graph
    assert not is_qwen4_verify_graph_eligible([], width=4)
    assert not is_qwen4_verify_graph_eligible([4, 0], width=4)
    assert not is_qwen4_verify_graph_eligible([4, 5], width=4)
    assert not is_qwen4_verify_graph_eligible([1], width=1)

    # Active page-table prefix sizing clamps safely to [1, max_pages_per_seq]
    assert compute_qwen4_active_pages(512, 16, 8192) == 34
    assert compute_qwen4_active_pages(512, 16, 8192, extra_tokens=4) == 34
    assert compute_qwen4_active_pages(0, 16, 8192) == 2
    assert compute_qwen4_active_pages(131072, 16, 8192) == 8192
    assert compute_qwen4_active_pages(100, 16, 4) == 4


def test_mtp_full_graph_bucket_selection_and_ratchet() -> None:
    captured = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
    # Normal verify steps (1 <= max_m <= K+1) hit fused full MTP graphs
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=1,
            max_m=2,
            max_last_pos=512,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 1
    )
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=29,
            max_m=4,
            max_last_pos=8192,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 32
    )
    # Post-prefill chunks (max_m > K+1) or boundary near max_ctx fall back cleanly
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=16,
            max_m=512,
            max_last_pos=512,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 0
    )
    assert (
        select_qwen4_mtp_full_bucket(
            num_active=16,
            max_m=4,
            max_last_pos=131070,
            num_draft_tokens=3,
            max_ctx=131072,
            captured_buckets=captured,
        )
        == 0
    )

    # Ratchet: fused rollback, varlen PLE n-gram, and sliced page-table staging stay wired
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    mtp_src = QWEN4_MTP_SAIL_PATH.read_text(encoding="utf-8")
    assert "qwen4_batch_rollback_states(" in sail_src
    assert "qwen4_ple_ngram_varlen(" in sail_src
    assert "is_qwen4_verify_graph_eligible(" in sail_src
    assert "mtp_pt_view[mtp_slots] = pt_np[mtp_slots, :mtp_active_pages]" in sail_src
    assert "pt_np=pt_np.copy()" not in sail_src
    assert "select_qwen4_mtp_full_bucket(" in mtp_src
    assert "self.block_table_gpu[:b, :pt_cols].copy_(" in mtp_src
    assert "and (verify_width == 0)" in sail_src
    assert "output=self.target_multi_hidden_buf[:rows_pad]" in sail_src
    # Ratchet: Issue #196 Qwen4 SAIL APC recurrent checkpoint save/restore stays wired
    assert "self.num_recurrent_checkpoints" in sail_src
    assert "plan.compressor_slot_ids(num_seqs)" in sail_src
    assert "are_qwen4_save_slots_chunk_aligned(" in sail_src
    assert "apc_restored_seq_indices=step.restored_seq_indices" in sail_src
    assert "apc_restored_seq_indices:" in mtp_src


def test_qwen4_apc_chunk_alignment_and_restored_bypass_reset() -> None:
    # 1. Pure 128-token APC checkpoints in a 256-token prefill -> chunk-aligned (64)
    saves_256 = [-1] * 256
    saves_256[127] = 0
    saves_256[255] = 1
    assert are_qwen4_save_slots_chunk_aligned(saves_256, [0, 256], chunk_size=64)

    # 2. Mixed batch: seq 0 decode (1 tok, no save) + seq 1 prefill (150 tok, save at 127)
    saves_mixed = [-1] * 151
    saves_mixed[1 + 127] = 3
    assert are_qwen4_save_slots_chunk_aligned(saves_mixed, [0, 1, 151], chunk_size=64)

    # 3. Unaligned mid-chunk save (e.g. row 50 in a 150-token prefill) -> False (falls back to varlen)
    saves_unaligned = [-1] * 150
    saves_unaligned[50] = 2
    assert not are_qwen4_save_slots_chunk_aligned(saves_unaligned, [0, 150], chunk_size=64)

    # 4. Save on the exact final row of a sequence -> aligned with last_row of final chunk
    saves_tail = [-1] * 100
    saves_tail[99] = 4
    assert are_qwen4_save_slots_chunk_aligned(saves_tail, [0, 100], chunk_size=64)

    # 5. Fresh APC-restored sequence (start_pos=8192 > 0) clears stale bypass mark on reused slot
    bypassed = {3, 7}
    out = update_qwen4_mtp_bypass_state(
        step_slots=[3, 7],
        start_positions=[8192, 40],
        verified_slots=[3, 7],
        bypassed_slots=bypassed,
        max_batch_size=64,
        restored_slots=[3],
    )
    assert out == {7}
    assert 3 not in bypassed
    assert 7 in bypassed


def test_sail_tp2_tp4_hbm_budget_policies_and_ratchets() -> None:
    # 1. Tight verify scratch stride scales with num_spec_tokens (3 vs legacy 8)
    assert resolve_qwen4_verify_scratch_stride(3) == 3
    assert resolve_qwen4_verify_scratch_stride(0) == 1

    # 2. GDN state dtype auto-selects bf16 on TP<=4 and preserves fp32 on TP=8
    assert resolve_sail_gdn_state_dtype_name("auto", world_size=2) == "bf16"
    assert resolve_sail_gdn_state_dtype_name("auto", world_size=4) == "bf16"
    assert resolve_sail_gdn_state_dtype_name("auto", world_size=8) == "fp32"
    assert resolve_sail_gdn_state_dtype_name("fp32", world_size=2) == "fp32"
    assert resolve_sail_gdn_state_dtype_name("bf16", world_size=8) == "bf16"
    with pytest.raises(ValueError, match="sail_gdn_state_dtype"):
        resolve_sail_gdn_state_dtype_name("fp16", world_size=2)

    # 3. Auto PLE offload triggers on TP<=2 for large shards (>= 8 GiB) while keeping TP=8 on HBM
    gib = 1024**3
    assert resolve_sail_ple_offload("auto", world_size=2, local_ple_bytes=12 * gib) is True
    assert resolve_sail_ple_offload("auto", world_size=2, local_ple_bytes=4 * gib) is False
    assert resolve_sail_ple_offload("auto", world_size=8, local_ple_bytes=16 * gib) is False
    assert resolve_sail_ple_offload("on", world_size=8, local_ple_bytes=1 * gib) is True
    assert resolve_sail_ple_offload("off", world_size=2, local_ple_bytes=50 * gib) is False

    # 4. Sequence-parallel HC minimum rows gates TP=2 small/medium prefills while preserving TP=4/8
    assert resolve_sail_sp_hc_min_rows(2) == 2048
    assert resolve_sail_sp_hc_min_rows(4) == 128
    assert resolve_sail_sp_hc_min_rows(8) == 128

    # 5. TP=2 PpuIcnCollectives IPC HBM stays under 1 GiB (vs ~6 GiB legacy 2*MAX_RANKS stride)
    tp2_ipc = compute_sail_ipc_buffer_bytes(
        world_size=2,
        ar_algo="flat",
        max_bf16_ar_elements=16384 * 2048,
        max_f32_ar_elements=16384 * 16,
        max_bf16_ag_input_elements=256 * (248320 // 2),
        max_top2_rows=16384,
    )
    tp4_ipc = compute_sail_ipc_buffer_bytes(
        world_size=4,
        ar_algo="flat",
        max_bf16_ar_elements=16384 * 2048,
        max_f32_ar_elements=16384 * 16,
        max_bf16_ag_input_elements=256 * (248320 // 4),
        max_top2_rows=16384,
    )
    assert tp2_ipc < 1 * gib
    assert tp4_ipc < 3 * gib

    # 6. KV bytes/page estimate for Qwen4-35B-A3B (10 full + 1 MTP layer, page_block_tokens=16)
    kv_bpp = estimate_qwen4_sail_kv_bytes_per_page(
        num_full_layers=10,
        has_mtp=True,
        page_block_tokens=16,
    )
    assert kv_bpp == 11 * 16 * (512 + 32) * 2

    # 7. Source ratchets for TP=2/TP=4 SAIL memory & kernel paths
    kernels_sail_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_sail"
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    ops_src = (kernels_sail_dir / "qwen4_exp_ops.py").read_text(encoding="utf-8")
    comm_src = (kernels_sail_dir / "ppu_collectives.py").read_text(encoding="utf-8")
    icn_cu = (kernels_sail_dir / "csrc" / "kernels" / "10_icn_collectives.cu").read_text(
        encoding="utf-8"
    )
    moe_cu = (kernels_sail_dir / "csrc" / "kernels" / "30_moe_engram_attn.cu").read_text(
        encoding="utf-8"
    )
    assert "max_scratch = self.max_seqs * self._verify_scratch_stride" in sail_src
    assert "max_scratch = self.max_seqs * 8" not in sail_src
    assert "dtype=self.ssm_state_dtype" in sail_src
    assert "if (world_size == 2)" in icn_cu
    assert "slot_stride_bytes / (2 * world_size)" in icn_cu
    assert "slot_stride_bytes / world_size" in icn_cu
    assert "warp_reduce_top2" in icn_cu
    assert "unpack_bf16x8(vec_ptr[vidx], vals)" in icn_cu
    assert "moe_ep_align_block_size_kernel" in moe_cu
    assert "launch_moe_ep_align_block_size" in comm_src
    assert "use_small_ring = nbytes <= self.small_ar_max_bytes" in comm_src
    assert "_qwen4_paged_gqa_decode_splitk_grouped_kernel" in ops_src
    assert "_qwen4_paged_gqa_decode_sparse_splitk_grouped_kernel" in ops_src
    assert "SWIZZLE_N_FIRST=gu_swiz" in ops_src
    assert "SWIZZLE_N_FIRST=dn_swiz" in ops_src
    assert "ssm_tile, ssm_block, ssm_warps = 32768, 4096, 8" in ops_src
    assert "launch_moe_ep_align_block_size" in ops_src
    assert "HAS_SAVE: tl.constexpr = False" in ops_src
    assert "save_ple_tok_hist=save_ple_tok_hist" in sail_src

    # 8. Source ratchets for multimodal + MTP-3 mRoPE alignment and --disable-vision
    mtp_src = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "models" / "qwen4_mtp_sail.py"
    ).read_text(encoding="utf-8")
    dsv_sail_src = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "models" / "deepseek_v41_sail.py"
    ).read_text(encoding="utf-8")
    assert "else (rope_positions if verify_width > 0 else positions)" not in sail_src
    assert "rope_positions=rope_positions," in sail_src
    assert "HAS_ROPE_POS: tl.constexpr = False" in ops_src
    assert "def _slot_mrope_delta(" in mtp_src
    assert "rope_positions_gpu=self.rope_positions_gpu[" in mtp_src
    assert "rope_positions_gpu=self.tail_rope_positions_gpu[" in mtp_src
    assert "self.runtime_config.disable_vision" in sail_src
    assert "self.runtime_config.disable_vision" in dsv_sail_src
    assert "BLOCK_D=triton.next_power_of_2(head_dim)" in ops_src


def test_longctx_tier_bucketing_and_verify_radix_gqa_ratchets() -> None:
    """Verify length-bucketed longctx graph selection and Radix + GQA-grouped verify wiring."""
    assert resolve_qwen4_longctx_seq_tiers(2048) == ()
    assert resolve_qwen4_longctx_seq_tiers(16_384) == (16_384,)
    assert resolve_qwen4_longctx_seq_tiers(32_768) == (16_384, 32_768)
    assert resolve_qwen4_longctx_seq_tiers(131_072) == (16_384, 131_072)
    assert resolve_qwen4_longctx_seq_tiers(1_048_576) == (16_384, 147_456, 1_048_576)

    assert qwen4_longctx_tier_max_batch(16_384, 64) == 64
    assert qwen4_longctx_tier_max_batch(147_456, 64) == 64
    assert qwen4_longctx_tier_max_batch(1_048_576, 64) == 8
    assert qwen4_longctx_tier_max_batch(1_048_576, 4) == 4

    graphs = {
        16_384: {1: "g16k_1", 8: "g16k_8", 32: "g16k_32"},
        147_456: {1: "g144k_1", 8: "g144k_8", 16: "g144k_16"},
        1_048_576: {1: "g1m_1", 8: "g1m_8"},
    }
    assert select_qwen4_longctx_graph(31, 8_192, graphs) == (16_384, 32, "g16k_32")
    assert select_qwen4_longctx_graph(16, 32_768, graphs) == (147_456, 16, "g144k_16")
    assert select_qwen4_longctx_graph(16, 132_096, graphs) == (147_456, 16, "g144k_16")
    assert select_qwen4_longctx_graph(8, 131_072, graphs) == (147_456, 8, "g144k_8")
    assert select_qwen4_longctx_graph(1, 1_048_576, graphs) == (1_048_576, 1, "g1m_1")
    assert select_qwen4_longctx_graph(16, 1_048_576, graphs) is None
    assert select_qwen4_longctx_graph(0, 8_192, graphs) is None

    kernels_sail_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_sail"
    ops_src = (kernels_sail_dir / "qwen4_exp_ops.py").read_text(encoding="utf-8")
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    mtp_src = QWEN4_MTP_SAIL_PATH.read_text(encoding="utf-8")

    for sym in (
        "_qwen4_qsa_idx_score_hist_prefill_tiles_kernel",
        "_qwen4_qsa_idx_radix_thresh_prefill_kernel",
        "_qwen4_qsa_idx_radix_gather_prefill_kernel",
        "_qwen4_qsa_idx_score_prefill_tc_grouped_kernel",
        "_qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel",
        "_qwen4_paged_gqa_verify_reduce_gated_kernel",
        "_qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel",
        "_qwen4_gdn_inv16_inreg",
        "_qwen4_gdn_load_wy_blk16",
        "_qwen4_gdn_chunk_stage1_recurrence_kernel",
        "_qwen4_gdn_chunk_stage2_output_kernel",
        "_qwen4_gdn_save_any_checkpoints_kernel",
        "_qwen4_moe_ep_grouped_gate_up_single_acc_kernel",
        "_qwen4_moe_ep_silu_mul_tiles_kernel",
    ):
        assert sym in ops_src, f"[XEngine-Qwen4-Verify-01] missing {sym} in qwen4_exp_ops.py"

    # Ratchet: GDN WY prep must use exact block-16 IEEE inversion (no Neumann-power
    # cancellation on correlated keys and no unsynchronized global a_ws_ptr loop).
    wy_start = ops_src.index("def _qwen4_gdn_chunk_wy_prep_kernel(")
    wy_end = ops_src.index("\n@triton.jit", wy_start)
    wy_body = ops_src[wy_start:wy_end]
    assert 'input_precision="ieee"' in wy_body, (
        "[XEngine-Qwen4-GDN-WY-01] block-16 WY merge must use IEEE FP32 tl.dot | "
        "why: TF32/BF16 block merges lose precision on correlated keys | "
        'Fix: pass input_precision="ieee" to block-merge tl.dot calls.'
    )
    assert "tl.dot(p, p)" not in wy_body, (
        "[XEngine-Qwen4-GDN-WY-02] forbidden Neumann doubling in _qwen4_gdn_chunk_wy_prep_kernel | "
        "why: A^16/A^32 powers suffer catastrophic cancellation on repeated/correlated prompts | "
        "Fix: use exact block-16 in-register forward substitution (_qwen4_gdn_inv16_inreg)."
    )
    assert "a_ws_ptr" not in wy_body, (
        "[XEngine-Qwen4-GDN-WY-03] forbidden unsynchronized global a_ws_ptr in _qwen4_gdn_chunk_wy_prep_kernel | "
        "why: multi-warp global store-to-load loops without barriers race on PPU L1/L2 | "
        "Fix: compute (I+A)^{-1} fully in registers via _qwen4_gdn_inv16_inreg."
    )

    assert "scores_buf=self.idx_scores_buf," in sail_src
    assert "partial_out_buf=self.gqa_partial_out," in sail_src
    assert "resolve_qwen4_longctx_seq_tiers(" in sail_src
    assert "select_qwen4_longctx_graph(" in sail_src
    assert "scores_buf=runner.idx_scores_buf," in mtp_src
    assert "partial_out_buf=runner.gqa_partial_out," in mtp_src
    assert "resolve_qwen4_longctx_seq_tiers(" in mtp_src
    assert "select_qwen4_longctx_graph(" in mtp_src
    assert "self._cpu_stage_event = torch.cuda.Event()" in mtp_src


def test_qwen4_spec_mixed_step_verify_detection_and_dual_save_ratchet() -> None:
    # 1. Pure verify batch: 3 seqs of width 4 (rows 0..11 all sampled)
    assert find_qwen4_spec_verify_seq_indices(
        [0, 4, 8, 12],
        list(range(12)),
        is_speculative=True,
        is_decode=False,
    ) == [0, 1, 2]

    # 2. Mixed batch: seq 0 verify (4 tok), seq 1 decode (1 tok, no draft),
    #    seq 2 verify (4 tok), seq 3 partial prefill (1024 tok, no sample),
    #    seq 4 final prefill (512 tok, sample only last row)
    qsl = [0, 4, 5, 9, 1033, 1545]
    sample_rows = [0, 1, 2, 3, 4, 5, 6, 7, 8, 1544]
    assert find_qwen4_spec_verify_seq_indices(
        qsl,
        sample_rows,
        is_speculative=True,
        is_decode=False,
    ) == [0, 2]

    # 3. Pure prefill (len > 1, only last row sampled): no verify seqs
    assert (
        find_qwen4_spec_verify_seq_indices(
            [0, 512, 1024],
            [511, 1023],
            is_speculative=True,
            is_decode=False,
        )
        == []
    )

    # 4. Decode-only or non-speculative steps: never mark verify seqs
    assert (
        find_qwen4_spec_verify_seq_indices(
            [0, 1, 2],
            [0, 1],
            is_speculative=True,
            is_decode=True,
        )
        == []
    )
    assert (
        find_qwen4_spec_verify_seq_indices(
            [0, 4, 8],
            list(range(8)),
            is_speculative=False,
            is_decode=False,
        )
        == []
    )

    # Ratchet: mixed-step verify detection and simultaneous verify+APC dual-target save stay wired
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    ops_src = (MODELS_DIR.parent / "kernels_sail" / "qwen4_exp_ops.py").read_text(
        encoding="utf-8"
    )
    assert "find_qwen4_spec_verify_seq_indices(" in sail_src
    assert "find_qwen4_mixed_short_prefix_split(" in sail_src
    assert "mixed_split=mixed_split," in sail_src
    assert "aux_save_slot_ids_gpu=" in sail_src
    assert "save_ple_tok_hist_slot_ids_gpu=" in sail_src
    assert "HAS_AUX_SAVE_STATES: tl.constexpr = False" in ops_src
    assert "aux_save_chunk_aligned: bool = False" in ops_src
    # Ratchet: BM=16 verify MoE keeps occupancy-optimal BN=32 gate_up and BN=64 down
    assert "gu_bn = 32" in ops_src
    assert "dn_bn, dn_bk, dn_warps, dn_stages, dn_swiz, dn_evict = 64, 128, 2, 2, True, True" in ops_src
    assert qwen4_longctx_tier_max_batch(16_384, 128) == 128
    assert qwen4_longctx_tier_max_batch(147_456, 128) == 64
    assert qwen4_longctx_tier_max_batch(1_048_576, 128) == 8

    # 5. Split-region mixed-batch detection
    assert find_qwen4_mixed_short_prefix_split([4] * 22 + [1280]) == (22, 4, 1280)
    assert find_qwen4_mixed_short_prefix_split([4, 1, 4, 1024, 512]) == (3, 4, 1024)
    assert find_qwen4_mixed_short_prefix_split([4, 4, 4]) is None
    assert find_qwen4_mixed_short_prefix_split([1024, 512]) is None
    assert find_qwen4_mixed_short_prefix_split([4, 32]) is None


def test_qwen4_sail_prefill_4stage_wy_sliding_conv_and_gqa8_ratchets() -> None:
    """Ratchet 4-stage exact-IEEE GDN WY prep, sliding-window conv1d, GQA-8 sparse/dense prefill."""
    ops_src = (
        MODELS_DIR.parent / "kernels_sail" / "qwen4_exp_ops.py"
    ).read_text(encoding="utf-8")
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")

    for sym in (
        "_qwen4_gdn_wy_s1_norm_kkt_kernel",
        "_qwen4_gdn_wy_s2a_inv16_kernel",
        "_qwen4_gdn_wy_s2b_merge_kernel",
        "_qwen4_gdn_wy_s3_apply_wu_kernel",
        "_run_qwen4_gdn_chunk_wy_prep",
    ):
        assert sym in ops_src, (
            f"[XEngine-Qwen4-GDN-WY4-01] missing {sym} in qwen4_exp_ops.py | "
            "why: 4-stage WY prep achieves 3.18x prefill speedup with zero extra VRAM | "
            f"Fix: restore {sym} in kernels_sail/qwen4_exp_ops.py."
        )

    # Ratchet: Stage 2B merge must stay IEEE FP32 and never use intra-kernel global debug_barrier
    s2b_start = ops_src.index("def _qwen4_gdn_wy_s2b_merge_kernel(")
    s2b_end = ops_src.index("\n@triton.jit", s2b_start)
    s2b_body = ops_src[s2b_start:s2b_end]
    assert 'input_precision="ieee"' in s2b_body, (
        "[XEngine-Qwen4-GDN-WY4-02] Stage 2B WY merge must use IEEE FP32 tl.dot | "
        "why: TF32/BF16 block merges lose precision on repeated/correlated prompts | "
        'Fix: pass input_precision="ieee" in _qwen4_gdn_wy_s2b_merge_kernel.'
    )
    assert "debug_barrier" not in ops_src, (
        "[XEngine-Qwen4-GDN-WY4-03] forbidden intra-kernel global debug_barrier in qwen4_exp_ops.py | "
        "why: CTA barriers do not guarantee cross-warp global L1 coherence on PPU | "
        "Fix: separate producer and consumer stages into distinct kernel launches."
    )

    # Ratchet: single-read sliding-window conv1d (BC=256), Stage-2 W=8, RMSNorm-Gated W=2, MoE prep W=2
    assert "conv_tiled_bc = 256 if (conv_dim % 256 == 0) else 128" in ops_src
    assert "prep_warps = 2 if (num_global_experts <= 256 and shared_inter_local <= 256) else 4" in ops_src
    assert "gh_real, gh_pad, bn_blks, sp_stages = 8, 8, 8, 1" in ops_src
    assert "DENSE_ONLY=True," in ops_src
    assert "elif n_rows == 4096 and self.n_q_heads_local % 8 == 0:" in sail_src
    assert "8192," in sail_src and "1024," in sail_src and "2048," in sail_src


def test_mixed_prefill_reuses_aligned_absolute_offsets() -> None:
    runner = ast.parse(QWEN4_SAIL_PATH.read_text(encoding="utf-8"))
    ops_path = MODELS_DIR.parent / "kernels_sail" / "qwen4_exp_ops.py"
    ops = ast.parse(ops_path.read_text(encoding="utf-8"))
    copies = [
        ast.unparse(node)
        for node in ast.walk(runner)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "long_starts.copy_"
    ]
    assert copies == ["long_starts.copy_(self.query_start_loc_gpu[n_short_s:num_seqs + 1])"], (
        "[XEngine-SAIL-Mixed-01] stage absolute suffix offsets once per step "
        "| rebasing shifts rows and int32 slices change Triton alignment "
        "| Fix: copy the suffix including its terminal offset to long_starts."
    )
    assert "qsl_long = mixed_split.long_query_start_loc" in ast.unparse(ops), (
        "[XEngine-SAIL-Mixed-02] GDN must consume aligned suffix offsets "
        "| a misaligned suffix causes JIT compilation during serving "
        "| Fix: reuse the staged offsets shared with QSA."
    )


def test_apc_prefill_warms_short_gdn_paths_before_serving() -> None:
    tree = ast.parse(QWEN4_SAIL_PATH.read_text(encoding="utf-8"))
    warmup = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_warmup_prefill_kernels"
    )
    cases = [
        node.body.elts
        for node in ast.walk(warmup)
        if isinstance(node, ast.IfExp) and isinstance(node.body, ast.Tuple)
        and node.body.elts and ast.unparse(node.body.elts[-1]) == "n_rows"
    ]
    assert any(
        any(isinstance(x, ast.Constant) and 0 < x.value < 64 for x in sizes)
        and any(isinstance(x, ast.Constant) and 64 < x.value <= 192 for x in sizes)
        for sizes in cases
    ) and any(
        isinstance(call, ast.Call)
        and ast.unparse(call.func) == "qwen4_linear_attn_prefill_varlen"
        and ast.unparse(call.args[0]) == "qkvzba[:warm_rows]"
        and any(
            kw.arg == "max_seq_len" and ast.unparse(kw.value) == "warm_rows"
            for kw in call.keywords
        )
        for call in ast.walk(warmup)
    ), (
        "[XEngine-SAIL-APC-01] warm both short suffix paths "
        "| a prefix hit can leave fewer than four GDN chunks "
        "| Fix: exercise scalar and single-kernel WY paths before the regular warmup."
    )


def test_mtp_page_table_snapshot_reuses_preallocated_active_slot_buffer() -> None:
    sail_src = QWEN4_SAIL_PATH.read_text(encoding="utf-8")
    mtp_src = QWEN4_MTP_SAIL_PATH.read_text(encoding="utf-8")
    assert "self._mtp_pt_buf = np.full(" in sail_src
    assert "pt_np[:, :mtp_active_pages].copy()" not in sail_src, (
        "[XEngine-SAIL-MTP-PT-01] avoid full-table per-step page-table heap copy in launch() "
        "| copying all rows allocates/frees ~1 MB per step across 8 ranks at 60K context "
        "| Fix: copy only active mtp_slots into preallocated double-buffered self._mtp_pt_buf."
    )
    assert "mtp_pt_view[mtp_slots] = pt_np[mtp_slots, :mtp_active_pages]" in sail_src
    assert "class _PackedH2DSlab:" in sail_src
    assert "self._vg_slab.copy_to_device()" in sail_src
    assert "self._rb_slab.copy_to_device()" in sail_src
    assert "self._full_slab.copy_to_device()" in mtp_src
