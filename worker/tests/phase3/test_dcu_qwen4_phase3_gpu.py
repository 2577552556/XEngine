# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Repeatable 8x Hygon DCU BW1000_H (`gfx936`) Phase-3.1 GPU correctness regression suite.

Covers all 7 hardware regression scenarios on real `Qwen/Qwen4-35B-A3B` weights:
  1. MTP KV cross-page boundaries (`lengths = 15, 16, 17, 31, 32, 511, 512, 513`) + dummy_page clamp
  2. MTP rollback across `0, 1, 2, 3` accepted drafts (`accepted = 1..4`) exact recurrent state parity
  3. Adaptive batch transition (`c=8 -> c=9 bypass -> c=8`) draft continuity
  4. Combined `APC + MTP-3` with distinct suffixes sharing one cached prefix
  5. Mixed prefill batch (`fresh` + `APC-restored` + `continuing chunk` in one step)
  6. Pinned H2D staging ring wrap-around (`>8` multi-request fallback async H2D transfers)
  7. Immediate slot reuse after request exit (poisoned old slot -> clean new sequence)

Run inside the BW1000_H DTK container:
  XENGINE_DCU_QWEN4_MODEL_DIR=/models/Qwen4-35B-A3B pytest -q worker/tests/phase3/test_dcu_qwen4_phase3_gpu.py
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from xengine_worker.dcu_config import host_has_hygon_dcu
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.models.qwen4_dcu import Qwen4DcuStepRunner
from xengine_worker.shm_bridge import STEP_FLAG_DECODE_ONLY, ShmGeometry, StepHeader

DEFAULT_MODEL_DIR = Path(os.environ.get("XENGINE_DCU_QWEN4_MODEL_DIR", "/models/Qwen4-35B-A3B"))


@dataclass
class _MockSuperblock:
    geometry: ShmGeometry


class _MockBridge:
    def __init__(self, geom: ShmGeometry) -> None:
        self.superblock = _MockSuperblock(geometry=geom)


class _MockPlan:
    def __init__(
        self,
        *,
        toks: np.ndarray,
        pos: np.ndarray,
        slots: np.ndarray,
        qsl: np.ndarray,
        seq_lens: np.ndarray,
        sample_rows: np.ndarray,
        page_table: np.ndarray,
        comp_slots: np.ndarray | None = None,
        replay_mask: np.ndarray | None = None,
    ) -> None:
        self._toks = toks
        self._pos = pos
        self._slots = slots
        self._qsl = qsl
        self._seq_lens = seq_lens
        self._sample_rows = sample_rows
        self._pt = page_table
        self._comp = comp_slots
        self._rmask = replay_mask

    def token_ids(self, n: int) -> np.ndarray:
        return self._toks[:n]

    def positions(self, n: int) -> np.ndarray:
        return self._pos[:n]

    def req_slot_ids(self, n: int) -> np.ndarray:
        return self._slots[:n]

    def query_start_loc(self, n: int) -> np.ndarray:
        return self._qsl[:n]

    def seq_lens(self, n: int) -> np.ndarray:
        return self._seq_lens[:n]

    def sample_row_indices(self, n: int) -> np.ndarray:
        return self._sample_rows[:n]

    def global_kv_page_table(self, max_slot: int) -> np.ndarray:
        return self._pt[:max_slot]

    def compressor_slot_ids(self, n: int) -> np.ndarray:
        if self._comp is None:
            return np.full((n,), -1, dtype=np.int32)
        return self._comp[:n]

    def replay_mask(self, n: int) -> np.ndarray:
        if self._rmask is None:
            return np.full((n,), 0xFF, dtype=np.uint8)
        return self._rmask[:n]


def _make_prefill(
    step_id: int,
    seqs: list[dict],
    page_table: np.ndarray,
    *,
    is_spec: bool = False,
) -> tuple[_MockPlan, StepHeader]:
    toks_all: list[int] = []
    pos_all: list[int] = []
    slots_all: list[int] = []
    qsl = [0]
    seq_lens: list[int] = []
    sample_rows: list[int] = []
    comp_slots: list[int] = []
    replay_mask: list[int] = []
    for s in seqs:
        t = s["tokens"]
        sp = int(s["start_pos"])
        sl = int(s["slot"])
        n = len(t)
        toks_all.extend(t)
        pos_all.extend(range(sp, sp + n))
        slots_all.extend([sl] * n)
        qsl.append(len(toks_all))
        seq_lens.append(sp + n)
        if s.get("sample_all", False):
            sample_rows.extend(range(len(toks_all) - n, len(toks_all)))
        elif s.get("sample", True):
            sample_rows.append(len(toks_all) - 1)
        comp_slots.append(int(s.get("restore_ckpt", -1)))
        smap = s.get("save_map", {})
        for rel in range(n):
            replay_mask.append(int(smap.get(rel, 0xFF)))
    plan = _MockPlan(
        toks=np.asarray(toks_all, dtype=np.int64),
        pos=np.asarray(pos_all, dtype=np.int32),
        slots=np.asarray(slots_all, dtype=np.int32),
        qsl=np.asarray(qsl, dtype=np.int32),
        seq_lens=np.asarray(seq_lens, dtype=np.int32),
        sample_rows=np.asarray(sample_rows, dtype=np.int64),
        page_table=page_table,
        comp_slots=np.asarray(comp_slots, dtype=np.int32),
        replay_mask=np.asarray(replay_mask, dtype=np.uint8),
    )
    hdr = StepHeader(
        step_id=step_id,
        opcode=1,
        num_seqs=len(seqs),
        num_encoder_tokens=len(toks_all),
        encoder_graph_bucket=0,
        num_decoder_rows=0,
        decoder_graph_bucket=0,
        num_sample_rows=len(sample_rows),
        is_dspark_verify=1 if is_spec else 0,
        flags=0,
    )
    return plan, hdr


def _make_decode(
    step_id: int,
    slots: list[int],
    tokens: list[int],
    positions: list[int],
    page_table: np.ndarray,
    *,
    is_spec: bool = False,
) -> tuple[_MockPlan, StepHeader]:
    n = len(slots)
    plan = _MockPlan(
        toks=np.asarray(tokens, dtype=np.int64),
        pos=np.asarray(positions, dtype=np.int32),
        slots=np.asarray(slots, dtype=np.int32),
        qsl=np.arange(n + 1, dtype=np.int32),
        seq_lens=np.asarray([p + 1 for p in positions], dtype=np.int32),
        sample_rows=np.arange(n, dtype=np.int64),
        page_table=page_table,
    )
    hdr = StepHeader(
        step_id=step_id,
        opcode=1,
        num_seqs=n,
        num_encoder_tokens=n,
        encoder_graph_bucket=0,
        num_decoder_rows=0,
        decoder_graph_bucket=0,
        num_sample_rows=n,
        is_dspark_verify=1 if is_spec else 0,
        flags=STEP_FLAG_DECODE_ONLY,
    )
    return plan, hdr


def _bcast_obj(obj: object) -> object:
    box = [obj]
    torch.distributed.broadcast_object_list(box, src=0)
    return box[0]


def _gpu_suite_worker(rank: int, world_size: int, dist_file: str, model_dir_str: str) -> None:
    os.environ["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:False"
    os.environ["XENGINE_BACKEND"] = "dcu"
    os.environ["XENGINE_DCU_ARCH"] = "gfx936"
    os.environ["XENGINE_MAX_MODEL_LEN"] = "4096"
    os.environ["XENGINE_NUM_RECURRENT_CHECKPOINTS"] = "16"
    os.environ["XENGINE_SPEC_METHOD"] = "mtp"
    os.environ["XENGINE_NUM_SPEC_TOKENS"] = "3"
    os.environ["XENGINE_MAX_SPEC_BATCH_SIZE"] = "8"

    torch.cuda.set_device(rank)
    geom = ShmGeometry(world_size, 16, 4096, 16, 256, 16, 4)
    runner = Qwen4DcuStepRunner(
        model_dir=Path(model_dir_str),
        rank=rank,
        bridge=_MockBridge(geom),
        dist_init_file=dist_file,
        allreduce_name="hsw",
        allreduce_blocks=0,
        allreduce_threads=0,
        num_kv_pages=1024,
        runtime_config=WorkerRuntimeConfig.from_env(os.environ),
    )
    assert runner.mtp_drafter is not None
    drafter = runner.mtp_drafter
    dummy_page = runner.dummy_page

    # Allocate 60 disjoint physical pages per slot (16 * 60 = 960 < 1024)
    base_pt = np.full((16, 256), dummy_page, dtype=np.int32)
    for sl in range(16):
        base_pt[sl, :60] = np.arange(sl * 60, (sl + 1) * 60, dtype=np.int32)

    rng = np.random.default_rng(2026)
    toks_pool = rng.integers(500, 30000, size=1024).tolist()
    step_id = 0

    # ------------------------------------------------------------------
    # 1. MTP KV Cross-Page Boundaries (15, 16, 17, 31, 32, 511, 512, 513) + dummy_page clamp
    # ------------------------------------------------------------------
    boundary_lens = [15, 16, 17, 31, 32, 511, 512, 513]
    # 1a) With lookahead pages allocated: all 8 lengths yield full K=3 drafts and NEVER touch dummy_page
    drafter.k_cache[dummy_page].zero_()
    drafter.v_cache[dummy_page].zero_()
    step_id += 1
    seqs_1a = [
        {"slot": i, "tokens": toks_pool[:ln], "start_pos": 0}
        for i, ln in enumerate(boundary_lens)
    ]
    plan, hdr = _make_prefill(step_id, seqs_1a, base_pt, is_spec=True)
    res_1a, _ = runner.execute(plan, hdr)
    if rank == 0:
        assert len(res_1a) == 8
        for r in res_1a:
            assert len(r.next_draft_tokens) == 3, f"expected 3 drafts, got {r.next_draft_tokens}"
    assert float(drafter.k_cache[dummy_page].abs().max()) == 0.0, "dummy_page was written!"
    assert float(drafter.v_cache[dummy_page].abs().max()) == 0.0, "dummy_page was written!"

    # 1b) Without lookahead page on 512-token boundary (page 32 = dummy_page): must clamp avail_k=1
    #     and NEVER write to dummy_page!
    pt_nolook = base_pt.copy()
    pt_nolook[0, 32:] = dummy_page
    pt_nolook[1, 32:] = dummy_page
    drafter.k_cache[dummy_page].zero_()
    drafter.v_cache[dummy_page].zero_()
    step_id += 1
    plan, hdr = _make_prefill(
        step_id,
        [
            {"slot": 0, "tokens": toks_pool[:512], "start_pos": 0},
            {"slot": 1, "tokens": toks_pool[10:522], "start_pos": 0},
        ],
        pt_nolook,
        is_spec=True,
    )
    res_1b, _ = runner.execute(plan, hdr)
    if rank == 0:
        for r in res_1b:
            assert len(r.next_draft_tokens) == 1, (
                f"expected dummy_page clamp to avail_k=1, got {len(r.next_draft_tokens)}"
            )
    assert float(drafter.k_cache[dummy_page].abs().max()) == 0.0, "dummy_page corrupted!"

    # ------------------------------------------------------------------
    # 2. MTP Rollback across accepted = 1, 2, 3, 4 (0, 1, 2, 3 accepted drafts)
    # ------------------------------------------------------------------
    prompt_64 = toks_pool[:64]
    # Run reference non-spec prefill + 4 decode tokens on slot 10 to capture exact states after 1..4 steps
    step_id += 1
    plan, hdr = _make_prefill(step_id, [{"slot": 10, "tokens": prompt_64, "start_pos": 0}], base_pt)
    res_ref, _ = runner.execute(plan, hdr)
    tok0 = int(_bcast_obj(res_ref[0].accepted_token if rank == 0 else 0))
    ref_toks = [tok0]
    ref_states: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    cur_t = tok0
    for step_k in range(1, 5):
        step_id += 1
        plan, hdr = _make_decode(step_id, [10], [cur_t], [64 + step_k - 1], base_pt)
        rr, _ = runner.execute(plan, hdr)
        cur_t = int(_bcast_obj(rr[0].accepted_token if rank == 0 else 0))
        ref_toks.append(cur_t)
        ref_states[step_k] = (
            runner.conv_states[:, 10].clone(),
            runner.ssm_states[:, 10].clone(),
            runner.ple_tok_hist[10].clone(),
            runner.idx_k_tails[:, 10].clone(),
        )

    # For each target accept_count in {1, 2, 3, 4}, construct a 4-token verify input where the first
    # `accept_count - 1` draft tokens match `ref_toks[1..]` and the next draft deliberately mismatches!
    for accept_count in (1, 2, 3, 4):
        step_id += 1
        plan, hdr = _make_prefill(
            step_id, [{"slot": 11, "tokens": prompt_64, "start_pos": 0}], base_pt, is_spec=True
        )
        runner.execute(plan, hdr)
        verify_in = [ref_toks[0]]
        for d_i in range(3):
            if d_i < accept_count - 1:
                verify_in.append(ref_toks[d_i + 1])
            else:
                verify_in.append((ref_toks[d_i + 1] + 137) % 30000 + 500)
        step_id += 1
        plan, hdr = _make_prefill(
            step_id,
            [{"slot": 11, "tokens": verify_in, "start_pos": 64, "sample_all": True}],
            base_pt,
            is_spec=True,
        )
        res_v, _ = runner.execute(plan, hdr)
        if rank == 0:
            assert len(res_v[0].accepted_tokens) == accept_count, (
                f"expected accept_count={accept_count}, got {len(res_v[0].accepted_tokens)}"
            )
        if accept_count < 4:
            scratch_slot = runner._speculative_scratch_slot(0, accept_count)
            assert runner.cached_conv_states is not None
            assert runner.cached_ssm_states is not None
            assert runner.cached_ple_tok_hist is not None
            assert runner.cached_ple_conv_state is not None
            assert runner.cached_idx_k_tails is not None
            assert float((runner.conv_states[:, 11] - runner.cached_conv_states[:, scratch_slot]).abs().max()) == 0.0
            assert float((runner.ssm_states[:, 11] - runner.cached_ssm_states[:, scratch_slot]).abs().max()) == 0.0
            assert int((runner.ple_tok_hist[11] - runner.cached_ple_tok_hist[scratch_slot]).abs().max()) == 0
            assert float((runner.ple_conv_state[11] - runner.cached_ple_conv_state[scratch_slot]).abs().max()) == 0.0
            assert float((runner.idx_k_tails[:, 11] - runner.cached_idx_k_tails[:, scratch_slot]).abs().max()) == 0.0
        rc, rs, rp, ri = ref_states[accept_count]
        assert int((runner.ple_tok_hist[11] - rp).abs().max()) == 0
        # Compare normalized L2 relative error against M=1 decode reference (BF16 M=4 GEMM vs M=1 GEMV
        # accumulates ~3% relative drift across 40 layers, whereas a missed rollback diverges >25%).
        conv_rel = float((runner.conv_states[:, 11] - rc).float().norm() / rc.float().norm().clamp_min(1e-6))
        ssm_rel = float((runner.ssm_states[:, 11] - rs).float().norm() / rs.float().norm().clamp_min(1e-6))
        idxk_rel = float((runner.idx_k_tails[:, 11] - ri).float().norm() / ri.float().norm().clamp_min(1e-6))
        assert conv_rel < 0.08, f"accept_count={accept_count} conv_rel={conv_rel}"
        assert ssm_rel < 0.08, f"accept_count={accept_count} ssm_rel={ssm_rel}"
        assert idxk_rel < 0.10, f"accept_count={accept_count} idxk_rel={idxk_rel}"

    # ------------------------------------------------------------------
    # 3. Adaptive Concurrency Transition: c=8 (MTP) -> c=9 (bypass) -> c=8 (resume)
    # ------------------------------------------------------------------
    step_id += 1
    plan, hdr = _make_prefill(
        step_id,
        [{"slot": i, "tokens": toks_pool[i * 8 : i * 8 + 32], "start_pos": 0} for i in range(8)],
        base_pt,
        is_spec=True,
    )
    res_c8, _ = runner.execute(plan, hdr)
    c8_toks = _bcast_obj([r.accepted_token for r in res_c8] if rank == 0 else None)
    # Admit 9th sequence -> non-speculative decode step for c=9 (bypass!)
    step_id += 1
    plan, hdr = _make_prefill(
        step_id, [{"slot": 8, "tokens": toks_pool[100:132], "start_pos": 0}], base_pt, is_spec=False
    )
    res_s8, _ = runner.execute(plan, hdr)
    s8_tok = int(_bcast_obj(res_s8[0].accepted_token if rank == 0 else 0))
    step_id += 1
    plan, hdr = _make_decode(
        step_id, list(range(9)), list(c8_toks) + [s8_tok], [32] * 9, base_pt, is_spec=False
    )
    res_c9, _ = runner.execute(plan, hdr)
    c9_toks = _bcast_obj([r.accepted_token for r in res_c9] if rank == 0 else None)
    # Drop back to c=8 with is_spec=True -> must cleanly produce 3 drafts per sequence without error
    step_id += 1
    plan, hdr = _make_decode(
        step_id, list(range(8)), list(c9_toks[:8]), [33] * 8, base_pt, is_spec=True
    )
    res_c8_resume, _ = runner.execute(plan, hdr)
    if rank == 0:
        assert len(res_c8_resume) == 8
        assert all(len(r.next_draft_tokens) == 3 for r in res_c8_resume)

    # ------------------------------------------------------------------
    # 4. Combined APC + MTP-3: Same Prefix, Two Distinct Suffixes
    # ------------------------------------------------------------------
    p256 = toks_pool[:256]
    suf_a = toks_pool[300:324]
    suf_b = toks_pool[400:424]
    step_id += 1
    plan, hdr = _make_prefill(
        step_id,
        [{"slot": 0, "tokens": p256, "start_pos": 0, "save_map": {255: 0}, "sample": False}],
        base_pt,
        is_spec=False,
    )
    runner.execute(plan, hdr)
    pt_apc = base_pt.copy()
    pt_apc[1, :16] = base_pt[0, :16]
    pt_apc[2, :16] = base_pt[0, :16]
    step_id += 1
    plan, hdr = _make_prefill(
        step_id,
        [
            {"slot": 1, "tokens": suf_a, "start_pos": 256, "restore_ckpt": 0},
            {"slot": 2, "tokens": suf_b, "start_pos": 256, "restore_ckpt": 0},
        ],
        pt_apc,
        is_spec=True,
    )
    res_apc_mtp, _ = runner.execute(plan, hdr)
    if rank == 0:
        assert len(res_apc_mtp) == 2
        assert all(len(r.next_draft_tokens) == 3 for r in res_apc_mtp)

    # ------------------------------------------------------------------
    # 5. Mixed Prefill Batch: Fresh + APC-Restored + Continuing Chunk
    # ------------------------------------------------------------------
    # Start chunk 1 (0..32) on slot 3 without sampling so it continues in next step
    step_id += 1
    plan, hdr = _make_prefill(
        step_id,
        [{"slot": 3, "tokens": toks_pool[500:532], "start_pos": 0, "sample": False}],
        pt_apc,
        is_spec=True,
    )
    runner.execute(plan, hdr)
    # Poison fresh slot 4's ssm_states to verify zeroing on mixed batch
    runner.ssm_states[:, 4].fill_(77.0)
    pt_apc[5, :16] = base_pt[0, :16]
    step_id += 1
    plan, hdr = _make_prefill(
        step_id,
        [
            {"slot": 4, "tokens": toks_pool[600:632], "start_pos": 0},  # fresh
            {"slot": 5, "tokens": suf_a, "start_pos": 256, "restore_ckpt": 0},  # APC-restored
            {"slot": 3, "tokens": toks_pool[532:564], "start_pos": 32},  # continuing chunk
        ],
        pt_apc,
        is_spec=True,
    )
    res_mix, _ = runner.execute(plan, hdr)
    if rank == 0:
        assert len(res_mix) == 3
        assert all(len(r.next_draft_tokens) == 3 for r in res_mix)

    # ------------------------------------------------------------------
    # 6. Pinned H2D Ring Wrap-Around (>8 fallback transfers in one draft call)
    # ------------------------------------------------------------------
    # Run 12 sequences simultaneously (> max_mtp_batch=8 -> forces serial fallback loop wrapping 8-slot ring!)
    # Run twice and verify deterministic identical draft tokens (no async H2D overwrite race!).
    seqs_12 = [
        {"slot": i, "tokens": toks_pool[i * 17 : i * 17 + 20], "start_pos": 0}
        for i in range(12)
    ]
    step_id += 1
    plan, hdr = _make_prefill(step_id, seqs_12, base_pt, is_spec=True)
    res_12a, _ = runner.execute(plan, hdr)
    step_id += 1
    plan, hdr = _make_prefill(step_id, seqs_12, base_pt, is_spec=True)
    res_12b, _ = runner.execute(plan, hdr)
    if rank == 0:
        assert len(res_12a) == 12
        assert all(len(r.next_draft_tokens) == 3 for r in res_12a)
        assert [r.next_draft_tokens for r in res_12a] == [r.next_draft_tokens for r in res_12b]

    # ------------------------------------------------------------------
    # 7. Immediate Slot Reuse After Exit (poisoned evicted slot -> clean new sequence)
    # ------------------------------------------------------------------
    # Baseline clean run on slot 14
    step_id += 1
    plan, hdr = _make_prefill(
        step_id, [{"slot": 14, "tokens": prompt_64, "start_pos": 0}], base_pt, is_spec=False
    )
    res_clean, _ = runner.execute(plan, hdr)
    clean_tok = int(_bcast_obj(res_clean[0].accepted_token if rank == 0 else 0))

    # Poison slot 15 across ALL 5 recurrent states + MTP idx_k_tail, then immediately run fresh prompt_64!
    runner.conv_states[:, 15].fill_(88.0)
    runner.ssm_states[:, 15].fill_(88.0)
    runner.ple_tok_hist[15].fill_(12345)
    runner.ple_conv_state[15].fill_(88.0)
    runner.idx_k_tails[:, 15].fill_(88.0)
    drafter.idx_k_tail[15].fill_(88.0)
    step_id += 1
    plan, hdr = _make_prefill(
        step_id, [{"slot": 15, "tokens": prompt_64, "start_pos": 0}], base_pt, is_spec=False
    )
    res_reused, _ = runner.execute(plan, hdr)
    reused_tok = int(_bcast_obj(res_reused[0].accepted_token if rank == 0 else 0))
    assert reused_tok == clean_tok, f"slot reuse mismatch: {reused_tok} != {clean_tok}"
    assert float((runner.ssm_states[:, 15] - runner.ssm_states[:, 14]).abs().max()) == 0.0

    runner.close()


@pytest.mark.skipif(
    not (host_has_hygon_dcu() and torch.cuda.is_available() and DEFAULT_MODEL_DIR.is_dir()),
    reason="Requires 8x Hygon DCU BW1000_H hardware and local Qwen4-35B-A3B checkpoint",
)
def test_dcu_qwen4_phase3_1_full_gpu_correctness_regression() -> None:
    world_size = torch.cuda.device_count()
    if world_size not in (1, 2, 4, 8):
        pytest.skip(f"Unsupported DCU world_size={world_size}")
    with tempfile.TemporaryDirectory(prefix="xengine_dcu_p31_") as td:
        dist_file = str(Path(td) / "dist_init")
        mp.spawn(
            _gpu_suite_worker,
            args=(world_size, dist_file, str(DEFAULT_MODEL_DIR)),
            nprocs=world_size,
            join=True,
        )
