"""Unit tests for stochastic speculative verification (T > 0) CUDA Graph and eager paths."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

MODELS_DIR = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"


def test_sm120_and_sail_wire_stochastic_verify_sampling() -> None:
    """Both SM120 and SAIL DeepSeek-V4.1 runners must wire stochastic verify graph + sampler."""
    for fname in ("deepseek_v41_sm120.py", "deepseek_v41_sail.py"):
        src = (MODELS_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        assert tree is not None
        assert "stage_and_sample_stochastic_verify_logits" in src, f"{fname} missing verify sampler"
        assert "def _apply_stochastic_verify_sampling(" in src, f"{fname} missing helper"
        assert "can_stochastic_verify" in src, f"{fname} missing stochastic verify graph gate"
        assert "max_spec_batch_size" in src, f"{fname} should bound _max_samp_rows by max_spec_batch_size"
        assert "and not is_sampling" not in src, f"{fname} still blocks verify graphs on is_sampling"

    hy4_src = (MODELS_DIR / "hy4_flash_sm120.py").read_text(encoding="utf-8")
    assert ast.parse(hy4_src, filename="hy4_flash_sm120.py") is not None
    assert "def _apply_stochastic_verify_sampling(" in hy4_src
    assert "self._apply_stochastic_verify_sampling(" in hy4_src


def test_stage_and_sample_stochastic_verify_logits_expands_per_seq_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.models._deepseek_v41_common import (
        stage_and_sample_stochastic_verify_logits,
    )

    captured: dict[str, object] = {}

    def _fake_sample_tp8_logits(logits, **kwargs):
        captured["temperatures"] = kwargs["temperatures"].clone()
        captured["top_p"] = kwargs["top_p"].clone()
        captured["top_k"] = kwargs["top_k"].clone()
        captured["rng_seeds"] = kwargs["rng_seeds"].clone()
        captured["no_truncation_hint"] = kwargs["no_truncation_hint"]
        captured["max_top_k_hint"] = kwargs["max_top_k_hint"]
        n = int(logits.shape[0])
        sampled = torch.arange(100, 100 + n, dtype=torch.int32)
        ru = torch.arange(200, 200 + n, dtype=torch.int32)
        lps = torch.full((n,), -0.5, dtype=torch.float32)
        ru_lps = torch.full((n,), -1.5, dtype=torch.float32)
        return sampled, lps, ru, ru_lps

    import xengine_worker.sampler as sampler_mod

    monkeypatch.setattr(sampler_mod, "sample_tp8_logits", _fake_sample_tp8_logits)

    # 2 sequences with ragged verify lengths [4, 2] -> total_tokens = 6.
    # Scheduler stages only `num_seqs = 2` entries (not 6).
    plan = SimpleNamespace(
        temperatures=lambda n: np.array([0.7, 0.3], dtype=np.float32)[:n],
        top_p=lambda n: np.array([0.9, 0.8], dtype=np.float32)[:n],
        top_k=lambda n: np.array([40, 20], dtype=np.int32)[:n],
        rng_seeds=lambda n: np.array([123456789, 987654321], dtype=np.int64)[:n],
    )
    max_samp = 16
    temp_cpu = torch.zeros(max_samp, dtype=torch.float32)
    top_p_cpu = torch.ones(max_samp, dtype=torch.float32)
    top_k_cpu = torch.zeros(max_samp, dtype=torch.int32)
    seed_cpu = torch.zeros(max_samp, dtype=torch.int64)
    out_tok = torch.zeros((max_samp, 2), dtype=torch.int32)
    out_lp = torch.zeros((max_samp, 2), dtype=torch.int32)

    stage_and_sample_stochastic_verify_logits(
        plan=plan,
        logits=torch.zeros((6, 32), dtype=torch.bfloat16),
        num_seqs=2,
        q_start_np=np.array([0, 4, 6], dtype=np.int32),
        total_tokens=6,
        vocab_size=32,
        world_size=1,
        tp_group=None,
        temp_np=temp_cpu.numpy(),
        top_p_np=top_p_cpu.numpy(),
        top_k_np=top_k_cpu.numpy(),
        seed_np=seed_cpu.numpy(),
        temp_cpu=temp_cpu,
        top_p_cpu=top_p_cpu,
        top_k_cpu=top_k_cpu,
        seed_cpu=seed_cpu,
        temp_gpu=torch.zeros(max_samp, dtype=torch.float32),
        top_p_gpu=torch.ones(max_samp, dtype=torch.float32),
        top_k_gpu=torch.zeros(max_samp, dtype=torch.int32),
        seed_gpu=torch.zeros(max_samp, dtype=torch.int64),
        out_tokens_gpu=out_tok,
        out_logprobs_gpu=out_lp,
    )

    temps = captured["temperatures"].tolist()
    assert temps == pytest.approx([0.7, 0.7, 0.7, 0.7, 0.3, 0.3])
    assert captured["top_p"].tolist() == pytest.approx([0.9, 0.9, 0.9, 0.9, 0.8, 0.8])
    assert captured["top_k"].tolist() == [40, 40, 40, 40, 20, 20]
    seeds = captured["rng_seeds"].tolist()
    assert seeds[0] == 123456789
    assert seeds[4] == 987654321
    # Per-row SplitMix64 seeds within each sequence must all be distinct.
    assert len(set(seeds[:4])) == 4
    assert len(set(seeds[4:6])) == 2
    assert captured["no_truncation_hint"] is False
    assert captured["max_top_k_hint"] == 40
    assert out_tok[:6, 0].tolist() == [100, 101, 102, 103, 104, 105]
    assert out_tok[:6, 1].tolist() == [200, 201, 202, 203, 204, 205]


def _build_stub_sm120_runner(torch, *, width: int = 6, max_seqs: int = 4):
    """Build a minimal CPU-only DeepSeekV41Sm120StepRunner instance to exercise launch()."""
    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner

    runner = object.__new__(DeepSeekV41Sm120StepRunner)
    max_rows = 64
    bt_width = 4
    vpr = 16
    hidden = 8
    runner.device = torch.device("cpu")
    runner.rank = 0
    runner.is_result_rank = True
    runner.world_size = 1
    runner.vocab_size = vpr
    runner.vocab_per_rank = vpr
    runner.hidden_size = hidden
    runner.max_seqs = max_seqs
    runner.max_step_tokens = max_rows
    runner.max_model_len = 4096
    runner.bt_width = bt_width
    runner.num_spec_tokens = width - 1
    runner.spec_method = "dspark"
    runner.dspark_enabled = True
    runner.decode_graph_max_seq_len = 4096
    runner.long_decode_graph_max_seq_len = 4096
    runner.all_keys_bound = 1024
    runner.max_graph_bucket = max_seqs
    runner._max_samp_rows = 64
    runner._step_parity = 0
    runner._swa_pool = None
    runner._dummy_seq_id = max_seqs
    runner._slot_mm_fresh = set()
    runner._slot_mm_states = {}
    runner.tail_budget = 0
    runner.tail_graphs = {}
    runner.tail_seen = set()
    runner.tail_recent = []
    runner.decode_graphs = {}
    runner.all_keys_graphs = {}
    runner.long_decode_tiers = []
    runner.prefill_graph_tiers = []
    runner.long_verify_tiers = []
    runner.runtime_config = SimpleNamespace(
        enable_fused_spec_graph=True,
        dsv41_stable_prefill=False,
        dsv41_pxb_prefill=False,
    )
    runner.exec_auditor = SimpleNamespace(record_graph_step=MagicMock())
    runner._h2d_done_event = SimpleNamespace(synchronize=MagicMock(), record=MagicMock())
    runner.start_events = [SimpleNamespace(record=MagicMock()), SimpleNamespace(record=MagicMock())]
    runner.end_events = [SimpleNamespace(record=MagicMock()), SimpleNamespace(record=MagicMock())]

    # Static buffers
    runner.mla_bt_cpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.mla_bt_gpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.swa_bt_cpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.swa_bt_gpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.lookback_cpu = torch.full((max_seqs + 1, 3), -1, dtype=torch.int32)
    runner.lookback_gpu = torch.full((max_seqs + 1, 3), -1, dtype=torch.int32)
    runner.token_ids_cpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.token_ids_gpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.positions_cpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.positions_gpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.row_seq_ids_cpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.row_seq_ids_gpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.row_comp_slots_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.row_comp_slots_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.swa_write_slots_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.swa_write_slots_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.mla_write_pages_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.mla_write_pages_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.query_start_loc_cpu = torch.zeros((max_seqs + 1,), dtype=torch.int32)
    runner.query_start_loc_gpu = torch.zeros((max_seqs + 1,), dtype=torch.int32)
    runner.sample_rows_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.sample_rows_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner._verify_real_rows_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner._verify_real_rows_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.logits_bf16_buf = torch.arange(max_rows * vpr, dtype=torch.bfloat16).view(max_rows, vpr)
    runner.out_tokens_gpu = torch.zeros((max_rows, 2), dtype=torch.int32)
    runner.out_logprobs_gpu = torch.zeros((max_rows, 2), dtype=torch.int32)
    runner.out_tokens_cpu = torch.zeros((2, max_rows, 2), dtype=torch.int32)
    runner.out_logprobs_cpu = torch.zeros((2, max_rows, 2), dtype=torch.int32)
    runner.dspark_main_x_buf = torch.arange(max_rows * hidden, dtype=torch.bfloat16).view(
        max_rows, hidden
    )

    vg = MagicMock()
    runner.verify_graphs = {1: vg, 2: vg}
    runner.verify_graph_main_x = {1: runner.dspark_main_x_buf[:width], 2: runner.dspark_main_x_buf[: 2 * width]}

    fused_g = MagicMock()
    runner.dspark_drafter = SimpleNamespace(
        has_fused_post_verify_graph=lambda b: b in (1, 2),
        post_verify_draft_graphs={1: fused_g, 2: fused_g},
        spec_seq_meta_cpu=torch.zeros((max_seqs, 2), dtype=torch.int64),
        spec_seq_meta_gpu=torch.zeros((max_seqs, 2), dtype=torch.int64),
        spec_acc_lens_cpu=torch.zeros((2, max_seqs), dtype=torch.int32),
        spec_acc_lens_gpu=torch.zeros((max_seqs,), dtype=torch.int32),
        draft_out_tokens_pinned=torch.zeros((2, width - 1, max_seqs), dtype=torch.int32),
        draft_out_tokens_gpu=torch.zeros((width - 1, max_seqs, 2), dtype=torch.int32),
    )
    return runner, vg, fused_g


def _make_plan_and_header(q_lens: list[int], flags: int):
    num_seqs = len(q_lens)
    total = sum(q_lens)
    qsl = np.zeros(num_seqs + 1, dtype=np.int32)
    qsl[1:] = np.cumsum(q_lens)
    tok = np.arange(10, 10 + total, dtype=np.int32)
    pos = np.concatenate([np.arange(100, 100 + ql, dtype=np.int32) for ql in q_lens])
    slots = np.concatenate([np.full(ql, i, dtype=np.int32) for i, ql in enumerate(q_lens)])
    seq_lens = np.array([100 + ql for ql in q_lens], dtype=np.int32)
    sample_rows = np.arange(total, dtype=np.int32)
    pt = np.zeros((num_seqs + 1, 4), dtype=np.int32)
    plan = SimpleNamespace(
        token_ids=lambda n: tok[:n],
        positions=lambda n: pos[:n],
        req_slot_ids=lambda n: slots[:n],
        query_start_loc=lambda n: qsl[:n],
        seq_lens=lambda n: seq_lens[:n],
        sample_row_indices=lambda n: sample_rows[:n],
        engram_prev_window=lambda n: np.full((n, 3), -1, dtype=np.int32),
        global_kv_page_table=lambda n: pt[:n],
    )
    header = SimpleNamespace(
        step_id=0,
        num_encoder_tokens=total,
        num_decoder_rows=total,
        num_seqs=num_seqs,
        num_sample_rows=total,
        is_dspark_verify=1,
        flags=flags,
    )
    return plan, header


def test_sm120_uniform_stochastic_verify_uses_verify_and_fused_graphs() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, vg, fused_g = _build_stub_sm120_runner(torch, width=6)
    verify_calls: list[dict[str, object]] = []

    def _fake_verify_samp(plan, local_logits, *, num_seqs, q_start_np, total_tokens):
        verify_calls.append(
            {
                "shape": tuple(local_logits.shape),
                "num_seqs": num_seqs,
                "total_tokens": total_tokens,
            }
        )
        runner.out_tokens_gpu[:total_tokens, 0] = torch.arange(500, 500 + total_tokens, dtype=torch.int32)

    runner._apply_stochastic_verify_sampling = _fake_verify_samp
    plan, header = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING)

    step = runner.launch(plan, header)
    assert step is not None
    assert vg.replay.call_count == 1
    assert fused_g.replay.call_count == 1
    assert len(verify_calls) == 1
    assert verify_calls[0] == {"shape": (6, 16), "num_seqs": 1, "total_tokens": 6}
    assert step.fused_spec_ctx is not None
    assert runner.out_tokens_cpu[0, :6, 0].tolist() == [500, 501, 502, 503, 504, 505]


def test_sm120_ragged_stochastic_verify_uses_verify_graph_without_double_index() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, vg, fused_g = _build_stub_sm120_runner(torch, width=6)
    captured_logits = []

    def _fake_verify_samp(plan, local_logits, *, num_seqs, q_start_np, total_tokens):
        captured_logits.append(local_logits.clone())
        # Writes compacted [0..total_tokens] into out_tokens_gpu[:total_tokens]
        runner.out_tokens_gpu[:total_tokens, 0] = torch.arange(700, 700 + total_tokens, dtype=torch.int32)

    runner._apply_stochastic_verify_sampling = _fake_verify_samp
    # Ragged: seq 0 has 6 rows (0..5), seq 1 has 3 rows (padded at 6..8, real_rows = [0..5, 6..8])
    plan, header = _make_plan_and_header([6, 3], flags=STEP_FLAG_SAMPLING)

    step = runner.launch(plan, header)
    assert step is not None
    assert vg.replay.call_count == 1
    # Ragged + stochastic disables fused post-verify graph and uses standard finish()
    assert fused_g.replay.call_count == 0
    assert step.fused_spec_ctx is None
    assert len(captured_logits) == 1
    assert tuple(captured_logits[0].shape) == (9, 16)
    # Compacted out_tokens_gpu[:9] copied directly without second index_select
    assert runner.out_tokens_cpu[0, :9, 0].tolist() == list(range(700, 709))
    assert step.main_x_out is not None
    assert tuple(step.main_x_out.shape) == (9, 8)


def test_sm120_eager_stochastic_verify_calls_verify_sampler_not_decode_sampler() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, _, _ = _build_stub_sm120_runner(torch, width=6)
    runner.verify_graphs = {}
    runner._forward_backbone = lambda **kw: (
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
    )
    runner._sample_rows_into_argmax = (
        lambda hidden, sample_rows, num_sample, **kw: torch.zeros((num_sample, 16), dtype=torch.bfloat16)
    )
    verify_calls = []
    decode_calls = []
    runner._apply_stochastic_verify_sampling = lambda plan, logits, **kw: verify_calls.append(kw)
    runner._apply_stochastic_sampling = lambda *a, **kw: decode_calls.append((a, kw))

    plan, header = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING)
    step = runner.launch(plan, header)
    assert step is not None
    assert len(verify_calls) == 1
    assert verify_calls[0]["num_seqs"] == 1
    assert verify_calls[0]["total_tokens"] == 6
    assert len(decode_calls) == 0


def test_sm120_penalty_flag_bypasses_stochastic_verify_graph() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_PENALTY, STEP_FLAG_SAMPLING

    runner, vg, fused_g = _build_stub_sm120_runner(torch, width=6)
    runner._forward_backbone = lambda **kw: (
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
    )
    runner._sample_rows_into_argmax = (
        lambda hidden, sample_rows, num_sample, **kw: torch.zeros((num_sample, 16), dtype=torch.bfloat16)
    )
    decode_calls = []
    runner._apply_stochastic_sampling = lambda *a, **kw: decode_calls.append((a, kw))

    plan, header = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING | STEP_FLAG_PENALTY)
    step = runner.launch(plan, header)
    assert step is not None
    assert vg.replay.call_count == 0
    assert fused_g.replay.call_count == 0
    assert len(decode_calls) == 1
