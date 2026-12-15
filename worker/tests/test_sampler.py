# Copyright (c) 2026 xengine Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Unit tests for the zero-sync distributed GPU sampler (temperature, top_p, top_k, seed)."""

from __future__ import annotations

import importlib

import pytest

torch = pytest.importorskip("torch")

_sampler = importlib.import_module("xengine_worker.sampler")
SlotPenaltyState = _sampler.SlotPenaltyState
apply_logit_bitmask = _sampler.apply_logit_bitmask
sample_tp8_logits = _sampler.sample_tp8_logits
splitmix64_uniform_f32 = _sampler.splitmix64_uniform_f32


def _splitmix64_py(x: int) -> int:
    mask = 0xFFFF_FFFF_FFFF_FFFF
    x = (x + 0x9E37_79B9_7F4A_7C15) & mask
    x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & mask
    return (x ^ (x >> 31)) & mask


def test_splitmix64_uniform_matches_u64_reference_and_bounds() -> None:
    raw_u64 = [
        0,
        1,
        42,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0000,
        0xFFFF_FFFF_FFFF_FFFF,
        0xDEAD_BEEF_CAFE_BABE,
    ]
    # Reinterpret u64 as signed int64 bit-pattern (same as numpy uint64 -> view(int64))
    signed_i64 = [v - (1 << 64) if v >= (1 << 63) else v for v in raw_u64]
    seeds = torch.tensor(signed_i64, dtype=torch.int64)
    uniforms = splitmix64_uniform_f32(seeds)
    assert uniforms.dtype == torch.float32
    assert torch.all(uniforms > 0.0)
    assert torch.all(uniforms < 1.0)
    for idx, raw in enumerate(raw_u64):
        expected = (((_splitmix64_py(raw) >> 41) & 0x007F_FFFF) + 0.5) / 8388608.0
        assert uniforms[idx].item() == pytest.approx(expected, rel=1e-7, abs=1e-7)


def test_greedy_and_top_k_one_return_exact_argmax() -> None:
    logits = torch.tensor(
        [
            [0.1, 3.5, 1.2, 2.9, -1.0],
            [-2.0, -0.5, -3.0, 0.25, 0.24],
        ],
        dtype=torch.float32,
    )
    seeds = torch.tensor([12345, 67890], dtype=torch.int64)

    greedy = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0], dtype=torch.int32),
        rng_seeds=seeds,
    )
    assert greedy.dtype == torch.int32
    assert greedy.tolist() == [1, 3]

    topk1 = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([1.5, 2.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([1, 1], dtype=torch.int32),
        rng_seeds=seeds,
    )
    assert topk1.tolist() == [1, 3]


def test_top_k_and_top_p_respect_support_and_never_empty() -> None:
    # Token 4 (top1), token 1 (top2), token 6 (top3)
    row = torch.tensor([-5.0, 2.0, -5.0, -5.0, 2.2, -5.0, 1.9, -5.0], dtype=torch.float32)
    batch = 64
    logits = row.unsqueeze(0).expand(batch, -1).contiguous()
    seeds = torch.arange(1, batch + 1, dtype=torch.int64)

    # top_k=3 must only ever emit {4, 1, 6} and must explore more than one token at temp=1.0
    out_k3 = sample_tp8_logits(
        logits,
        temperatures=torch.full((batch,), 1.0, dtype=torch.float32),
        top_p=torch.full((batch,), 1.0, dtype=torch.float32),
        top_k=torch.full((batch,), 3, dtype=torch.int32),
        rng_seeds=seeds,
    )
    observed_k3 = set(out_k3.tolist())
    assert observed_k3.issubset({4, 1, 6})
    assert len(observed_k3) >= 2

    # Tiny top_p=1e-6 must still keep top-1 without NaN or out-of-bounds
    out_tiny_p = sample_tp8_logits(
        logits,
        temperatures=torch.full((batch,), 1.0, dtype=torch.float32),
        top_p=torch.full((batch,), 1e-6, dtype=torch.float32),
        top_k=torch.zeros((batch,), dtype=torch.int32),
        rng_seeds=seeds,
    )
    assert set(out_tiny_p.tolist()) == {4}


def test_seed_reproducibility_and_mixed_greedy_stochastic_batch() -> None:
    logits = torch.tensor(
        [
            [1.0, 1.1, 1.2, 1.3, 1.4, 1.5],  # row 0: greedy (argmax = 5)
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # row 1: uniform stochastic
        ],
        dtype=torch.float32,
    )
    temps = torch.tensor([0.0, 1.0], dtype=torch.float32)
    top_p = torch.tensor([1.0, 1.0], dtype=torch.float32)
    top_k = torch.tensor([0, 0], dtype=torch.int32)
    seeds_a = torch.tensor([0, 42], dtype=torch.int64)

    run1 = sample_tp8_logits(
        logits, temperatures=temps, top_p=top_p, top_k=top_k, rng_seeds=seeds_a
    )
    run2 = sample_tp8_logits(
        logits, temperatures=temps, top_p=top_p, top_k=top_k, rng_seeds=seeds_a
    )
    assert run1.tolist() == run2.tolist()
    assert run1[0].item() == 5

    # Distinct seeds across 32 trials must produce diverse tokens on uniform row 1
    draws = {
        sample_tp8_logits(
            logits,
            temperatures=temps,
            top_p=top_p,
            top_k=top_k,
            rng_seeds=torch.tensor([0, s], dtype=torch.int64),
        )[1].item()
        for s in range(1, 33)
    }
    assert len(draws) >= 4


def test_multi_rank_all_gather_layout_and_vocab_padding_trim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `[world_size, M, V_local]` -> `[M, world_size * V_local]` transpose and vocab trim."""
    # Simulate 2 TP ranks, M=2 rows, V_local=4 (total 8), with true vocab_size=6
    # Rank 0 owns tokens 0..4, Rank 1 owns tokens 4..8 (tokens 6, 7 are padding!)
    rank0_logits = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],  # row 0: token 1
            [0.0, 0.0, 0.0, 0.0],  # row 1: loses to rank 1 token 5
        ],
        dtype=torch.float32,
    )
    rank1_logits = torch.tensor(
        [
            [0.0, 0.0, 99.0, 99.0],  # padding tokens 6, 7 have huge logits — must be trimmed!
            [0.0, 5.0, 99.0, 99.0],  # token 5 wins for row 1; padding 6, 7 trimmed
        ],
        dtype=torch.float32,
    )

    def _fake_all_gather(output: torch.Tensor, _inp: torch.Tensor, group: object = None) -> None:
        assert output.shape == (2, 2, 4)
        output[0].copy_(rank0_logits)
        output[1].copy_(rank1_logits)

    monkeypatch.setattr("torch.distributed.all_gather_into_tensor", _fake_all_gather)

    out = sample_tp8_logits(
        rank0_logits,
        temperatures=torch.tensor([0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([1, 2], dtype=torch.int64),
        world_size=2,
        vocab_size=6,
    )
    assert out.tolist() == [1, 5]


def test_max_uniform_never_samples_masked_out_tail_and_nonfinite_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for P1-1/P1-2/P2-1: u=1-2^-24 stays within top_k and NaN falls back."""
    max_u = 1.0 - (1.0 / 16777216.0)
    monkeypatch.setattr(
        "xengine_worker.sampler.splitmix64_uniform_f32",
        lambda seeds: torch.full((seeds.shape[0],), max_u, dtype=torch.float32),
    )
    # Large vocab where top-2 are tokens 7 and 13; token 4095 has lowest logit (-100)
    vocab = 4096
    logits = torch.full((2, vocab), -10.0, dtype=torch.float32)
    logits[0, 7] = 3.0
    logits[0, 13] = 2.9
    logits[0, vocab - 1] = -100.0
    # Row 1 has +inf logit (which makes softmax NaN) and should fall back cleanly to argmax
    logits[1, 42] = float("inf")
    logits[1, vocab - 1] = -100.0

    out = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([1.0, 1.0], dtype=torch.float32),
        top_p=torch.tensor([0.99, 1.0], dtype=torch.float32),
        top_k=torch.tensor([2, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([1, 2], dtype=torch.int64),
    )
    assert out[0].item() in {7, 13}
    assert out[1].item() == 42


def test_presence_and_frequency_penalties_with_slot_reset_and_ring_wrap() -> None:
    """Verify exact OpenAI presence/frequency penalty progression, slot reset, and ring wrap."""
    state = SlotPenaltyState(max_seqs=4, device=torch.device("cpu"), max_history=3)
    # Token 2 has highest base logit (3.0), token 0 has 2.2, token 1 has 1.6
    logits = torch.tensor([[2.2, 1.6, 3.0, 0.0]], dtype=torch.float32)
    zeros_temp = torch.tensor([0.0], dtype=torch.float32)
    ones_p = torch.tensor([1.0], dtype=torch.float32)
    zeros_k = torch.tensor([0], dtype=torch.int32)
    seeds = torch.tensor([1], dtype=torch.int64)
    slots = torch.tensor([1], dtype=torch.int64)

    # Step 0 (prefill completion, reset=1): no prior tokens -> picks token 2 (logit 3.0)
    t0 = sample_tp8_logits(
        logits,
        temperatures=zeros_temp,
        top_p=ones_p,
        top_k=zeros_k,
        rng_seeds=seeds,
        penalty_state=state,
        slots=slots,
        reset_mask=torch.tensor([1], dtype=torch.uint8),
        presence_penalties=torch.tensor([1.0], dtype=torch.float32),
        frequency_penalties=torch.tensor([0.0], dtype=torch.float32),
    )
    assert t0.tolist() == [2]

    # Step 1 (decode, reset=0): token 2 now penalized by presence=1.0 -> 3.0-1.0=2.0 < 2.2 -> picks token 0
    t1 = sample_tp8_logits(
        logits,
        temperatures=zeros_temp,
        top_p=ones_p,
        top_k=zeros_k,
        rng_seeds=seeds,
        penalty_state=state,
        slots=slots,
        reset_mask=torch.tensor([0], dtype=torch.uint8),
        presence_penalties=torch.tensor([1.0], dtype=torch.float32),
        frequency_penalties=torch.tensor([0.0], dtype=torch.float32),
    )
    assert t1.tolist() == [0]

    # Step 2 (frequency penalty=0.5, presence=0.0): token 2 (count=1 -> 2.5) beats token 0 (count=1 -> 1.7)
    t2 = sample_tp8_logits(
        logits,
        temperatures=zeros_temp,
        top_p=ones_p,
        top_k=zeros_k,
        rng_seeds=seeds,
        penalty_state=state,
        slots=slots,
        reset_mask=torch.tensor([0], dtype=torch.uint8),
        presence_penalties=torch.tensor([0.0], dtype=torch.float32),
        frequency_penalties=torch.tensor([0.5], dtype=torch.float32),
    )
    assert t2.tolist() == [2]

    # Step 3 (frequency penalty=0.5): token 2 now count=2 -> 3.0 - 1.0 = 2.0 > token 0 (2.2 - 0.5 = 1.7) -> token 2
    # And write cursor wraps cleanly modulo max_history=3 without out-of-bounds!
    t3 = sample_tp8_logits(
        logits,
        temperatures=zeros_temp,
        top_p=ones_p,
        top_k=zeros_k,
        rng_seeds=seeds,
        penalty_state=state,
        slots=slots,
        reset_mask=torch.tensor([0], dtype=torch.uint8),
        presence_penalties=torch.tensor([0.0], dtype=torch.float32),
        frequency_penalties=torch.tensor([0.5], dtype=torch.float32),
    )
    assert t3.tolist() == [2]

    # Slot reuse with reset=1 clears history completely -> picks token 2 again even under strong penalty
    t_reset = sample_tp8_logits(
        logits,
        temperatures=zeros_temp,
        top_p=ones_p,
        top_k=zeros_k,
        rng_seeds=seeds,
        penalty_state=state,
        slots=slots,
        reset_mask=torch.tensor([1], dtype=torch.uint8),
        presence_penalties=torch.tensor([2.0], dtype=torch.float32),
        frequency_penalties=torch.tensor([2.0], dtype=torch.float32),
    )
    assert t_reset.tolist() == [2]

    # Mixed batch: row 0 (slot 0, unpenalized), row 1 (slot 1, positive penalty),
    # row 2 (slot 2, negative penalty encouraging repetition)
    mix_logits = torch.tensor(
        [
            [2.0, 3.0, 1.0, 0.0],  # slot 0: argmax = 1
            [2.2, 1.6, 3.0, 0.0],  # slot 1: already has token 2 recorded from t_reset
            [2.0, 2.5, 1.0, 0.0],  # slot 2: reset=1 first, then negative penalty reinforces token 1
        ],
        dtype=torch.float32,
    )
    mix_slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    mix_out = sample_tp8_logits(
        mix_logits,
        temperatures=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([1, 2, 3], dtype=torch.int64),
        penalty_state=state,
        slots=mix_slots,
        reset_mask=torch.tensor([1, 0, 1], dtype=torch.uint8),
        presence_penalties=torch.tensor([0.0, 1.0, -1.5], dtype=torch.float32),
        frequency_penalties=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
    )
    # Row 0 unpenalized -> 1; Row 1 penalized token 2 (3.0-1.0=2.0 < 2.2) -> 0; Row 2 fresh -> 1
    assert mix_out.tolist() == [1, 0, 1]

    # Next step with slot 2 having token 1 boosted by negative presence_penalty=-1.5 (+1.5 to token 1)
    mix_logits_step2 = torch.tensor(
        [
            [2.0, 3.0, 1.0, 0.0],  # slot 0 unpenalized -> still 1
            [2.2, 1.6, 3.0, 0.0],  # slot 1 has {2, 0} penalized -> 2.0 vs 1.2 vs 1.6 -> 2
            [3.5, 2.5, 1.0, 0.0],  # slot 2 token 1 boosted: 2.5 - (-1.5) = 4.0 > 3.5 -> 1
        ],
        dtype=torch.float32,
    )
    mix_out2 = sample_tp8_logits(
        mix_logits_step2,
        temperatures=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([4, 5, 6], dtype=torch.int64),
        penalty_state=state,
        slots=mix_slots,
        reset_mask=torch.tensor([0, 0, 0], dtype=torch.uint8),
        presence_penalties=torch.tensor([0.0, 1.0, -1.5], dtype=torch.float32),
        frequency_penalties=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
    )
    assert mix_out2.tolist() == [1, 2, 1]


def test_sample_tp8_logits_return_top2() -> None:
    logits = torch.tensor(
        [
            [10.0, 5.0, 1.0, 0.0],
            [2.0, 8.0, 4.0, 1.0],
        ],
        dtype=torch.float32,
    )
    tokens, lps, ru_toks, ru_lps = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([0, 0], dtype=torch.int64),
        return_top2=True,
    )
    assert tokens.tolist() == [0, 1]
    assert lps.tolist() == [10.0, 8.0]
    assert ru_toks.tolist() == [1, 2]
    assert ru_lps.tolist() == [5.0, 4.0]


def test_apply_logit_bitmask_and_mixed_batch_sampling() -> None:
    logits = torch.tensor(
        [
            [10.0, 5.0, 2.0, 1.0],
            [10.0, 5.0, 2.0, 1.0],
            [10.0, 5.0, 2.0, 1.0],
        ],
        dtype=torch.float32,
    )
    # Row 0: constrained to tokens {2, 3} -> greedy picks 2, runner-up 3
    # Row 1: unconstrained (row_flag=0) -> greedy picks 0, runner-up 1
    # Row 2: constrained with all-zero mask -> safety fallback leaves logits unmasked (picks 0)
    row_flags = torch.tensor([1, 0, 1], dtype=torch.uint8)
    bitmask = torch.tensor([[0b1100], [0b0000], [0b0000]], dtype=torch.int32)

    masked = apply_logit_bitmask(logits, row_flags, bitmask)
    assert torch.isneginf(masked[0, 0]) and torch.isneginf(masked[0, 1])
    assert masked[0, 2].item() == 2.0 and masked[0, 3].item() == 1.0
    assert torch.equal(masked[1], logits[1])
    assert torch.equal(masked[2], logits[2])

    tokens, lps, ru_toks, ru_lps = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([0, 0, 0], dtype=torch.int64),
        logit_mask_row_flags=row_flags,
        logit_mask_bits=bitmask,
        return_top2=True,
    )
    assert tokens.tolist() == [2, 0, 0]
    assert lps.tolist() == [2.0, 10.0, 10.0]
    assert ru_toks.tolist() == [3, 1, 1]
    assert ru_lps.tolist() == [1.0, 5.0, 5.0]

    tokens_fast, lps_fast, ru_toks_fast, ru_lps_fast = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32),
        top_p=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
        top_k=torch.tensor([0, 0, 0], dtype=torch.int32),
        rng_seeds=torch.tensor([0, 0, 0], dtype=torch.int64),
        logit_mask_row_flags=row_flags,
        logit_mask_bits=bitmask,
        return_top2=True,
        all_greedy_hint=True,
    )
    assert tokens_fast.tolist() == tokens.tolist()
    assert lps_fast.tolist() == lps.tolist()
    assert ru_toks_fast.tolist() == ru_toks.tolist()
    assert ru_lps_fast.tolist() == ru_lps.tolist()

    # Verify all_greedy_hint=True with return_top2=False and SlotPenaltyState records sampled tokens
    pen_a = SlotPenaltyState(max_seqs=4, device=torch.device("cpu"), max_history=4)
    pen_b = SlotPenaltyState(max_seqs=4, device=torch.device("cpu"), max_history=4)
    slots = torch.tensor([0, 1, 2], dtype=torch.int64)
    for step_idx in range(2):
        rst = torch.tensor([1 if step_idx == 0 else 0] * 3, dtype=torch.uint8)
        pres = torch.tensor([4.0, 6.0, 0.0], dtype=torch.float32)
        freq = torch.tensor([1.0, 0.5, 2.0], dtype=torch.float32)
        ref_t1 = sample_tp8_logits(
            logits,
            temperatures=torch.zeros(3, dtype=torch.float32),
            top_p=torch.ones(3, dtype=torch.float32),
            top_k=torch.zeros(3, dtype=torch.int32),
            rng_seeds=torch.zeros(3, dtype=torch.int64),
            penalty_state=pen_a,
            slots=slots,
            reset_mask=rst,
            presence_penalties=pres,
            frequency_penalties=freq,
            logit_mask_row_flags=row_flags,
            logit_mask_bits=bitmask,
            return_top2=False,
            all_greedy_hint=False,
        )
        fast_t1 = sample_tp8_logits(
            logits,
            temperatures=torch.zeros(3, dtype=torch.float32),
            top_p=torch.ones(3, dtype=torch.float32),
            top_k=torch.zeros(3, dtype=torch.int32),
            rng_seeds=torch.zeros(3, dtype=torch.int64),
            penalty_state=pen_b,
            slots=slots,
            reset_mask=rst,
            presence_penalties=pres,
            frequency_penalties=freq,
            logit_mask_row_flags=row_flags,
            logit_mask_bits=bitmask,
            return_top2=False,
            all_greedy_hint=True,
        )
        assert fast_t1.tolist() == ref_t1.tolist()


def test_stage_and_sample_stochastic_verify_logits_expands_rows_with_independent_seeds() -> None:
    from typing import Any, cast

    import numpy as np
    from xengine_worker.models._deepseek_v41_common import (
        stage_and_sample_stochastic_verify_logits,
    )

    class _FakePlan:
        def temperatures(self, n: int) -> np.ndarray:
            return np.array([1.0, 0.0], dtype=np.float32)[:n]

        def top_p(self, n: int) -> np.ndarray:
            return np.array([1.0, 1.0], dtype=np.float32)[:n]

        def top_k(self, n: int) -> np.ndarray:
            return np.array([0, 0], dtype=np.int32)[:n]

        def rng_seeds(self, n: int) -> np.ndarray:
            return np.array([0x1234_5678_9ABC_DEF0, 7], dtype=np.uint64)[:n]

    fake_plan: Any = cast(Any, _FakePlan())
    # Seq 0 has 4 verify rows (stochastic T=1.0), Seq 1 has 2 verify rows (greedy T=0.0).
    q_start = np.array([0, 4, 6], dtype=np.int32)
    total_tokens = 6
    logits = torch.zeros((total_tokens, 64), dtype=torch.float32)
    logits[4:, 17] = 10.0
    logits[4:, 3] = 5.0

    temp_cpu = torch.zeros(16, dtype=torch.float32)
    top_p_cpu = torch.ones(16, dtype=torch.float32)
    top_k_cpu = torch.zeros(16, dtype=torch.int32)
    seed_cpu = torch.zeros(16, dtype=torch.int64)
    temp_gpu = torch.zeros(16, dtype=torch.float32)
    top_p_gpu = torch.ones(16, dtype=torch.float32)
    top_k_gpu = torch.zeros(16, dtype=torch.int32)
    seed_gpu = torch.zeros(16, dtype=torch.int64)
    out_tokens_gpu = torch.zeros((16, 2), dtype=torch.int32)
    out_logprobs_gpu = torch.zeros((16, 2), dtype=torch.int32)

    stage_and_sample_stochastic_verify_logits(
        plan=fake_plan,
        logits=logits,
        num_seqs=2,
        q_start_np=q_start,
        total_tokens=total_tokens,
        vocab_size=64,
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
        temp_gpu=temp_gpu,
        top_p_gpu=top_p_gpu,
        top_k_gpu=top_k_gpu,
        seed_gpu=seed_gpu,
        out_tokens_gpu=out_tokens_gpu,
        out_logprobs_gpu=out_logprobs_gpu,
    )

    # Greedy rows deterministically pick token 17 with runner-up 3.
    assert out_tokens_gpu[4:6, 0].tolist() == [17, 17]
    assert out_tokens_gpu[4:6, 1].tolist() == [3, 3]
    # Per-row SplitMix64 seeds must all be distinct across Seq 0's 4 verify rows.
    assert len(set(seed_cpu[:4].tolist())) == 4
    first_draw = out_tokens_gpu[:6, 0].tolist()

    # Exact reproducibility on repeated invocation with identical seeds.
    stage_and_sample_stochastic_verify_logits(
        plan=fake_plan,
        logits=logits,
        num_seqs=2,
        q_start_np=q_start,
        total_tokens=total_tokens,
        vocab_size=64,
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
        temp_gpu=temp_gpu,
        top_p_gpu=top_p_gpu,
        top_k_gpu=top_k_gpu,
        seed_gpu=seed_gpu,
        out_tokens_gpu=out_tokens_gpu,
        out_logprobs_gpu=out_logprobs_gpu,
    )
    assert out_tokens_gpu[:6, 0].tolist() == first_draw


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_deterministic_lowest_index_greedy_tie_breaking_across_modes(device_str: str) -> None:
    """[P1-4] Exact tie between token 1 and token 2 at vocab_size=129280 must pick (1, runner_up=2)
    identically across all_greedy_hint=True, all_greedy_hint=False, no_truncation_hint=True, and
    mixed [T=0.0, T=0.8] batches without mutating the caller's logits tensor."""
    device = torch.device(device_str)
    vocab_size = 129_280
    logits_single = torch.full((1, vocab_size), -10.0, dtype=torch.float32, device=device)
    logits_single[0, 1] = 5.0
    logits_single[0, 2] = 5.0
    logits_snapshot = logits_single.clone()

    temps_single = torch.tensor([0.0], dtype=torch.float32, device=device)
    top_p_single = torch.tensor([0.9], dtype=torch.float32, device=device)
    top_k_single = torch.tensor([0], dtype=torch.int32, device=device)
    seeds_single = torch.tensor([42], dtype=torch.int64, device=device)

    tok_fast, lp_fast, ru_fast, rulp_fast = sample_tp8_logits(
        logits_single,
        temperatures=temps_single,
        top_p=top_p_single,
        top_k=top_k_single,
        rng_seeds=seeds_single,
        return_top2=True,
        all_greedy_hint=True,
    )
    assert torch.equal(logits_single, logits_snapshot)
    assert tok_fast.tolist() == [1]
    assert ru_fast.tolist() == [2]
    assert lp_fast.tolist() == [5.0]
    assert rulp_fast.tolist() == [5.0]

    tok_full, lp_full, ru_full, rulp_full = sample_tp8_logits(
        logits_single,
        temperatures=temps_single,
        top_p=top_p_single,
        top_k=top_k_single,
        rng_seeds=seeds_single,
        return_top2=True,
        all_greedy_hint=False,
    )
    assert tok_full.tolist() == [1]
    assert ru_full.tolist() == [2]
    assert lp_full.tolist() == [5.0]
    assert rulp_full.tolist() == [5.0]

    tok_notrunc, lp_notrunc, ru_notrunc, rulp_notrunc = sample_tp8_logits(
        logits_single,
        temperatures=temps_single,
        top_p=torch.tensor([1.0], dtype=torch.float32, device=device),
        top_k=top_k_single,
        rng_seeds=seeds_single,
        return_top2=True,
        no_truncation_hint=True,
        all_greedy_hint=False,
    )
    assert tok_notrunc.tolist() == [1]
    assert ru_notrunc.tolist() == [2]
    assert lp_notrunc.tolist() == [5.0]
    assert rulp_notrunc.tolist() == [5.0]

    # Mixed [T=0.0, T=0.8] batch: greedy row 0 must still match standalone (1, runner_up=2)
    logits_mixed = torch.full((2, vocab_size), -10.0, dtype=torch.float32, device=device)
    logits_mixed[0, 1] = 5.0
    logits_mixed[0, 2] = 5.0
    logits_mixed[1, 7] = 4.0
    logits_mixed[1, 9] = 3.5
    tok_mix, lp_mix, ru_mix, rulp_mix = sample_tp8_logits(
        logits_mixed,
        temperatures=torch.tensor([0.0, 0.8], dtype=torch.float32, device=device),
        top_p=torch.tensor([0.9, 0.9], dtype=torch.float32, device=device),
        top_k=torch.tensor([0, 0], dtype=torch.int32, device=device),
        rng_seeds=torch.tensor([42, 1337], dtype=torch.int64, device=device),
        return_top2=True,
        all_greedy_hint=False,
    )
    assert tok_mix[0].item() == 1
    assert ru_mix[0].item() == 2
    assert lp_mix[0].item() == 5.0
    assert rulp_mix[0].item() == 5.0


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_inference_mode_tensor_never_mutated_outside_inference_mode(device_str: str) -> None:
    """[Wave29-P1] Inference tensors created inside `torch.inference_mode()` and passed to
    `sample_tp8_logits` outside InferenceMode must neither raise nor mutate caller `logits`."""
    device = torch.device(device_str)
    with torch.inference_mode():
        inf_logits = torch.tensor(
            [
                [1.0, 5.0, 3.0, -2.0],
                [4.0, 2.0, 6.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )
    expected = inf_logits.clone()
    temps_greedy = torch.tensor([0.0, 0.0], dtype=torch.float32, device=device)
    temps_mixed = torch.tensor([0.0, 0.7], dtype=torch.float32, device=device)
    top_p = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    top_k = torch.tensor([0, 0], dtype=torch.int32, device=device)
    seeds = torch.tensor([11, 22], dtype=torch.int64, device=device)

    for return_top2 in (True, False):
        res_fast = sample_tp8_logits(
            inf_logits,
            temperatures=temps_greedy,
            top_p=top_p,
            top_k=top_k,
            rng_seeds=seeds,
            return_top2=return_top2,
            all_greedy_hint=True,
        )
        assert torch.equal(inf_logits, expected)
        if return_top2:
            toks, _, ru, _ = res_fast
            assert toks.tolist() == [1, 2]
            assert ru.tolist() == [2, 0]
        else:
            assert res_fast.tolist() == [1, 2]

        res_mixed = sample_tp8_logits(
            inf_logits,
            temperatures=temps_mixed,
            top_p=top_p,
            top_k=top_k,
            rng_seeds=seeds,
            return_top2=return_top2,
            all_greedy_hint=False,
        )
        assert torch.equal(inf_logits, expected)
        if return_top2:
            toks_m, _, ru_m, _ = res_mixed
            assert toks_m[0].item() == 1
            assert ru_m[0].item() == 2


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
@pytest.mark.parametrize("allowed_token", [0, 7])
def test_single_allowed_token_top2_distinct_across_all_three_paths(
    device_str: str,
    allowed_token: int,
) -> None:
    """[Wave29-P1] With vocab_size=129280 and only token `0` (or `7`) allowed, ALL 3 paths
    (greedy fast-path, no-truncation path, and mixed [greedy, stochastic] batch) must return
    distinct `(top1=allowed_token, runner_up=1 if allowed_token==0 else 0, runner_up_logit=-inf)`."""
    device = torch.device(device_str)
    vocab_size = 129_280
    expected_ru = 1 if allowed_token == 0 else 0

    # Variant 1: explicit -inf logits
    logits_inf = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    logits_inf[0, allowed_token] = 1.0
    logits_inf_snap = logits_inf.clone()

    # Variant 2: finite logits + logit_mask allowing ONLY `allowed_token`
    logits_finite = torch.full((1, vocab_size), 0.25, dtype=torch.float32, device=device)
    logits_finite[0, allowed_token] = 1.0
    logits_finite_snap = logits_finite.clone()
    num_words = (vocab_size + 31) // 32
    bitmask = torch.zeros((1, num_words), dtype=torch.int32, device=device)
    bitmask[0, allowed_token >> 5] = 1 << (allowed_token & 31)
    row_flags = torch.tensor([1], dtype=torch.int32, device=device)

    for variant_logits, variant_snap, flags, bits in (
        (logits_inf, logits_inf_snap, None, None),
        (logits_finite, logits_finite_snap, row_flags, bitmask),
    ):
        # Path 1: all_greedy_hint=True fast path
        t1, lp1, ru1, rulp1 = sample_tp8_logits(
            variant_logits,
            temperatures=torch.tensor([0.0], dtype=torch.float32, device=device),
            top_p=torch.tensor([1.0], dtype=torch.float32, device=device),
            top_k=torch.tensor([0], dtype=torch.int32, device=device),
            rng_seeds=torch.tensor([7], dtype=torch.int64, device=device),
            logit_mask_row_flags=flags,
            logit_mask_bits=bits,
            return_top2=True,
            all_greedy_hint=True,
        )
        assert torch.equal(variant_logits, variant_snap)
        assert t1.tolist() == [allowed_token]
        assert lp1.tolist() == [1.0]
        assert ru1.tolist() == [expected_ru]
        assert torch.isneginf(rulp1).all().item()

        # Path 2: no_truncation_hint=True (both T=0.0 and T=0.8)
        for temp_val in (0.0, 0.8):
            t2, lp2, ru2, rulp2 = sample_tp8_logits(
                variant_logits,
                temperatures=torch.tensor([temp_val], dtype=torch.float32, device=device),
                top_p=torch.tensor([1.0], dtype=torch.float32, device=device),
                top_k=torch.tensor([0], dtype=torch.int32, device=device),
                rng_seeds=torch.tensor([7], dtype=torch.int64, device=device),
                logit_mask_row_flags=flags,
                logit_mask_bits=bits,
                return_top2=True,
                no_truncation_hint=True,
                all_greedy_hint=False,
            )
            assert torch.equal(variant_logits, variant_snap)
            assert t2.tolist() == [allowed_token]
            assert lp2.tolist() == [1.0]
            assert ru2.tolist() == [expected_ru]
            assert torch.isneginf(rulp2).all().item()

        # Path 3: mixed [greedy, stochastic] batch (full sort path)
        mixed_logits = variant_logits.repeat(2, 1)
        mixed_flags = flags.repeat(2) if flags is not None else None
        mixed_bits = bits.repeat(2, 1) if bits is not None else None
        t3, lp3, ru3, rulp3 = sample_tp8_logits(
            mixed_logits,
            temperatures=torch.tensor([0.0, 0.8], dtype=torch.float32, device=device),
            top_p=torch.tensor([0.9, 0.9], dtype=torch.float32, device=device),
            top_k=torch.tensor([0, 0], dtype=torch.int32, device=device),
            rng_seeds=torch.tensor([7, 9], dtype=torch.int64, device=device),
            logit_mask_row_flags=mixed_flags,
            logit_mask_bits=mixed_bits,
            return_top2=True,
            all_greedy_hint=False,
        )
        assert t3.tolist() == [allowed_token, allowed_token]
        assert lp3.tolist() == [1.0, 1.0]
        assert ru3.tolist() == [expected_ru, expected_ru]
        assert torch.isneginf(rulp3).all().item()


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_sampler_negative_and_neginf_logprob_bits_shm_roundtrip(
    device_str: str,
) -> None:
    """[Wave29B-P1] End-to-end Sampler -> int32 view -> SeqResult -> ShmBridge write round-trip
    must pack negative top-1 logits (`-2.5` -> `0xC0200000`) and `-inf` runner-up logits
    (`int32 = -8388608` -> `0xFF800000`) without `struct.error`."""
    import struct

    _shm_mod = importlib.import_module("xengine_worker.shm_bridge")
    SeqResult = _shm_mod.SeqResult
    StepResultView = _shm_mod.StepResultView
    STEP_RESULT_HEADER_BYTES = _shm_mod.STEP_RESULT_HEADER_BYTES
    SEQ_STEP_OUTPUT_BYTES = _shm_mod.SEQ_STEP_OUTPUT_BYTES

    class _MemBridge:
        def __init__(self, size: int) -> None:
            self._mapping = bytearray(size)
            self.stored_step_id = 0

        def store_u64(self, offset: int, value: int) -> None:
            struct.pack_into("<Q", self._mapping, offset, value)
            self.stored_step_id = value

    device = torch.device(device_str)
    vocab_size = 129_280
    logits = torch.full((1, vocab_size), float("-inf"), dtype=torch.float32, device=device)
    logits[0, 0] = -2.5

    toks, lps, ru, ru_lps = sample_tp8_logits(
        logits,
        temperatures=torch.tensor([0.0], dtype=torch.float32, device=device),
        top_p=torch.tensor([1.0], dtype=torch.float32, device=device),
        top_k=torch.tensor([0], dtype=torch.int32, device=device),
        rng_seeds=torch.tensor([42], dtype=torch.int64, device=device),
        return_top2=True,
        all_greedy_hint=True,
    )
    assert toks.tolist() == [0]
    assert ru.tolist() == [1]

    # Mirror runner int32 bit reinterpretation (signed int32: -2.5 -> -1071644672, -inf -> -8388608)
    lp_i32 = int(lps.view(torch.int32).cpu().item())
    ru_lp_i32 = int(ru_lps.view(torch.int32).cpu().item())
    assert lp_i32 < 0
    assert ru_lp_i32 == -8_388_608

    expected_lp_u32 = struct.unpack("<I", struct.pack("<f", -2.5))[0]
    expected_neginf_u32 = 0xFF80_0000
    assert expected_lp_u32 == 0xC020_0000

    # Verify BOTH masked (`& 0xFFFF_FFFF`) and raw signed int32 pack identically through StepResultView
    for variant_lp, variant_ru_lp in (
        (lp_i32 & 0xFFFF_FFFF, ru_lp_i32 & 0xFFFF_FFFF),
        (lp_i32, ru_lp_i32),
    ):
        bridge = _MemBridge(STEP_RESULT_HEADER_BYTES + 2 * SEQ_STEP_OUTPUT_BYTES)
        view = StepResultView(bridge=bridge, base=0, max_seqs=2)
        view.write(
            step_id=7,
            gpu_exec_us=123,
            status_code=0,
            outputs=[
                SeqResult(
                    req_slot=0,
                    accepted_token=int(toks.cpu().item()),
                    accepted_logprob_bits=variant_lp,
                    runner_up_token=int(ru.cpu().item()),
                    runner_up_logprob_bits=variant_ru_lp,
                )
            ],
        )
        assert bridge.stored_step_id == 7
        raw_seq = bytes(
            bridge._mapping[
                STEP_RESULT_HEADER_BYTES : STEP_RESULT_HEADER_BYTES + SEQ_STEP_OUTPUT_BYTES
            ]
        )
        unpacked = struct.unpack("<II8i8i8I", raw_seq)
        req_slot, num_acc = unpacked[0], unpacked[1]
        accepted_toks = unpacked[2:10]
        logprob_u32s = unpacked[18:26]
        assert req_slot == 0
        assert num_acc == 1
        assert accepted_toks[0] == 0
        assert accepted_toks[1] == 1
        assert logprob_u32s[0] == expected_lp_u32
        assert logprob_u32s[1] == expected_neginf_u32
        assert struct.unpack("<f", struct.pack("<I", logprob_u32s[0]))[0] == pytest.approx(-2.5)
        assert struct.unpack("<f", struct.pack("<I", logprob_u32s[1]))[0] == float("-inf")


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_dist_topk_deterministic_top2_ties_and_padding_parity(
    device_str: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated 8-rank TP distributed Top-K must preserve deterministic lowest-ID Top-2
    across all-zero ties, all-`-inf`, single-valid-token, cross-rank ties, intra-rank ties,
    mixed greedy/stochastic rows, and padded vocabularies."""
    import xengine_worker.sampler as sampler_mod

    device = torch.device(device_str)
    world_size = 8
    local_v = 64

    def run_simulated_tp8(
        full_logits: torch.Tensor,
        *,
        temperatures: torch.Tensor,
        top_p: torch.Tensor,
        top_k: torch.Tensor,
        rng_seeds: torch.Tensor,
        vocab_size: int | None,
        max_top_k_hint: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shards = [
            full_logits[:, r * local_v : (r + 1) * local_v].contiguous() for r in range(world_size)
        ]

        # Run distributed Top-K across all 8 simulated ranks by intercepting all_gather_into_tensor.
        # First collect each rank's packed local tensor, then replay with all gathered packets.
        captured_packets: list[torch.Tensor | None] = [None] * world_size
        phase = {"collect": True, "rank": 0}

        class _CollectStop(Exception):
            pass

        def fake_get_rank(group: object = None) -> int:
            del group
            return phase["rank"]

        def fake_all_gather(
            output_tensor: torch.Tensor,
            input_tensor: torch.Tensor,
            group: object = None,
        ) -> None:
            del group
            if phase["collect"]:
                captured_packets[phase["rank"]] = input_tensor.clone()
                raise _CollectStop()
            for r in range(world_size):
                pkt = captured_packets[r]
                assert pkt is not None
                output_tensor[r].copy_(pkt)

        monkeypatch.setattr(sampler_mod.dist, "get_rank", fake_get_rank)
        monkeypatch.setattr(sampler_mod.dist, "all_gather_into_tensor", fake_all_gather)

        sentinel_group = object()
        for r in range(world_size):
            phase["collect"] = True
            phase["rank"] = r
            try:
                sample_tp8_logits(
                    shards[r],
                    temperatures=temperatures,
                    top_p=top_p,
                    top_k=top_k,
                    rng_seeds=rng_seeds,
                    tp_group=sentinel_group,
                    world_size=world_size,
                    vocab_size=vocab_size,
                    return_top2=True,
                    max_top_k_hint=max_top_k_hint,
                    no_truncation_hint=False,
                )
            except _CollectStop:
                pass

        outputs_by_rank = []
        for r in range(world_size):
            phase["collect"] = False
            phase["rank"] = r
            res = sample_tp8_logits(
                shards[r],
                temperatures=temperatures,
                top_p=top_p,
                top_k=top_k,
                rng_seeds=rng_seeds,
                tp_group=sentinel_group,
                world_size=world_size,
                vocab_size=vocab_size,
                return_top2=True,
                max_top_k_hint=max_top_k_hint,
                no_truncation_hint=False,
            )
            outputs_by_rank.append(res)
        # All 8 ranks must produce bit-identical results.
        for r in range(1, world_size):
            for idx in range(4):
                assert torch.equal(outputs_by_rank[r][idx], outputs_by_rank[0][idx])
        return outputs_by_rank[0]

    # Case 1: Reviewer's exact repro + adversarial tie/edge rows in one mixed batch (top_k=2).
    # Row 0: all zeros, greedy (T=0.0) -> must return top1=0, top2=1, logits=(0, 0).
    # Row 1: all zeros, stochastic (T=1.0, top_k=2) -> must pick from {0, 1} deterministically.
    # Row 2: cross-rank tie at +4.0 (rank 2 tok 17 = 145, rank 5 tok 3 = 323), greedy -> (145, 323).
    # Row 3: intra-rank tie at +4.0 (rank 3 tok 5 = 197, rank 3 tok 12 = 204), greedy -> (197, 204).
    # Row 4: all -inf, greedy -> (0, 1), logits=(-inf, -inf).
    # Row 5: single finite logit (-2.5) at rank 7 tok 5 (453), greedy -> (453, 0).
    # Row 6: single finite logit (-2.5) at rank 0 tok 0 (0), greedy -> (0, 1).
    full_v = world_size * local_v
    logits = torch.zeros((7, full_v), dtype=torch.float32, device=device)
    logits[2].fill_(-10.0)
    logits[2, 2 * local_v + 17] = 4.0
    logits[2, 5 * local_v + 3] = 4.0
    logits[3].fill_(-10.0)
    logits[3, 3 * local_v + 5] = 4.0
    logits[3, 3 * local_v + 12] = 4.0
    logits[4].fill_(float("-inf"))
    logits[5].fill_(float("-inf"))
    logits[5, 7 * local_v + 5] = -2.5
    logits[6].fill_(float("-inf"))
    logits[6, 0] = -2.5

    temps = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    top_p = torch.full((7,), 0.95, dtype=torch.float32, device=device)
    top_k = torch.full((7,), 2, dtype=torch.int32, device=device)
    seeds = torch.arange(7, dtype=torch.int64, device=device) * 131 + 7

    dist_out = run_simulated_tp8(
        logits,
        temperatures=temps,
        top_p=top_p,
        top_k=top_k,
        rng_seeds=seeds,
        vocab_size=full_v,
        max_top_k_hint=2,
    )
    ref_out = sample_tp8_logits(
        logits,
        temperatures=temps,
        top_p=top_p,
        top_k=top_k,
        rng_seeds=seeds,
        world_size=1,
        vocab_size=full_v,
        return_top2=True,
        max_top_k_hint=0,
        no_truncation_hint=False,
    )
    for idx, name in enumerate(("tokens", "logits", "ru_tokens", "ru_logits")):
        assert torch.equal(dist_out[idx], ref_out[idx]), f"Case 1 {name} mismatch"
    # Row 1 is all-zero stochastic (T=1.0, top_k=2): both distributed and fallback stably pick {0, 1}.
    assert dist_out[0][1].item() in (0, 1)
    assert dist_out[1][1].item() == 0.0
    assert dist_out[2][1].item() in (0, 1) and dist_out[2][1].item() != dist_out[0][1].item()
    assert dist_out[0][0].item() == 0 and dist_out[2][0].item() == 1
    assert dist_out[0][2].item() == 145 and dist_out[2][2].item() == 323
    assert dist_out[0][3].item() == 197 and dist_out[2][3].item() == 204
    assert dist_out[0][4].item() == 0 and dist_out[2][4].item() == 1
    assert dist_out[0][5].item() == 453 and dist_out[2][5].item() == 0
    assert dist_out[0][6].item() == 0 and dist_out[2][6].item() == 1

    # Case 2: Padded vocabularies where invalid padding columns hold huge +999.0 logits.
    for pad_vocab in (7 * local_v + 1, 7 * local_v + 5, 6 * local_v):
        gen = torch.Generator(device="cpu").manual_seed(2026 + pad_vocab)
        pad_logits = torch.randn((8, full_v), generator=gen, dtype=torch.float32).to(device)
        pad_logits[:, pad_vocab:] = 999.0
        # Include an all-zero greedy row and a cross-rank tie row under padded vocab.
        pad_logits[0, :pad_vocab] = 0.0
        pad_logits[1, :pad_vocab] = -5.0
        pad_logits[1, local_v + 9] = 3.25
        pad_logits[1, 4 * local_v + 2] = 3.25
        pad_temps = torch.tensor(
            [0.0, 0.0, 0.0, 0.7, 1.0, 0.8, 0.0, 1.0], dtype=torch.float32, device=device
        )
        pad_top_p = torch.full((8,), 0.95, dtype=torch.float32, device=device)
        pad_top_k = torch.full((8,), 20, dtype=torch.int32, device=device)
        pad_seeds = torch.arange(8, dtype=torch.int64, device=device) * 997 + 42

        d_out = run_simulated_tp8(
            pad_logits,
            temperatures=pad_temps,
            top_p=pad_top_p,
            top_k=pad_top_k,
            rng_seeds=pad_seeds,
            vocab_size=pad_vocab,
            max_top_k_hint=20,
        )
        r_out = sample_tp8_logits(
            pad_logits,
            temperatures=pad_temps,
            top_p=pad_top_p,
            top_k=pad_top_k,
            rng_seeds=pad_seeds,
            world_size=1,
            vocab_size=pad_vocab,
            return_top2=True,
            max_top_k_hint=0,
            no_truncation_hint=False,
        )
        for idx, name in enumerate(("tokens", "logits", "ru_tokens", "ru_logits")):
            assert torch.equal(d_out[idx], r_out[idx]), f"pad_vocab={pad_vocab} {name} mismatch"
        assert int(d_out[0].max().item()) < pad_vocab
        assert int(d_out[2].max().item()) < pad_vocab
        assert d_out[0][0].item() == 0 and d_out[2][0].item() == 1
        assert d_out[0][1].item() == local_v + 9 and d_out[2][1].item() == 4 * local_v + 2

    # Case 3 (PR #301 round-2 review repro): Batch-composition invariance for stochastic Top-K.
    # A target request (T=1.0, top_k=2, fixed seed) on BF16 all-zero logits AND multi-rank tied
    # logits must sample the exact same token/logit/runner-up regardless of other co-batched
    # requests' top_k (`[2, 2]` vs `[2, 20]` vs `[2, 48]`).
    bf16_zeros_a = torch.zeros((2, full_v), dtype=torch.bfloat16, device=device)
    bf16_zeros_b = torch.zeros((2, full_v), dtype=torch.bfloat16, device=device)
    bf16_zeros_c = torch.zeros((2, full_v), dtype=torch.bfloat16, device=device)
    for seed_val in (0, 1, 2, 7, 42, 999):
        t_pair = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
        p_pair = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
        s_pair = torch.tensor([seed_val, seed_val + 100], dtype=torch.int64, device=device)
        out_a = run_simulated_tp8(
            bf16_zeros_a,
            temperatures=t_pair,
            top_p=p_pair,
            top_k=torch.tensor([2, 2], dtype=torch.int32, device=device),
            rng_seeds=s_pair,
            vocab_size=full_v,
            max_top_k_hint=2,
        )
        out_b = run_simulated_tp8(
            bf16_zeros_b,
            temperatures=t_pair,
            top_p=p_pair,
            top_k=torch.tensor([2, 20], dtype=torch.int32, device=device),
            rng_seeds=s_pair,
            vocab_size=full_v,
            max_top_k_hint=20,
        )
        out_c = run_simulated_tp8(
            bf16_zeros_c,
            temperatures=t_pair,
            top_p=p_pair,
            top_k=torch.tensor([2, 48], dtype=torch.int32, device=device),
            rng_seeds=s_pair,
            vocab_size=full_v,
            max_top_k_hint=48,
        )
        for idx, name in enumerate(("tokens", "logits", "ru_tokens", "ru_logits")):
            assert torch.equal(out_a[idx][0:1], out_b[idx][0:1]), (
                f"seed={seed_val} top_k=[2,2] vs [2,20] {name} drift!"
            )
            assert torch.equal(out_a[idx][0:1], out_c[idx][0:1]), (
                f"seed={seed_val} top_k=[2,2] vs [2,48] {name} drift!"
            )
        assert out_a[0][0].item() in (0, 1)
        assert out_b[0][1].item() in range(20)
        assert out_c[0][1].item() in range(48)

    # Case 4: Cross-rank tie clusters + special IEEE-754 values (-0.0, +0.0, -inf, +inf, NaN,
    # negatives) verifying `_deterministic_topk_with_ids` order and batch-composition invariance.
    edge_vals = torch.tensor(
        [
            [
                float("nan"),
                float("-inf"),
                -1e20,
                -2.0,
                -2.0,
                -1e-30,
                -0.0,
                0.0,
                1e-30,
                3.5,
                3.5,
                1e20,
                float("inf"),
                float("inf"),
            ]
        ],
        dtype=torch.float32,
        device=device,
    )
    tv, ti = sampler_mod._deterministic_topk_with_ids(edge_vals, None, k=14)
    # Expected strict order by (-clean_val, +id):
    # +inf (12, 13), 1e20 (11), 3.5 (9, 10), 1e-30 (8), +/-0.0 (6, 7),
    # -1e-30 (5), -2.0 (3, 4), -1e20 (2), -inf / nan (0, 1) -> indices 0 and 1 both map to -inf.
    assert ti[0].tolist() == [12, 13, 11, 9, 10, 8, 6, 7, 5, 3, 4, 2, 0, 1]
    assert torch.isinf(tv[0, 0]) and tv[0, 0] > 0
    assert torch.isneginf(tv[0, 12]) and torch.isneginf(tv[0, 13])

    # Cross-rank multi-tier ties: 32 tokens tied at +3.5 across all 8 ranks, 32 at -1.25.
    tied = torch.full((4, full_v), -5.0, dtype=torch.bfloat16, device=device)
    for r in range(world_size):
        for off in (3, 11, 27, 45):
            tied[:, r * local_v + off] = 3.5
        for off in (1, 9, 19, 33):
            tied[:, r * local_v + off] = -1.25
    # Row 0: greedy (T=0.0), Row 1: stochastic top_k=2, Row 2: stochastic top_k=7, Row 3: companion
    t_mix = torch.tensor([0.0, 0.8, 0.9, 1.0], dtype=torch.float32, device=device)
    p_mix = torch.tensor([1.0, 0.95, 0.95, 0.95], dtype=torch.float32, device=device)
    s_mix = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device=device)
    res_k7 = run_simulated_tp8(
        tied,
        temperatures=t_mix,
        top_p=p_mix,
        top_k=torch.tensor([2, 2, 7, 7], dtype=torch.int32, device=device),
        rng_seeds=s_mix,
        vocab_size=full_v,
        max_top_k_hint=7,
    )
    res_k40 = run_simulated_tp8(
        tied,
        temperatures=t_mix,
        top_p=p_mix,
        top_k=torch.tensor([2, 2, 7, 40], dtype=torch.int32, device=device),
        rng_seeds=s_mix,
        vocab_size=full_v,
        max_top_k_hint=40,
    )
    for idx, name in enumerate(("tokens", "logits", "ru_tokens", "ru_logits")):
        assert torch.equal(res_k7[idx][:3], res_k40[idx][:3]), (
            f"tied multi-tier {name} drifted when companion top_k changed 7 -> 40"
        )
    # Row 0 greedy must pick lowest global IDs with +3.5: rank 0 offsets 3 and 11.
    assert res_k7[0][0].item() == 3 and res_k7[2][0].item() == 11
    # Row 1 (top_k=2) must pick from {3, 11}; Row 2 (top_k=7) from the first 7 lowest global IDs.
    assert res_k7[0][1].item() in (3, 11)
    first7 = [3, 11, 27, 45, local_v + 3, local_v + 11, local_v + 27]
    assert res_k7[0][2].item() in first7


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_dist_topk_cross_path_batch_invariance_128_129_0(
    device_str: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #301 round-3 regression: a target request (T=1.0, top_k=2) must produce bit-identical
    `(token, logit, runner_up_token, runner_up_logit)` across the distributed Top-K threshold
    (`top_k=[2, 2]`, `[2, 20]`, `[2, 128]`) AND full-gather fallback (`[2, 129]`, `[2, 0]`) on
    8-rank TP BF16 all-zero logits, cross-rank tie clusters, and padded vocabularies."""
    import xengine_worker.sampler as sampler_mod

    device = torch.device(device_str)
    world_size = 8
    local_v = 256
    full_v = world_size * local_v

    def run_tp8_with_path_check(
        full_logits: torch.Tensor,
        *,
        temperatures: torch.Tensor,
        top_p: torch.Tensor,
        top_k: torch.Tensor,
        rng_seeds: torch.Tensor,
        vocab_size: int | None,
        max_top_k_hint: int,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        tuple[int, torch.dtype | None],
    ]:
        shards = [
            full_logits[:, r * local_v : (r + 1) * local_v].contiguous() for r in range(world_size)
        ]
        captured: list[torch.Tensor | None] = [None] * world_size
        collect_flag = True
        cur_rank = 0
        pkt_width = -1
        pkt_dtype: torch.dtype | None = None

        class _CollectStop(Exception):
            pass

        def fake_get_rank(group: object = None) -> int:
            del group
            return cur_rank

        def fake_all_gather(
            output_tensor: torch.Tensor,
            input_tensor: torch.Tensor,
            group: object = None,
        ) -> None:
            nonlocal pkt_width, pkt_dtype
            del group
            pkt_width = int(input_tensor.shape[-1])
            pkt_dtype = input_tensor.dtype
            if collect_flag:
                captured[cur_rank] = input_tensor.clone()
                raise _CollectStop()
            for r in range(world_size):
                pkt = captured[r]
                assert pkt is not None
                output_tensor[r].copy_(pkt)

        monkeypatch.setattr(sampler_mod.dist, "get_rank", fake_get_rank)
        monkeypatch.setattr(sampler_mod.dist, "all_gather_into_tensor", fake_all_gather)

        sentinel_group = object()
        for r in range(world_size):
            collect_flag = True
            cur_rank = r
            try:
                sample_tp8_logits(
                    shards[r],
                    temperatures=temperatures,
                    top_p=top_p,
                    top_k=top_k,
                    rng_seeds=rng_seeds,
                    tp_group=sentinel_group,
                    world_size=world_size,
                    vocab_size=vocab_size,
                    return_top2=True,
                    max_top_k_hint=max_top_k_hint,
                    no_truncation_hint=False,
                )
            except _CollectStop:
                pass

        outs = []
        for r in range(world_size):
            collect_flag = False
            cur_rank = r
            outs.append(
                sample_tp8_logits(
                    shards[r],
                    temperatures=temperatures,
                    top_p=top_p,
                    top_k=top_k,
                    rng_seeds=rng_seeds,
                    tp_group=sentinel_group,
                    world_size=world_size,
                    vocab_size=vocab_size,
                    return_top2=True,
                    max_top_k_hint=max_top_k_hint,
                    no_truncation_hint=False,
                )
            )
        for r in range(1, world_size):
            for idx in range(4):
                assert torch.equal(outs[r][idx], outs[0][idx])
        return outs[0], (pkt_width, pkt_dtype)

    bf16_zeros = torch.zeros((2, full_v), dtype=torch.bfloat16, device=device)
    temps = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)
    top_p = torch.tensor([1.0, 1.0], dtype=torch.float32, device=device)

    # Exact reviewer repro: companion top_k sweeps across distributed (2, 20, 128) and
    # full-gather fallback (129 finite Top-K, 0 full-vocab sort).
    configs = [
        (2, 2, (4, torch.int32)),          # distributed: packed int32 (2 * 2)
        (20, 20, (40, torch.int32)),       # distributed: packed int32 (2 * 20)
        (128, 128, (256, torch.int32)),    # distributed boundary: packed int32 (2 * 128)
        (129, 129, (local_v, torch.bfloat16)),  # fallback finite Top-K (>128): full gather bf16
        (0, 0, (local_v, torch.bfloat16)),      # fallback full-vocab sort (top_k=0): full gather bf16
    ]
    for seed_val in (0, 1, 2, 7, 42, 999):
        seeds = torch.tensor([seed_val, seed_val + 100], dtype=torch.int64, device=device)
        ref = sample_tp8_logits(
            bf16_zeros,
            temperatures=temps,
            top_p=top_p,
            top_k=torch.tensor([2, 0], dtype=torch.int32, device=device),
            rng_seeds=seeds,
            world_size=1,
            vocab_size=full_v,
            return_top2=True,
            max_top_k_hint=0,
            no_truncation_hint=False,
        )
        baseline = None
        for other_k, hint_k, expected_pkt in configs:
            out, pkt_info = run_tp8_with_path_check(
                bf16_zeros,
                temperatures=temps,
                top_p=top_p,
                top_k=torch.tensor([2, other_k], dtype=torch.int32, device=device),
                rng_seeds=seeds,
                vocab_size=full_v,
                max_top_k_hint=hint_k,
            )
            assert pkt_info == expected_pkt, (
                f"other_k={other_k} hint_k={hint_k}: expected pkt={expected_pkt}, got {pkt_info}"
            )
            if baseline is None:
                baseline = out
            for idx, name in enumerate(("tokens", "logits", "ru_tokens", "ru_logits")):
                assert torch.equal(out[idx][0:1], baseline[idx][0:1]), (
                    f"seed={seed_val} other_k={other_k} {name} drifted across paths!"
                )
                assert torch.equal(out[idx][0:1], ref[idx][0:1]), (
                    f"seed={seed_val} other_k={other_k} {name} drifted from full-vocab ref!"
                )
            assert out[0][0].item() in (0, 1)
            assert out[2][0].item() in (0, 1) and out[2][0].item() != out[0][0].item()

    # Also verify cross-path invariance under padded vocab + cross-rank tie clusters.
    pad_vocab = 7 * local_v + 13
    tied_pad = torch.full((2, full_v), -4.0, dtype=torch.bfloat16, device=device)
    for r in range(world_size):
        tied_pad[:, r * local_v + 5] = 2.5
        tied_pad[:, r * local_v + 17] = 2.5
    tied_pad[:, pad_vocab:] = 999.0
    seeds_pad = torch.tensor([2, 102], dtype=torch.int64, device=device)
    out_128, _ = run_tp8_with_path_check(
        tied_pad,
        temperatures=temps,
        top_p=top_p,
        top_k=torch.tensor([2, 128], dtype=torch.int32, device=device),
        rng_seeds=seeds_pad,
        vocab_size=pad_vocab,
        max_top_k_hint=128,
    )
    out_129, _ = run_tp8_with_path_check(
        tied_pad,
        temperatures=temps,
        top_p=top_p,
        top_k=torch.tensor([2, 129], dtype=torch.int32, device=device),
        rng_seeds=seeds_pad,
        vocab_size=pad_vocab,
        max_top_k_hint=129,
    )
    out_0, _ = run_tp8_with_path_check(
        tied_pad,
        temperatures=temps,
        top_p=top_p,
        top_k=torch.tensor([2, 0], dtype=torch.int32, device=device),
        rng_seeds=seeds_pad,
        vocab_size=pad_vocab,
        max_top_k_hint=0,
    )
    for other_label, candidate in (("129", out_129), ("0", out_0)):
        for idx, name in enumerate(("tokens", "logits", "ru_tokens", "ru_logits")):
            assert torch.equal(out_128[idx][0:1], candidate[idx][0:1]), (
                f"padded tie cross-path 128 vs {other_label} {name} mismatch!"
            )
    assert out_128[0][0].item() in (5, 17)
    assert int(out_0[0].max().item()) < pad_vocab
