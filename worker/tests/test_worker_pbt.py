# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Zero-dependency deterministic property-based tests with shrinking for xengine_worker.

Runs in lightweight CPU-only CI (pure Python + NumPy) with zero extra package
dependencies, and additionally exercises torch-backed runner primitives when torch
is available.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from xengine_worker.shm_bridge import DECODE_GRAPH_BUCKETS, select_decode_bucket
from xengine_worker.spec_decode import seq_results, verify_batch, verify_greedy


def _shrink_int_pair(predicate, a: int, b: int) -> tuple[int, int]:
    """Monotonically shrink a failing (a, b) pair toward minimal boundary inputs."""
    cur_a, cur_b = a, b
    for _ in range(32):
        progressed = False
        for cand_a in (cur_a // 2, cur_a - 1):
            if cand_a >= 0 and cand_a < cur_a and not predicate(cand_a, cur_b):
                cur_a = cand_a
                progressed = True
                break
        if progressed:
            continue
        for cand_b in (cur_b // 2, cur_b - 1):
            if cand_b >= 1 and cand_b < cur_b and not predicate(cur_a, cand_b):
                cur_b = cand_b
                progressed = True
                break
        if not progressed:
            break
    return cur_a, cur_b


def test_pbt_select_decode_bucket_minimality_idempotence_monotonicity() -> None:
    rng = random.Random(20261202)
    max_defined = DECODE_GRAPH_BUCKETS[-1]

    def holds(num_seqs: int, max_bucket: int) -> bool:
        if num_seqs <= 0 or max_bucket <= 0 or num_seqs > max_bucket:
            try:
                select_decode_bucket(num_seqs, max_bucket)
            except ValueError:
                return True
            return False
        allowed = sorted({b for b in DECODE_GRAPH_BUCKETS if b <= max_bucket} | {max_bucket})
        b = select_decode_bucket(num_seqs, max_bucket)
        if b < num_seqs or b not in allowed:
            return False
        # Minimality
        if any(cand < b and cand >= num_seqs for cand in allowed):
            return False
        # Idempotence
        if select_decode_bucket(b, max_bucket) != b:
            return False
        # Monotonicity
        if num_seqs < max_bucket and select_decode_bucket(num_seqs + 1, max_bucket) < b:
            return False
        return True

    for trial in range(400):
        num_seqs = rng.randint(0, max_defined + 32)
        max_bucket = rng.choice([1, 4, 16, 32, 64, 128, 256, rng.randint(1, max_defined + 16)])
        if not holds(num_seqs, max_bucket):
            sa, sb = _shrink_int_pair(holds, num_seqs, max_bucket)
            pytest.fail(
                f"select_decode_bucket PBT failed on trial {trial}: "
                f"shrunk=(num_seqs={sa}, max_bucket={sb})"
            )


def test_pbt_verify_greedy_and_varlen_batch_invariants() -> None:
    rng = random.Random(20261203)

    for trial in range(250):
        num_seqs = rng.randint(1, 6)
        qsl = [0]
        preds: list[int] = []
        lp_bits: list[int] = []
        toks: list[int] = []
        sample_rows: list[int] = []
        req_slots: list[int] = []
        expected_slots: list[tuple[int, int, list[int]]] = []

        used_slots = rng.sample(range(1, 64), k=num_seqs)
        for batch_idx, slot in enumerate(used_slots):
            is_partial = rng.random() < 0.25
            width = rng.randint(1, 6)
            base = qsl[-1]
            seq_toks = [rng.randint(1, 12) for _ in range(width)]
            # Construct predictions with controllable match prefix
            seq_preds = []
            for j in range(width):
                if j + 1 < width and rng.random() < 0.6:
                    seq_preds.append(seq_toks[j + 1])
                else:
                    seq_preds.append(rng.randint(1, 12))
            seq_lps = [rng.randint(0, 10_000) for _ in range(width)]

            toks.extend(seq_toks)
            req_slots.extend([slot] * width)
            qsl.append(base + width)

            if not is_partial:
                sample_rows.extend(range(base, base + width))
                preds.extend(seq_preds)
                lp_bits.extend(seq_lps)
                exp_acc = verify_greedy(seq_preds, seq_toks)
                # Direct verify_greedy invariants
                assert 1 <= len(exp_acc) <= width
                for k in range(len(exp_acc) - 1):
                    assert exp_acc[k] == seq_toks[k + 1]
                if len(exp_acc) < width:
                    assert exp_acc[-1] != seq_toks[len(exp_acc)]
                expected_slots.append((slot, batch_idx, exp_acc))

        verified = verify_batch(
            predictions=np.array(preds, dtype=np.int32),
            logprob_bits=np.array(lp_bits, dtype=np.int32),
            token_ids=np.array(toks, dtype=np.int32),
            sample_rows=np.array(sample_rows, dtype=np.int32),
            query_start_loc=np.array(qsl, dtype=np.int32),
            req_slot_ids=np.array(req_slots, dtype=np.int32),
        )
        assert len(verified) == len(expected_slots), f"trial {trial} count mismatch"
        for item, (slot, bidx, exp_acc) in zip(verified, expected_slots, strict=True):
            assert item.req_slot == slot
            assert item.batch_index == bidx
            assert item.accepted_tokens == exp_acc
            assert len(item.accepted_logprobs_bits) == len(exp_acc)

        drafts = {item.req_slot: [99, 100] for item in verified if item.req_slot % 2 == 0}
        res = seq_results(verified, drafts)
        assert len(res) == len(verified)
        for r, item in zip(res, verified, strict=True):
            assert r.req_slot == item.req_slot
            assert r.accepted_tokens == item.accepted_tokens
            assert r.next_draft_tokens == drafts.get(item.req_slot, [])


def test_pbt_swa_page_pool_when_torch_available() -> None:
    try:
        from xengine_worker.models._deepseek_v41_sail_helpers import _SwaPagePool
    except ImportError as exc:
        pytest.skip(f"torch-backed _SwaPagePool import skipped: {exc}")

    rng = random.Random(20261204)
    # Randomized _SwaPagePool pinning, LRU eviction & invalidate_mla_pages conservation checks.
    for _ in range(50):
        num_seqs = rng.randint(1, 4)
        mla_dummy = 64
        bt_w = 8
        active_pt = np.full((num_seqs, bt_w), mla_dummy, dtype=np.int32)
        next_page = 1
        for i in range(num_seqs):
            n_pages = rng.randint(1, 6)
            for c in range(n_pages):
                active_pt[i, c] = next_page
                next_page += 1
        pos_max = np.array(
            [rng.randint(0, int((active_pt[i] != mla_dummy).sum()) * 128 - 1) for i in range(num_seqs)],
            dtype=np.int64,
        )
        pos_min = np.array([rng.randint(0, int(pm)) for pm in pos_max], dtype=np.int64)
        needed_pages = sum(
            int(min(bt_w - 1, int(pos_max[i]) // 128) - max(0, (int(pos_min[i]) - 127) // 128) + 1)
            for i in range(num_seqs)
        )
        num_swa = needed_pages + rng.randint(1, 4)
        pool = _SwaPagePool(num_swa_pages=num_swa, mla_dummy_vb=mla_dummy)

        swa_pt = pool.map_active_windows(active_pt, pos_min, pos_max)
        mapped_mla: list[int] = []
        for i in range(num_seqs):
            p_lo = max(0, (int(pos_min[i]) - 127) // 128)
            p_hi = min(bt_w - 1, int(pos_max[i]) // 128)
            for col in range(p_lo, p_hi + 1):
                mp = int(active_pt[i, col])
                if 0 < mp < mla_dummy:
                    sp = int(swa_pt[i, col])
                    assert 1 <= sp <= num_swa
                    assert int(pool.lookup(np.array([mp]))[0]) == sp
                    mapped_mla.append(mp)
        assert int(pool.lookup(np.array([mla_dummy]))[0]) == pool.swa_dummy_vb

        # Invalidate a subset (DRAM H2D reload) and assert exact page conservation.
        if mapped_mla:
            drop = mapped_mla[: max(1, len(mapped_mla) // 2)]
            pool.invalidate_mla_pages(drop)
            for mp in drop:
                assert int(pool.lookup(np.array([mp]))[0]) == 0
            assert len(pool._free) + len(pool._lru) == num_swa


def _numpy_sample_reference(
    logits: np.ndarray,
    temperatures: np.ndarray,
    top_k: np.ndarray,
    top_p: np.ndarray,
    u_vals: np.ndarray,
    *,
    max_top_k_hint: int = 0,
    mask_bits: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy mirror of `xengine_worker.sampler.sample_tp8_logits` for CPU-only PBT."""
    bsz, vocab_dim = logits.shape
    logits_f32 = logits.astype(np.float32, copy=True)
    if mask_bits is not None:
        logits_f32 = np.where(mask_bits, logits_f32, -np.inf)
    greedy = np.argmax(logits_f32, axis=-1)
    safe_temp = np.maximum(temperatures.astype(np.float32), 1e-6)[:, None]
    scaled = logits_f32 / safe_temp

    # Stable descending sort matching torch.sort / torch.topk tie order
    full_order = np.argsort(-scaled, axis=-1, kind="stable")
    if 0 < max_top_k_hint < vocab_dim:
        sort_dim = min(vocab_dim, max(2, max_top_k_hint))
        sorted_indices = full_order[:, :sort_dim]
    else:
        sort_dim = vocab_dim
        sorted_indices = full_order
    sorted_logits = np.take_along_axis(scaled, sorted_indices, axis=-1)

    rank_idx = np.arange(sort_dim, dtype=np.int32)[None, :]
    eff_tk = np.where(top_k > 0, top_k, sort_dim).astype(np.int32)
    keep_k = rank_idx < eff_tk[:, None]
    masked = np.where(keep_k, sorted_logits, -np.inf)

    row_max = np.max(masked, axis=-1, keepdims=True)
    shifted = np.where(np.isfinite(row_max), masked - row_max, -np.inf)
    exp_v = np.exp(shifted)
    probs = exp_v / np.sum(exp_v, axis=-1, keepdims=True)
    cumprobs = np.cumsum(probs, axis=-1)
    prior = cumprobs - probs
    keep_p = (prior < top_p.astype(np.float32)[:, None]) | (rank_idx == 0)
    filtered = np.where(keep_p, probs, 0.0)
    raw_cdf = np.cumsum(filtered, axis=-1)
    total_prob = raw_cdf[:, -1:]
    thresholds = u_vals.astype(np.float32)[:, None] * total_prob

    sampled = np.empty(bsz, dtype=np.int64)
    for r in range(bsz):
        idx = int(np.searchsorted(raw_cdf[r], thresholds[r, 0], side="left"))
        idx = min(idx, sort_dim - 1)
        sampled[r] = sorted_indices[r, idx]
    valid = (temperatures > 0.0) & np.isfinite(total_prob[:, 0]) & (total_prob[:, 0] > 0.0)
    final_toks = np.where(valid, sampled, greedy).astype(np.int32)
    runner_up = np.where(final_toks == greedy, sorted_indices[:, 1], greedy).astype(np.int32)
    return final_toks, runner_up


def test_pbt_sampler_topk_hint_math_equivalence_numpy_with_shrink() -> None:
    """CPU-only PBT verifying `max_top_k_hint` fast-path mathematical equivalence and mask safety."""
    rng = random.Random(20261205)

    for trial in range(250):
        vocab_dim = rng.randint(4, 128)
        bsz = rng.randint(1, 8)
        np_rng = np.random.default_rng(10_000 + trial)
        logits = np_rng.normal(0.0, 2.5, size=(bsz, vocab_dim)).astype(np.float32)
        temps = np.array([0.0 if rng.random() < 0.25 else rng.uniform(0.1, 1.5) for _ in range(bsz)], dtype=np.float32)
        top_k = np.array(
            [0 if rng.random() < 0.2 else rng.randint(1, min(vocab_dim, 32)) for _ in range(bsz)],
            dtype=np.int32,
        )
        top_p = np.array([rng.choice([0.1, 0.5, 0.9, 1.0]) for _ in range(bsz)], dtype=np.float32)
        u_vals = np.array([rng.random() for _ in range(bsz)], dtype=np.float32)

        # Random legal bitmask with >= 1 allowed token per row
        mask_bits = np.ones((bsz, vocab_dim), dtype=bool)
        for r in range(bsz):
            if rng.random() < 0.5:
                allowed_cnt = rng.randint(1, vocab_dim)
                allowed_cols = rng.sample(range(vocab_dim), k=allowed_cnt)
                mask_bits[r, :] = False
                mask_bits[r, allowed_cols] = True

        # Contract from `_deepseek_v41_common.py`: positive hint ONLY when all rows have top_k > 0.
        max_top_k_hint = int(top_k.max()) if bool((top_k > 0).all()) else 0
        toks_ref, ru_ref = _numpy_sample_reference(
            logits, temps, top_k, top_p, u_vals, max_top_k_hint=0, mask_bits=mask_bits
        )
        toks_fast, ru_fast = _numpy_sample_reference(
            logits, temps, top_k, top_p, u_vals, max_top_k_hint=max_top_k_hint, mask_bits=mask_bits
        )
        assert np.array_equal(toks_fast, toks_ref), (
            f"trial {trial}: top_k fast-path diverged (vocab={vocab_dim}, hint={max_top_k_hint})"
        )
        assert np.array_equal(ru_fast, ru_ref), (
            f"trial {trial}: runner_up diverged (vocab={vocab_dim}, hint={max_top_k_hint})"
        )
        # Mask isolation invariant: masked-out tokens must NEVER be sampled.
        for r in range(bsz):
            assert mask_bits[r, int(toks_fast[r])], (
                f"trial {trial} row {r}: sampled masked-out token {int(toks_fast[r])}"
            )
            # Greedy & top_k==1 rows must match exact argmax over allowed logits.
            if temps[r] == 0.0 or top_k[r] == 1:
                masked_row = np.where(mask_bits[r], logits[r], -np.inf)
                assert int(toks_fast[r]) == int(np.argmax(masked_row))


def test_pbt_sample_tp8_logits_topk_hint_equivalence_when_torch_available() -> None:
    """Real PyTorch PBT verifying `sample_tp8_logits(..., max_top_k_hint)` == full `torch.sort`."""
    try:
        import torch
        from xengine_worker.sampler import sample_tp8_logits
    except ImportError as exc:
        pytest.skip(f"torch-backed sampler PBT skipped: {exc}")

    rng = random.Random(20261206)
    for trial in range(120):
        vocab_dim = rng.randint(4, 96)
        bsz = rng.randint(1, 6)
        g = torch.Generator().manual_seed(50_000 + trial)
        logits = torch.randn((bsz, vocab_dim), generator=g, dtype=torch.float32)
        temps = torch.tensor(
            [0.0 if rng.random() < 0.25 else rng.uniform(0.1, 1.5) for _ in range(bsz)],
            dtype=torch.float32,
        )
        # Force all rows top_k > 0 in 75% of trials to heavily stress max_top_k_hint > 0.
        all_pos = rng.random() < 0.75
        top_k_list = [
            rng.randint(1, min(vocab_dim, 24)) if (all_pos or rng.random() < 0.7) else 0
            for _ in range(bsz)
        ]
        top_k = torch.tensor(top_k_list, dtype=torch.int32)
        top_p = torch.tensor([rng.choice([0.1, 0.5, 0.9, 1.0]) for _ in range(bsz)], dtype=torch.float32)
        seeds = torch.tensor([rng.randint(1, 1_000_000) for _ in range(bsz)], dtype=torch.int64)
        max_hint = max(top_k_list) if all(k > 0 for k in top_k_list) else 0

        ref = sample_tp8_logits(
            logits,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            rng_seeds=seeds,
            world_size=1,
            return_top2=True,
            max_top_k_hint=0,
        )
        fast = sample_tp8_logits(
            logits,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            rng_seeds=seeds,
            world_size=1,
            return_top2=True,
            max_top_k_hint=max_hint,
        )
        assert torch.equal(fast[0], ref[0]), f"trial {trial}: sampled tokens diverged (hint={max_hint})"
        assert torch.allclose(fast[1], ref[1], atol=1e-6), f"trial {trial}: sampled logits diverged"
        assert torch.equal(fast[2], ref[2]), f"trial {trial}: runner_up tokens diverged"
        assert torch.allclose(fast[3], ref[3], atol=1e-6), f"trial {trial}: runner_up logits diverged"



def test_dsv41_swa_chunk_pages_and_reuse() -> None:
    pytest.importorskip("torch")
    from xengine_worker.models._deepseek_v41_sail_helpers import _SwaPagePool

    table = np.arange(1, 129, dtype=np.int32)[None, :]
    for offset in range(128):
        pool = _SwaPagePool(num_swa_pages=18, mla_dummy_vb=129)
        prev = {}
        for start in range(offset, 16384, 2048):
            stop = min(start + 2048, 16384)
            mapped = pool.map_active_windows(table, np.array([start]), np.array([stop - 1]))[0]
            required = {pos // 128 for pos in range(max(start - 127, 0), stop)}
            assert set(np.flatnonzero(mapped)) == required
            slots = {col: int(mapped[col]) for col in required}
            assert len(set(slots.values())) == len(required)
            assert all(1 <= slot <= 18 for slot in slots.values())
            assert all(slots[col] == prev[col] for col in prev.keys() & required)
            prev = slots

    pool = _SwaPagePool(num_swa_pages=17, mla_dummy_vb=129)
    with pytest.raises(RuntimeError, match="SWA page pool exhausted"):
        pool.map_active_windows(table, np.array([2049]), np.array([4096]))
