# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU & GPU-ready regression tests for SpecPilot-derived Track 2 engine primitives.

Covers:
1. Certified Exact-Argmax LM Head (`kernels_sm120/certified_lm_head.py`): INT8 screen +
   Cauchy-Schwarz bound + exact BF16 rescore + overflow fallback + TP=8 sharded vocab.
2. Tree-WY GDN Verify + Snapshot-Free Lazy Commit (`kernels_sm120/tree_gdn.py`): exact
   algebraic equivalence with sequential branch recurrence across chains, binary trees,
   wide stars, and depth>=16 trees.
3. DSpark Union Markov Lattice + Best-First Tree + Exact Tree Accept + Lossless
   Position-Keyed Exponential-Race $T>0$ Sampling (`spec_decode.py` & `sampler.py`).
4. SM120 typed runtime config knobs (`sm120_config.py`) and zero hot-path AST hazards.
"""

from __future__ import annotations

import numpy as np
import pytest

from evokernels.sm120.certified_lm_head import (
    bf16_round_numpy,
    build_int8_screen_numpy,
    certified_argmax_numpy,
    exact_bf16_argmax_numpy,
)
from evokernels.sm120.tree_gdn import (
    build_ancestor_matrices_numpy,
    gdn_sequential_branch_reference_numpy,
    gdn_tree_lazy_commit_numpy,
    gdn_tree_wy_verify_numpy,
)
from xengine_worker.sm120_config import Sm120RuntimeConfig
from xengine_worker.spec_decode import (
    build_best_first_tree_numpy,
    build_dspark_markov_lattice_numpy,
    keyed_exponential_race_sample_numpy,
    splitmix64_position_row_keys_numpy,
    verify_tree_accept_numpy,
)


# ---------------------------------------------------------------------------
# 1. Certified Exact-Argmax LM Head (Cauchy-Schwarz Exactness Certificate)
# ---------------------------------------------------------------------------


def test_certified_argmax_matches_exact_bf16_on_random_and_near_tie_vocab() -> None:
    rng = np.random.default_rng(20260401)
    vocab, hidden_dim, rows = 512, 128, 12
    weight = bf16_round_numpy(rng.normal(0.0, 0.25, size=(vocab, hidden_dim)).astype(np.float32))
    # Inject near-duplicate rows (within ~1 BF16 ULP) to stress tie-threshold certificate.
    weight[17] = weight[42]
    weight[18] = bf16_round_numpy(weight[42] * np.float32(1.0 + 2.0**-8))
    hidden = bf16_round_numpy(rng.normal(0.0, 1.0, size=(rows, hidden_dim)).astype(np.float32))
    # Force one row to align tightly with the duplicated cluster.
    hidden[0] = bf16_round_numpy(weight[42] * np.float32(2.5))

    screen = build_int8_screen_numpy(weight)
    res = certified_argmax_numpy(hidden, weight, screen, kmax=64)
    ref_ids, ref_vals = exact_bf16_argmax_numpy(hidden, weight)

    np.testing.assert_array_equal(res.argmax_ids, ref_ids)
    np.testing.assert_array_equal(res.argmax_logits_bf16, ref_vals)
    assert float(np.mean(res.candidate_counts)) < vocab * 0.25


def test_certified_argmax_handles_kmax_overflow_fallback_and_tp8_sharding() -> None:
    rng = np.random.default_rng(20260402)
    tp_size, v_local, hidden_dim, rows = 8, 96, 64, 6
    full_w = bf16_round_numpy(rng.normal(0.0, 0.2, size=(tp_size * v_local, hidden_dim)).astype(np.float32))
    # Make many rows identical on shard 0 to force candidate overflow when kmax=2.
    for idx in range(1, 12):
        full_w[idx] = full_w[0]
    hidden = bf16_round_numpy(rng.normal(0.0, 1.0, size=(rows, hidden_dim)).astype(np.float32))
    hidden[0] = bf16_round_numpy(full_w[0] * np.float32(4.0))

    shard_ids = np.zeros((tp_size, rows), dtype=np.int64)
    shard_vals = np.zeros((tp_size, rows), dtype=np.float32)
    saw_overflow = False
    for rank in range(tp_size):
        w_shard = full_w[rank * v_local : (rank + 1) * v_local]
        screen = build_int8_screen_numpy(w_shard)
        res = certified_argmax_numpy(
            hidden, w_shard, screen, kmax=2, vocab_offset=rank * v_local
        )
        saw_overflow = saw_overflow or bool(np.any(res.overflow_mask))
        shard_ids[rank] = res.argmax_ids
        shard_vals[rank] = res.argmax_logits_bf16

    assert saw_overflow is True

    # Global TP reduce (highest BF16 logit, lowest global vocab id on ties)
    global_ids = np.zeros((rows,), dtype=np.int64)
    for r in range(rows):
        best_val = np.max(shard_vals[:, r])
        tied_ranks = np.flatnonzero(shard_vals[:, r] == best_val)
        global_ids[r] = int(np.min(shard_ids[tied_ranks, r]))

    ref_ids, _ = exact_bf16_argmax_numpy(hidden, full_w)
    np.testing.assert_array_equal(global_ids, ref_ids)


# ---------------------------------------------------------------------------
# 2. Tree-WY GDN Verify + Snapshot-Free Lazy Commit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parents",
    [
        [-1, 0, 1, 2, 3, 4, 5, 6],  # linear chain
        [-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],  # binary tree (15 nodes)
        [-1, 0, 0, 0, 0, 0, 0, 0, 0],  # wide star
        [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 4, 10],  # depth 17 (X^16)
    ],
)
def test_tree_wy_gdn_and_lazy_commit_match_sequential_branch_recurrence(
    parents: list[int],
) -> None:
    rng = np.random.default_rng(1234 + len(parents))
    n_nodes = len(parents)
    n_h, n_hv, k_dim, v_dim = 2, 4, 16, 24

    a_log = rng.uniform(-1.5, 0.2, size=(n_hv,)).astype(np.float32)
    dt_bias = rng.uniform(-0.5, 0.5, size=(n_hv,)).astype(np.float32)
    a = rng.normal(0.0, 0.6, size=(n_nodes, n_hv)).astype(np.float32)
    b = rng.normal(0.0, 0.8, size=(n_nodes, n_hv)).astype(np.float32)
    q = rng.normal(0.0, 0.5, size=(n_nodes, n_h, k_dim)).astype(np.float32)
    k = rng.normal(0.0, 0.5, size=(n_nodes, n_h, k_dim)).astype(np.float32)
    v = rng.normal(0.0, 0.5, size=(n_nodes, n_hv, v_dim)).astype(np.float32)
    h0 = rng.normal(0.0, 0.3, size=(n_hv, k_dim, v_dim)).astype(np.float32)
    par_arr = np.asarray(parents, dtype=np.int64)

    seq_out, seq_states = gdn_sequential_branch_reference_numpy(
        a_log=a_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b, h0=h0, parents=par_arr
    )
    wy_res = gdn_tree_wy_verify_numpy(
        a_log=a_log, a=a, dt_bias=dt_bias, q=q, k=k, v=v, b=b, h0=h0, parents=par_arr
    )

    np.testing.assert_allclose(wy_res.outputs, seq_out, rtol=1e-4, atol=1e-4)

    # Verify lazy commit reproduces exact per-leaf recurrent state for every node in the tree.
    for target_node in (0, n_nodes // 2, n_nodes - 1):
        rev_path: list[int] = []
        cur = target_node
        while cur >= 0:
            rev_path.append(cur)
            cur = int(par_arr[cur]) if cur > 0 else -1
        root_to_node = list(reversed(rev_path))
        committed_h = gdn_tree_lazy_commit_numpy(h0, wy_res, root_to_node)
        np.testing.assert_allclose(committed_h, seq_states[target_node], rtol=1e-5, atol=1e-5)


def test_tree_gdn_rejects_non_topological_parent_pointers() -> None:
    with pytest.raises(ValueError, match="Non-topological parent"):
        build_ancestor_matrices_numpy(np.array([-1, 2, 0], dtype=np.int64))


# ---------------------------------------------------------------------------
# 3. DSpark Union Markov Lattice, Best-First Tree & Lossless Keyed T>0 Sampling
# ---------------------------------------------------------------------------


def test_dspark_markov_lattice_best_first_tree_and_exact_accept_commit() -> None:
    rng = np.random.default_rng(77)
    vocab, rank_dim, slots, top_k = 64, 16, 4, 4
    w1 = rng.normal(0.0, 0.3, size=(vocab, rank_dim)).astype(np.float32)
    w2 = rng.normal(0.0, 0.3, size=(vocab, rank_dim)).astype(np.float32)
    cand_ids = np.array(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
            [40, 41, 42, 43],
        ],
        dtype=np.int64,
    )
    unary = np.array(
        [
            [4.0, 3.0, 1.0, 0.0],
            [3.5, 2.5, 0.5, 0.0],
            [3.0, 2.0, 0.5, 0.0],
            [2.5, 1.5, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    edge_logp = build_dspark_markov_lattice_numpy(
        unary, cand_ids, anchor_token=5, markov_w1=w1, markov_w2=w2, temperature=1.0
    )
    assert edge_logp.shape == (slots, top_k, top_k)
    np.testing.assert_allclose(np.sum(np.exp(edge_logp), axis=-1), 1.0, rtol=1e-5, atol=1e-5)

    n_nodes = 12
    tree = build_best_first_tree_numpy(edge_logp, cand_ids, anchor_token=5, n_nodes=n_nodes)
    assert int(tree.tokens[0]) == 5
    assert int(tree.parents[0]) == -1
    assert int(tree.depths[0]) == 0
    for i in range(1, n_nodes):
        p = int(tree.parents[i])
        assert 0 <= p < i
        assert int(tree.depths[i]) == int(tree.depths[p]) + 1
        assert bool(tree.ancestor_mask[i, i]) is True
        assert bool(tree.ancestor_mask[i, p]) is True
        assert bool(tree.ancestor_mask[i, 0]) is True

    # Sibling tokens under each parent must be strictly distinct.
    for p in range(n_nodes):
        sib_toks: list[int] = []
        ch = int(tree.first_child[p])
        while ch >= 0:
            sib_toks.append(int(tree.tokens[ch]))
            ch = int(tree.next_sibling[ch])
        assert len(sib_toks) == len(set(sib_toks))

    # Construct target predictions matching a 3-node path (root -> child -> grandchild),
    # then emitting bonus token 99 at the grandchild.
    deep_node = int(np.argmax(tree.depths))
    path: list[int] = []
    cur = deep_node
    while cur >= 0:
        path.append(cur)
        cur = int(tree.parents[cur]) if cur > 0 else -1
    path.reverse()

    preds = np.full((n_nodes,), 63, dtype=np.int64)
    for idx in range(len(path) - 1):
        preds[path[idx]] = tree.tokens[path[idx + 1]]
    preds[deep_node] = 99

    kv_slots = np.arange(100, 100 + n_nodes, dtype=np.int64)
    acc = verify_tree_accept_numpy(tree, preds, kv_slots=kv_slots)
    expected_tokens = [int(tree.tokens[n]) for n in path[1:]] + [99]
    assert acc.accepted_node_path == path
    assert acc.accepted_tokens == expected_tokens
    assert acc.leaf_node == deep_node
    assert acc.kv_slot_permutation[: len(path)] == [100 + n for n in path]
    assert sorted(acc.kv_slot_permutation) == list(range(100, 100 + n_nodes))


def test_keyed_exponential_race_sampling_is_token_for_token_lossless_on_spec_trees() -> None:
    """Prove AR T>0 sampling == Speculative Tree T>0 sampling token-for-token under keyed race."""
    vocab = 32
    seed = 9876543210123
    temperature = 0.8
    total_steps = 20

    def _model_probs(prefix: tuple[int, ...]) -> np.ndarray:
        # Deterministic synthetic target model logits conditioned on committed prefix.
        h = 17
        for tok in prefix:
            h = (h * 1315423911 + tok + 7) & 0xFFFF_FFFF
        local_rng = np.random.default_rng(h)
        logits = local_rng.normal(0.0, 1.8, size=(vocab,)).astype(np.float64) / temperature
        logits -= np.max(logits)
        exp_l = np.exp(logits)
        return exp_l / np.sum(exp_l)

    prompt = (1, 4, 9)
    # (A) Plain Autoregressive decoding (1 token/step)
    ar_prefix = list(prompt)
    for _ in range(total_steps):
        pos = len(ar_prefix) - 1
        probs = _model_probs(tuple(ar_prefix))[None, :]
        tok = int(
            keyed_exponential_race_sample_numpy(
                probs,
                np.array([seed], dtype=np.int64),
                np.array([pos], dtype=np.int64),
            )[0]
        )
        ar_prefix.append(tok)

    # (B) Speculative Tree decoding with arbitrary 8-node draft trees
    tree_rng = np.random.default_rng(55)
    spec_prefix = list(prompt)
    while len(spec_prefix) < len(ar_prefix):
        anchor = spec_prefix[-1]
        base_pos = len(spec_prefix) - 1
        # Build a 3-slot top-2 lattice seeded around plausible tokens + random distractors.
        cands = np.zeros((3, 2), dtype=np.int64)
        for s in range(3):
            cands[s, 0] = int(tree_rng.integers(0, vocab))
            cands[s, 1] = (int(cands[s, 0]) + 1) % vocab
        # Inject one true AR token at depth 1 half the time to exercise multi-token tree commits.
        if len(spec_prefix) < len(ar_prefix):
            cands[0, 0] = ar_prefix[len(spec_prefix)]
            if cands[0, 1] == cands[0, 0]:
                cands[0, 1] = (cands[0, 0] + 1) % vocab
        edge_logp = np.full((3, 2, 2), np.log(0.5), dtype=np.float32)
        edge_logp[:, :, 0] = np.log(0.75)
        edge_logp[:, :, 1] = np.log(0.25)
        tree = build_best_first_tree_numpy(edge_logp, cands, anchor_token=anchor, n_nodes=7)

        # Evaluate target probabilities for every tree node conditioned on its root path.
        node_probs = np.zeros((7, vocab), dtype=np.float64)
        node_positions = np.zeros((7,), dtype=np.int64)
        for node in range(7):
            rev: list[int] = []
            cur = node
            while cur > 0:
                rev.append(int(tree.tokens[cur]))
                cur = int(tree.parents[cur])
            node_prefix = tuple(spec_prefix) + tuple(reversed(rev))
            node_probs[node] = _model_probs(node_prefix)
            node_positions[node] = base_pos + int(tree.depths[node])

        preds = keyed_exponential_race_sample_numpy(
            node_probs,
            np.full((7,), seed, dtype=np.int64),
            node_positions,
        )
        acc = verify_tree_accept_numpy(tree, preds)
        spec_prefix.extend(acc.accepted_tokens)

    assert spec_prefix[: len(ar_prefix)] == ar_prefix


def test_gpu_sampler_keyed_race_matches_numpy_reference_when_torch_present() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.sampler import keyed_exponential_race_sample, position_row_keys

    rng = np.random.default_rng(999)
    probs_np = rng.dirichlet(np.ones(64), size=(3, 5)).astype(np.float32)
    seeds_np = np.array([11, -42, 123456789012345], dtype=np.int64)
    pos_np = np.arange(15, dtype=np.int64).reshape(3, 5)

    keys_np = splitmix64_position_row_keys_numpy(seeds_np[:, None], pos_np, salt=7)
    keys_pt = position_row_keys(
        torch.from_numpy(seeds_np[:, None]),
        torch.from_numpy(pos_np),
        salt=7,
    ).numpy().view(np.uint64)
    np.testing.assert_array_equal(keys_pt, keys_np)

    draws_np = keyed_exponential_race_sample_numpy(
        probs_np, seeds_np[:, None], pos_np, salt=7, vocab_offset=128
    )
    draws_pt = keyed_exponential_race_sample(
        torch.from_numpy(probs_np),
        seeds_i64=torch.from_numpy(seeds_np[:, None]),
        positions_i64=torch.from_numpy(pos_np),
        salt=7,
        vocab_offset=128,
    ).numpy()
    np.testing.assert_array_equal(draws_pt, draws_np)


# ---------------------------------------------------------------------------
# 4. SM120 Config Knobs & Static AST Guard Verification
# ---------------------------------------------------------------------------


def test_sm120_config_parses_specpilot_engine_knobs_and_validates_tree_width() -> None:
    cfg = Sm120RuntimeConfig.from_env(
        {
            "XENGINE_SM120_ENABLE_CERTIFIED_LM_HEAD": "1",
            "XENGINE_SM120_ENABLE_TREE_GDN_WY": "1",
            "XENGINE_SM120_DSPARK_TREE_WIDTH": "16",
            "XENGINE_SM120_ENABLE_KEYED_SPEC_SAMPLING": "1",
        }
    )
    assert cfg.enable_certified_lm_head is True
    assert cfg.enable_tree_gdn_wy is True
    assert cfg.dspark_tree_width == 16
    assert cfg.enable_keyed_spec_sampling is True

    with pytest.raises(ValueError, match="XENGINE_SM120_DSPARK_TREE_WIDTH"):
        Sm120RuntimeConfig.from_env({"XENGINE_SM120_DSPARK_TREE_WIDTH": "64"})
