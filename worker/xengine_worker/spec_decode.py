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

"""Shared deterministic target verification for all speculative methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from xengine_worker.shm_bridge import SeqResult


@dataclass(frozen=True)
class VerifiedSequence:
    req_slot: int
    batch_index: int
    rows: tuple[int, ...]
    accepted_tokens: list[int]
    accepted_logprobs_bits: list[int]
    runner_up_token: int = -1
    runner_up_logprob_bits: int = 0


def verify_greedy(
    predictions: list[int], input_tokens: list[int]
) -> list[int]:
    """Accept matching drafts and the first mismatching or bonus target token."""
    if not predictions or len(input_tokens) != len(predictions):
        raise ValueError("verification requires equal nonzero prediction/input rows")
    accepted = [int(predictions[0])]
    for row in range(1, len(predictions)):
        if predictions[row - 1] != input_tokens[row]:
            break
        accepted.append(int(predictions[row]))
    return accepted


def verify_batch(
    *,
    predictions: np.ndarray,
    logprob_bits: np.ndarray,
    token_ids: np.ndarray,
    sample_rows: np.ndarray,
    query_start_loc: np.ndarray,
    req_slot_ids: np.ndarray,
    runner_up_tokens: np.ndarray | None = None,
    runner_up_logprob_bits: np.ndarray | None = None,
) -> list[VerifiedSequence]:
    """Group sampled varlen rows by sequence and verify each independently."""
    n_tok = len(token_ids)
    n_samp = len(sample_rows)
    identity_samples = (
        n_samp == n_tok
        and n_samp > 0
        and int(sample_rows[0]) == 0
        and int(sample_rows[-1]) == n_samp - 1
        and bool(np.all(np.diff(sample_rows) == 1))
    )
    sample_lookup = (
        None
        if identity_samples
        else {int(row): index for index, row in enumerate(sample_rows)}
    )
    verified: list[VerifiedSequence] = []
    for seq_idx in range(len(query_start_loc) - 1):
        begin = int(query_start_loc[seq_idx])
        end = int(query_start_loc[seq_idx + 1])
        if identity_samples:
            if end <= begin:
                continue
            rows = tuple(range(begin, end))
            row_predictions = [int(predictions[r]) for r in rows]
            row_inputs = [int(token_ids[r]) for r in rows]
            accepted = verify_greedy(row_predictions, row_inputs)
            accepted_bits = [
                int(logprob_bits[r]) & 0xFFFF_FFFF
                for r in range(begin, begin + len(accepted))
            ]
            ru_tok = int(runner_up_tokens[begin]) if runner_up_tokens is not None else -1
            ru_bits = (
                int(runner_up_logprob_bits[begin]) & 0xFFFF_FFFF
                if runner_up_logprob_bits is not None
                else 0
            )
        else:
            assert sample_lookup is not None
            rows = tuple(row for row in range(begin, end) if row in sample_lookup)
            if not rows:
                continue
            sample_indices = [sample_lookup[row] for row in rows]
            row_predictions = [int(predictions[index]) for index in sample_indices]
            row_inputs = [int(token_ids[row]) for row in rows]
            accepted = verify_greedy(row_predictions, row_inputs)
            accepted_bits = [
                int(logprob_bits[index]) & 0xFFFF_FFFF
                for index in sample_indices[: len(accepted)]
            ]
            ru_tok = (
                int(runner_up_tokens[sample_indices[0]])
                if runner_up_tokens is not None
                else -1
            )
            ru_bits = (
                int(runner_up_logprob_bits[sample_indices[0]]) & 0xFFFF_FFFF
                if runner_up_logprob_bits is not None
                else 0
            )
        verified.append(
            VerifiedSequence(
                req_slot=int(req_slot_ids[rows[0]]),
                batch_index=seq_idx,
                rows=rows,
                accepted_tokens=accepted,
                accepted_logprobs_bits=accepted_bits,
                runner_up_token=ru_tok,
                runner_up_logprob_bits=ru_bits,
            )
        )
    return verified


def seq_results(
    verified: list[VerifiedSequence], drafts: dict[int, list[int]]
) -> list[SeqResult]:
    """Build rank-0 SHM results from identical verification data on every rank."""
    outputs: list[SeqResult] = []
    for sequence in verified:
        accepted = sequence.accepted_tokens
        logprobs = sequence.accepted_logprobs_bits
        next_drafts = drafts.get(sequence.req_slot, [])
        if len(accepted) == 1 and sequence.runner_up_token >= 0:
            outputs.append(
                SeqResult(
                    req_slot=sequence.req_slot,
                    accepted_token=accepted[0],
                    accepted_logprob_bits=logprobs[0],
                    runner_up_token=sequence.runner_up_token,
                    runner_up_logprob_bits=sequence.runner_up_logprob_bits,
                    next_draft_tokens=next_drafts,
                )
            )
        else:
            outputs.append(
                SeqResult(
                    req_slot=sequence.req_slot,
                    accepted_token=accepted[0],
                    accepted_logprob_bits=logprobs[0],
                    accepted_tokens=accepted,
                    accepted_logprobs_bits=logprobs,
                    next_draft_tokens=next_drafts,
                )
            )
    return outputs


# ---------------------------------------------------------------------------
# DSpark Union Markov Lattice, Best-First Speculative Tree & Keyed T>0 Race
# ---------------------------------------------------------------------------

_U64_GAMMA = np.uint64(0x9E37_79B9_7F4A_7C15)
_U64_C1 = np.uint64(0xBF58_476D_1CE4_E5B9)
_U64_C2 = np.uint64(0x94D0_49BB_1331_11EB)
_U64_KPOS = np.uint64(0xD6E8_FEB8_6659_FD93)
_U64_KSALT = np.uint64(0xA076_1D64_78BD_642F)
_INV_2POW53: float = 1.0 / float(1 << 53)


@dataclass(frozen=True)
class DraftTreePlan:
    """Topological speculative draft tree (`node 0` = root anchor, `parents[i] < i`)."""

    tokens: np.ndarray  # [N] int64
    parents: np.ndarray  # [N] int64 (-1 for root)
    depths: np.ndarray  # [N] int64 (0 for root)
    first_child: np.ndarray  # [N] int32 (-1 if leaf)
    next_sibling: np.ndarray  # [N] int32 (-1 if last sibling)
    ancestor_mask: np.ndarray  # [N, N] bool (inclusive causal tree attention mask)


@dataclass(frozen=True)
class TreeAcceptResult:
    """Exact verification outcome on a `DraftTreePlan`."""

    accepted_tokens: list[int]
    accepted_node_path: list[int]
    accepted_depth: int
    leaf_node: int
    kv_slot_permutation: list[int]


def _log_softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    row_max = np.max(arr, axis=-1, keepdims=True)
    shifted = arr - row_max
    lse = row_max + np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return (arr - lse).astype(np.float32)


def build_dspark_markov_lattice_numpy(
    unary_logits: np.ndarray,
    cand_ids: np.ndarray,
    anchor_token: int,
    markov_w1: np.ndarray,
    markov_w2: np.ndarray,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Build normalized `[S, K, K]` Markov bigram edge log-probabilities for DSpark tree drafting.

    Matches SpecPilot's `SPECPILOT_D1_DS` union-lattice formulation:
      `score[s, p, c] = unary[s, c] + <W1[pred[s, p]], W2[cand[s, c]]>`
    where `pred[0, :] = anchor_token` and `pred[s, p] = cand_ids[s - 1, p]` for `s > 0`.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    unary = np.asarray(unary_logits, dtype=np.float32)
    cands = np.asarray(cand_ids, dtype=np.int64)
    if unary.ndim != 2 or cands.shape != unary.shape:
        raise ValueError(f"Expected matching [S, K] shapes, got {unary.shape} and {cands.shape}")
    num_slots, top_k = cands.shape
    w1 = np.asarray(markov_w1, dtype=np.float32)
    w2 = np.asarray(markov_w2, dtype=np.float32)

    preds = np.empty((num_slots, top_k), dtype=np.int64)
    preds[0, :] = int(anchor_token)
    if num_slots > 1:
        preds[1:, :] = cands[:-1, :]

    pred_vecs = w1[preds]  # [S, K, R]
    succ_vecs = w2[cands]  # [S, K, R]
    bigram = np.einsum("spr,scr->spc", pred_vecs, succ_vecs, optimize=True)
    raw_scores = (unary[:, None, :] + bigram) / np.float32(temperature)
    return _log_softmax_last_axis(raw_scores)


def build_best_first_tree_numpy(
    edge_log_scores: np.ndarray,
    cand_ids: np.ndarray,
    anchor_token: int,
    *,
    n_nodes: int,
) -> DraftTreePlan:
    """Construct a best-first conditional speculative draft tree of `n_nodes` nodes (`<= 63`).

    Node `0` is `anchor_token` at depth `0` (`parents[0] = -1`). Every subsequent node `n`
    expands the highest cumulative log-probability frontier edge `(parent, cand_idx)` whose
    token is distinct from existing siblings under `parent`, guaranteeing topological order.
    """
    n = int(n_nodes)
    if n < 1 or n > 63:
        raise ValueError(f"n_nodes must be in 1..63, got {n}")
    scores = np.asarray(edge_log_scores, dtype=np.float32)
    cands = np.asarray(cand_ids, dtype=np.int64)
    if scores.ndim != 3 or cands.ndim != 2:
        raise ValueError("Expected edge_log_scores [S, K, K] and cand_ids [S, K]")
    num_slots, top_k = cands.shape
    if scores.shape != (num_slots, top_k, top_k):
        raise ValueError(f"Incompatible lattice shape {scores.shape} for cand_ids {cands.shape}")

    tokens = np.zeros((n,), dtype=np.int64)
    parents = np.full((n,), -1, dtype=np.int64)
    depths = np.zeros((n,), dtype=np.int64)
    anc_mask = np.zeros((n, n), dtype=np.bool_)
    tokens[0] = int(anchor_token)
    anc_mask[0, 0] = True

    # Frontier pool indexed by (parent_node, cand_slot_idx) -> cumulative log-prob.
    pool = np.full((n, top_k), -np.inf, dtype=np.float32)
    if num_slots > 0:
        pool[0, :] = scores[0, 0, :]

    sibling_tokens: dict[int, set[int]] = {0: set()}

    for node in range(1, n):
        best_p = -1
        best_c = -1
        best_score = -np.inf
        for p in range(node):
            p_depth = int(depths[p])
            if p_depth >= num_slots:
                continue
            used = sibling_tokens.setdefault(p, set())
            for c in range(top_k):
                sc = float(pool[p, c])
                if sc <= best_score:
                    continue
                tok = int(cands[p_depth, c])
                if tok in used:
                    pool[p, c] = -np.inf
                    continue
                best_score = sc
                best_p = p
                best_c = c
        if best_p < 0:
            raise ValueError(
                f"Cannot expand tree to n_nodes={n}; frontier exhausted at node {node}"
            )
        depth = int(depths[best_p]) + 1
        tok = int(cands[depth - 1, best_c])
        tokens[node] = tok
        parents[node] = best_p
        depths[node] = depth
        anc_mask[node, :] = anc_mask[best_p, :]
        anc_mask[node, node] = True
        sibling_tokens[best_p].add(tok)
        sibling_tokens[node] = set()
        pool[best_p, best_c] = -np.inf
        if depth < num_slots:
            pool[node, :] = np.float32(best_score) + scores[depth, best_c, :]

    first_child = np.full((n,), -1, dtype=np.int32)
    next_sibling = np.full((n,), -1, dtype=np.int32)
    for node in range(1, n):
        p = int(parents[node])
        if int(first_child[p]) < 0:
            first_child[p] = node
        else:
            sib = int(first_child[p])
            while int(next_sibling[sib]) >= 0:
                sib = int(next_sibling[sib])
            next_sibling[sib] = node

    return DraftTreePlan(
        tokens=tokens,
        parents=parents,
        depths=depths,
        first_child=first_child,
        next_sibling=next_sibling,
        ancestor_mask=anc_mask,
    )


def verify_tree_accept_numpy(
    tree: DraftTreePlan,
    target_predictions: np.ndarray,
    *,
    kv_slots: np.ndarray | None = None,
) -> TreeAcceptResult:
    """Descend `tree` from root matching `tokens[child] == target_predictions[parent]`.

    Returns accepted tokens (all matched child tokens plus the bonus token emitted at
    the terminal leaf), the accepted root-to-leaf node path, and compacted KV slot order.
    """
    preds = np.asarray(target_predictions, dtype=np.int64)
    n = int(tree.tokens.shape[0])
    if preds.shape != (n,):
        raise ValueError(f"Expected target_predictions shape ({n},), got {preds.shape}")

    cur = 0
    path = [0]
    accepted: list[int] = []
    while True:
        pred_tok = int(preds[cur])
        accepted.append(pred_tok)
        child = int(tree.first_child[cur])
        matched_child = -1
        while child >= 0:
            if int(tree.tokens[child]) == pred_tok:
                matched_child = child
                break
            child = int(tree.next_sibling[child])
        if matched_child < 0:
            break
        cur = matched_child
        path.append(cur)

    if kv_slots is not None:
        raw_slots = np.asarray(kv_slots, dtype=np.int64)
        if raw_slots.shape != (n,):
            raise ValueError(f"Expected kv_slots shape ({n},), got {raw_slots.shape}")
        path_set = set(path)
        perm = [int(raw_slots[idx]) for idx in path] + [
            int(raw_slots[idx]) for idx in range(n) if idx not in path_set
        ]
    else:
        path_set = set(path)
        perm = list(path) + [idx for idx in range(n) if idx not in path_set]

    return TreeAcceptResult(
        accepted_tokens=accepted,
        accepted_node_path=path,
        accepted_depth=len(path) - 1,
        leaf_node=cur,
        kv_slot_permutation=perm,
    )


def _splitmix64_mix_u64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = (x ^ (x >> np.uint64(30))) * _U64_C1
        z = (z ^ (z >> np.uint64(27))) * _U64_C2
        return z ^ (z >> np.uint64(31))


def splitmix64_position_row_keys_numpy(
    seeds: np.ndarray,
    positions: np.ndarray,
    salt: int = 0,
) -> np.ndarray:
    """Compute position-keyed uint64 SplitMix64 row keys matching `sampler.position_row_keys`."""
    seeds_u64 = np.asarray(seeds, dtype=np.int64).view(np.uint64)
    pos_u64 = np.asarray(positions, dtype=np.int64).view(np.uint64)
    salt_u64 = np.uint64(int(salt) & 0xFFFF_FFFF_FFFF_FFFF)
    with np.errstate(over="ignore"):
        s_mixed = _splitmix64_mix_u64(seeds_u64 + salt_u64 * _U64_KSALT)
        return _splitmix64_mix_u64(s_mixed ^ (pos_u64 * _U64_KPOS))


def keyed_exponential_race_sample_numpy(
    probs: np.ndarray,
    seeds: np.ndarray,
    positions: np.ndarray,
    *,
    salt: int = 0,
    vocab_offset: int = 0,
) -> np.ndarray:
    """Lossless position-keyed exponential-race sampler (`argmin_v E(seed, pos, v) / p_v`).

    Guarantees token-for-token equivalence between autoregressive sampling and arbitrary
    speculative draft tree verification whenever `positions` carries absolute token positions.
    """
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim < 1:
        raise ValueError("probs must have at least 1 dimension (vocab)")
    vocab = int(p.shape[-1])
    keys = splitmix64_position_row_keys_numpy(seeds, positions, salt=salt)
    v_ids = np.arange(vocab_offset + 1, vocab_offset + vocab + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        hashed = _splitmix64_mix_u64(keys[..., None] + v_ids * _U64_GAMMA)
    u53 = ((hashed >> np.uint64(11)).astype(np.float64) + 0.5) * _INV_2POW53
    exp_noise = -np.log(u53)
    race = np.where(p > 0.0, exp_noise / np.where(p > 0.0, p, 1.0), np.inf)
    return np.argmin(race, axis=-1).astype(np.int64) + int(vocab_offset)


def compute_spec_scratch_pool_plan(
    *,
    spec_method: str,
    max_seqs: int,
    max_graph_bucket: int,
    max_verify_rows: int,
    num_spec_tokens: int,
    max_spec_batch_size: int,
    decode_buckets: tuple[int, ...],
) -> tuple[int, list[int], int]:
    """Compute `(spec_scratch_seq_capacity, verify_buckets, max_spec_graph_bucket)`.

    When `max_spec_batch_size > 0` (forwarded from the scheduler's `--max-spec-batch-size` via
    `XENGINE_MAX_SPEC_BATCH_SIZE`), sizes the speculative recurrent scratch pool strictly to
    `min(max_seqs, max_spec_batch_size)` sequences and prunes `verify_buckets` / MTP batch-tail
    graph capture to the smallest decode bucket covering that cap.
    """
    if spec_method == "none":
        return 0, [], 0
    if max_spec_batch_size > 0:
        scratch_seqs = min(max_seqs, max_spec_batch_size)
        spec_graph_cap = next(
            (b for b in decode_buckets if b >= scratch_seqs and b <= max_graph_bucket),
            max_graph_bucket,
        )
    else:
        scratch_seqs = max_seqs
        spec_graph_cap = max_graph_bucket
    verify_width = max(1, num_spec_tokens) + 1
    verify_buckets = [
        b
        for b in decode_buckets
        if b <= spec_graph_cap and b * verify_width <= max_verify_rows
    ]
    return scratch_seqs, verify_buckets, spec_graph_cap


def speculative_scratch_slot(
    *,
    num_recurrent_checkpoints: int,
    spec_slots_per_seq: int,
    spec_scratch_seq_capacity: int,
    num_cached_recurrent_slots: int,
    batch_index: int,
    accepted: int,
) -> int:
    """Resolve and validate the per-sequence speculative recurrent scratch slot index.

    Enforces strict per-sequence ownership (`0 <= batch_index < spec_scratch_seq_capacity`
    and `1 <= accepted <= spec_slots_per_seq`) so an out-of-range `accepted` count can
    never underflow into `batch_index - 1` or overflow into `batch_index + 1`.
    """
    if not (0 <= batch_index < spec_scratch_seq_capacity):
        raise RuntimeError(
            f"[Spec-Scratch-01] Invalid speculative batch_index={batch_index} "
            f"(capacity={spec_scratch_seq_capacity}) "
            "| scheduler/worker speculative capacity contract violated "
            "| Fix: align --max-spec-batch-size with XENGINE_MAX_SPEC_BATCH_SIZE."
        )
    if not (1 <= accepted <= spec_slots_per_seq):
        raise RuntimeError(
            f"[Spec-Scratch-01] Invalid speculative accepted={accepted} for batch_index={batch_index} "
            f"(expected 1..={spec_slots_per_seq}) "
            "| per-sequence scratch slot isolation violation prevented "
            "| Fix: verify draft length matches XENGINE_NUM_SPEC_TOKENS and skip rollback on full accept."
        )
    slot = num_recurrent_checkpoints + batch_index * spec_slots_per_seq + accepted - 1
    if not (num_recurrent_checkpoints <= slot < num_cached_recurrent_slots):
        raise RuntimeError(
            f"[Spec-Scratch-01] Computed scratch_slot={slot} out of bounds "
            f"[{num_recurrent_checkpoints}, {num_cached_recurrent_slots}) "
            "| speculative scratch pool overflow prevented "
            "| Fix: ensure cached recurrent pool covers spec_scratch_seq_capacity * spec_slots_per_seq."
        )
    return slot
