# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Shared DeepSeek-V4.1 step-runner logic used by both SM120 and SAIL backends.

Keeps backend-agnostic invariants (ragged speculative-verify CUDA-graph eligibility
and stochastic sampling + penalty H2D staging) in a single audited module so changes
cannot drift between `deepseek_v41.py` and `deepseek_v41_sail.py`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

    from xengine_worker.sampler import SlotPenaltyState
    from xengine_worker.shm_bridge import StepPlanView


def can_use_ragged_verify_graph(
    *,
    q_start_np: np.ndarray,
    q_lens: np.ndarray,
    pos_np: np.ndarray,
    seq_lens_np: np.ndarray,
    sample_rows_np: np.ndarray,
    total_tokens: int,
    width: int,
    max_seq_len: int,
    bt_width: int | None = None,
) -> bool:
    """Return True when a heterogeneous speculative-verify batch (`1 <= q_len <= width`)
    can be safely padded into the uniform `verify_graphs[v_bucket]` layout without
    mutating KV caches (`slot_mapping = -1` on padded slots) or altering causal
    attention windows (`seq_len += width - q_len`)."""
    num_seqs = len(q_lens)
    if num_seqs == 0 or total_tokens == 0:
        return False
    if not bool(np.all((q_lens >= 1) & (q_lens <= width))):
        return False
    if not bool(
        np.array_equal(sample_rows_np, np.arange(total_tokens, dtype=sample_rows_np.dtype))
    ):
        return False
    p_min = pos_np[q_start_np[:num_seqs]].astype(np.int64)
    p_max = pos_np[q_start_np[1:] - 1].astype(np.int64)
    if not bool(np.all(p_min > 0)) or not bool(np.all(seq_lens_np == (p_max + 1))):
        return False
    p_max_pad = p_max + (width - q_lens).astype(np.int64)
    if not bool(np.all(p_max_pad < max_seq_len)):
        return False
    if bt_width is not None:
        return bool(np.all((p_max_pad // 128) < bt_width))
    return bool(np.all((p_max_pad // 128) == (p_max // 128)))


def stage_and_sample_stochastic_logits(
    *,
    plan: StepPlanView,
    logits: torch.Tensor,
    count: int,
    vocab_size: int,
    world_size: int,
    tp_group: Any | None,
    temp_np: np.ndarray,
    top_p_np: np.ndarray,
    top_k_np: np.ndarray,
    seed_np: np.ndarray,
    temp_cpu: torch.Tensor,
    top_p_cpu: torch.Tensor,
    top_k_cpu: torch.Tensor,
    seed_cpu: torch.Tensor,
    temp_gpu: torch.Tensor,
    top_p_gpu: torch.Tensor,
    top_k_gpu: torch.Tensor,
    seed_gpu: torch.Tensor,
    out_tokens_gpu: torch.Tensor,
    out_logprobs_gpu: torch.Tensor,
    use_penalty: bool = False,
    penalty_state: SlotPenaltyState | None = None,
    sample_slots_np: np.ndarray | None = None,
    slots_stage_np: np.ndarray | None = None,
    pres_stage_np: np.ndarray | None = None,
    freq_stage_np: np.ndarray | None = None,
    reset_stage_np: np.ndarray | None = None,
    slots_cpu: torch.Tensor | None = None,
    pres_cpu: torch.Tensor | None = None,
    freq_cpu: torch.Tensor | None = None,
    reset_cpu: torch.Tensor | None = None,
    slots_gpu: torch.Tensor | None = None,
    pres_gpu: torch.Tensor | None = None,
    freq_gpu: torch.Tensor | None = None,
    reset_gpu: torch.Tensor | None = None,
    use_logit_mask: bool = False,
) -> None:
    """Stage per-row sampling parameters (and optional repetition penalties) from
    `StepPlanView` into pre-allocated pinned/device buffers, run `sample_tp8_logits`,
    and write the top-2 sampled tokens and logprob bits into `out_tokens_gpu` /
    `out_logprobs_gpu` with zero host synchronization."""
    import torch

    from xengine_worker.sampler import sample_tp8_logits

    np.copyto(temp_np[:count], plan.temperatures(count))
    np.copyto(top_p_np[:count], plan.top_p(count))
    np.copyto(top_k_np[:count], plan.top_k(count))
    np.copyto(seed_np[:count], plan.rng_seeds(count).view(np.int64))
    temp_gpu[:count].copy_(temp_cpu[:count], non_blocking=True)
    top_p_gpu[:count].copy_(top_p_cpu[:count], non_blocking=True)
    top_k_gpu[:count].copy_(top_k_cpu[:count], non_blocking=True)
    seed_gpu[:count].copy_(seed_cpu[:count], non_blocking=True)

    active_penalty_state: SlotPenaltyState | None = None
    slots_t: torch.Tensor | None = None
    reset_t: torch.Tensor | None = None
    pres_t: torch.Tensor | None = None
    freq_t: torch.Tensor | None = None
    if use_penalty and sample_slots_np is not None:
        assert (
            penalty_state is not None
            and slots_stage_np is not None
            and pres_stage_np is not None
            and freq_stage_np is not None
            and reset_stage_np is not None
            and slots_cpu is not None
            and pres_cpu is not None
            and freq_cpu is not None
            and reset_cpu is not None
            and slots_gpu is not None
            and pres_gpu is not None
            and freq_gpu is not None
            and reset_gpu is not None
        )
        active_penalty_state = penalty_state
        np.copyto(pres_stage_np[:count], plan.presence_penalties(count))
        np.copyto(freq_stage_np[:count], plan.frequency_penalties(count))
        np.copyto(reset_stage_np[:count], plan.penalty_reset_mask(count))
        np.copyto(slots_stage_np[:count], sample_slots_np.astype(slots_stage_np.dtype, copy=False))
        pres_t = pres_gpu[:count]
        freq_t = freq_gpu[:count]
        reset_t = reset_gpu[:count]
        slots_t = slots_gpu[:count]
        pres_t.copy_(pres_cpu[:count], non_blocking=True)
        freq_t.copy_(freq_cpu[:count], non_blocking=True)
        reset_t.copy_(reset_cpu[:count], non_blocking=True)
        slots_t.copy_(slots_cpu[:count], non_blocking=True)

    mask_flags_t: torch.Tensor | None = None
    mask_bits_t: torch.Tensor | None = None
    if use_logit_mask:
        needed_words = max(1, (vocab_size + 31) // 32)
        raw_bits = plan.logit_mask_bits(count).view(np.int32)
        mask_flags_t = torch.from_numpy(plan.logit_mask_row_flags(count).copy()).to(
            logits.device, non_blocking=True
        )
        mask_bits_t = torch.from_numpy(
            raw_bits[:, : min(raw_bits.shape[1], needed_words)].copy()
        ).to(logits.device, non_blocking=True)

    active_temp = temp_np[:count]
    active_tk = top_k_np[:count]
    active_tp = top_p_np[:count]
    all_greedy_hint = count > 0 and bool((active_temp <= 0.0).all())
    max_top_k_hint = int(active_tk.max()) if count > 0 and bool((active_tk > 0).all()) else 0
    no_truncation_hint = (
        count > 0 and bool((active_tk <= 0).all()) and bool((active_tp >= 1.0).all())
    )

    sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
        logits,
        temperatures=temp_gpu[:count],
        top_p=top_p_gpu[:count],
        top_k=top_k_gpu[:count],
        rng_seeds=seed_gpu[:count],
        tp_group=tp_group,
        world_size=world_size,
        vocab_size=vocab_size,
        penalty_state=active_penalty_state,
        slots=slots_t,
        reset_mask=reset_t,
        presence_penalties=pres_t,
        frequency_penalties=freq_t,
        logit_mask_row_flags=mask_flags_t,
        logit_mask_bits=mask_bits_t,
        return_top2=True,
        max_top_k_hint=max_top_k_hint,
        no_truncation_hint=no_truncation_hint,
        all_greedy_hint=all_greedy_hint,
    )
    out_tokens_gpu[:count, 0].copy_(sampled)
    out_tokens_gpu[:count, 1].copy_(ru_toks)
    out_logprobs_gpu[:count, 0].copy_(sampled_lps.view(torch.int32))
    out_logprobs_gpu[:count, 1].copy_(ru_lps.view(torch.int32))


def stage_and_sample_stochastic_verify_logits(
    *,
    plan: StepPlanView,
    logits: torch.Tensor,
    num_seqs: int,
    q_start_np: np.ndarray,
    total_tokens: int,
    vocab_size: int,
    world_size: int,
    tp_group: Any | None,
    temp_np: np.ndarray,
    top_p_np: np.ndarray,
    top_k_np: np.ndarray,
    seed_np: np.ndarray,
    temp_cpu: torch.Tensor,
    top_p_cpu: torch.Tensor,
    top_k_cpu: torch.Tensor,
    seed_cpu: torch.Tensor,
    temp_gpu: torch.Tensor,
    top_p_gpu: torch.Tensor,
    top_k_gpu: torch.Tensor,
    seed_gpu: torch.Tensor,
    out_tokens_gpu: torch.Tensor,
    out_logprobs_gpu: torch.Tensor,
) -> None:
    """Exact lossless stochastic speculative verification (`T > 0`, no penalties/constraints).

    Because deterministic drafters (e.g. DSpark) assign `q(d) = 1`, independently sampling
    `Y_i ~ p_target(. | prefix, d_1..d_{i-1})` at every verify row with independent
    SplitMix64 per-row seeds and accepting while `Y_i == d_{i+1}` matches Leviathan/Chen
    rejection sampling identically without extending the SHM layout.
    """
    import torch

    from xengine_worker.sampler import sample_tp8_logits

    temps_seq = plan.temperatures(num_seqs)
    top_p_seq = plan.top_p(num_seqs)
    top_k_seq = plan.top_k(num_seqs)
    seeds_seq = plan.rng_seeds(num_seqs)

    mask64 = 0xFFFF_FFFF_FFFF_FFFF
    for seq_idx in range(num_seqs):
        begin = int(q_start_np[seq_idx])
        end = int(q_start_np[seq_idx + 1])
        temp_np[begin:end] = temps_seq[seq_idx]
        top_p_np[begin:end] = top_p_seq[seq_idx]
        top_k_np[begin:end] = top_k_seq[seq_idx]
        base_seed = int(seeds_seq[seq_idx]) & mask64
        for rel in range(end - begin):
            if rel == 0:
                z = base_seed
            else:
                x = (base_seed + rel * 0x9E37_79B9_7F4A_7C15) & mask64
                x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask64
                x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & mask64
                z = (x ^ (x >> 31)) & mask64
            seed_np[begin + rel] = z - (1 << 64) if z >= (1 << 63) else z

    no_truncation_hint = (
        num_seqs > 0 and bool((top_k_seq <= 0).all()) and bool((top_p_seq >= 1.0).all())
    )
    max_top_k_hint = (
        int(top_k_seq.max())
        if (not no_truncation_hint and num_seqs > 0 and bool((top_k_seq > 0).all()))
        else 0
    )

    temp_gpu[:total_tokens].copy_(temp_cpu[:total_tokens], non_blocking=True)
    top_p_gpu[:total_tokens].copy_(top_p_cpu[:total_tokens], non_blocking=True)
    top_k_gpu[:total_tokens].copy_(top_k_cpu[:total_tokens], non_blocking=True)
    seed_gpu[:total_tokens].copy_(seed_cpu[:total_tokens], non_blocking=True)

    sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
        logits,
        temperatures=temp_gpu[:total_tokens],
        top_p=top_p_gpu[:total_tokens],
        top_k=top_k_gpu[:total_tokens],
        rng_seeds=seed_gpu[:total_tokens],
        tp_group=tp_group,
        world_size=world_size,
        vocab_size=vocab_size,
        return_top2=True,
        max_top_k_hint=max_top_k_hint,
        no_truncation_hint=no_truncation_hint,
    )
    out_tokens_gpu[:total_tokens, 0].copy_(sampled)
    out_tokens_gpu[:total_tokens, 1].copy_(ru_toks)
    out_logprobs_gpu[:total_tokens, 0].copy_(sampled_lps.view(torch.int32))
    out_logprobs_gpu[:total_tokens, 1].copy_(ru_lps.view(torch.int32))
