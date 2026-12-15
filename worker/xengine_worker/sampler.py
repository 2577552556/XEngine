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

"""Zero-sync distributed TP GPU sampler (temperature, top_p, top_k, seed).

Invoked only when `STEP_FLAG_SAMPLING` is set in `StepHeader.flags`. Greedy
steps (`temperature == 0.0` for all sequences) bypass this module completely
so the Top-2 argmax fast path stays at zero overhead.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

# Signed int64 two's-complement equivalents of SplitMix64 constants:
# 0x9E37_79B9_7F4A_7C15, 0xBF58_476D_1CE4_E5B9, 0x94D0_49BB_1331_11EB
_SM64_GAMMA: int = -7046029254386353131
_SM64_MUL1: int = -4658895280553007687
_SM64_MUL2: int = -7723592293110705685
# Signed int64 views of 0xD6E8_FEB8_6659_FD93 and 0xA076_1D64_78BD_642F
_SM64_KPOS: int = 0xD6E8_FEB8_6659_FD93 - (1 << 64)
_SM64_KSALT: int = 0xA076_1D64_78BD_642F - (1 << 64)
_MASK_RSHIFT_30: int = (1 << 34) - 1
_MASK_RSHIFT_27: int = (1 << 37) - 1
_MASK_RSHIFT_31: int = (1 << 33) - 1
_MASK_RSHIFT_11: int = (1 << 53) - 1
_MASK_RSHIFT_41: int = (1 << 23) - 1
_INV_2POW23: float = 1.0 / 8388608.0
_INV_2POW53: float = 1.0 / float(1 << 53)


def _splitmix64_mix_i64(x: torch.Tensor) -> torch.Tensor:
    z = (x ^ ((x >> 30) & _MASK_RSHIFT_30)) * _SM64_MUL1
    z = (z ^ ((z >> 27) & _MASK_RSHIFT_27)) * _SM64_MUL2
    return z ^ ((z >> 31) & _MASK_RSHIFT_31)


def splitmix64_uniform_f32(seeds_i64: torch.Tensor) -> torch.Tensor:
    """Map int64 bit-patterns of u64 seeds to deterministic float32 uniforms in (0, 1).

    Uses pure bitwise GPU ops with no CPU sync and no `torch.Generator` state,
    guaranteeing bit-for-bit identical draws across all TP ranks. Uses 23 bits
    so `(u23 + 0.5)` is exact in IEEE-754 float32 and strictly in `[2^-24, 1 - 2^-24]`.
    """
    z = _splitmix64_mix_i64(seeds_i64.to(torch.int64) + _SM64_GAMMA)
    u23 = ((z >> 41) & _MASK_RSHIFT_41).to(torch.float32)
    return (u23 + 0.5) * _INV_2POW23


def _to_s64(val: int) -> int:
    wrapped = int(val) & 0xFFFF_FFFF_FFFF_FFFF
    return wrapped - (1 << 64) if wrapped >= (1 << 63) else wrapped


def position_row_keys(
    seeds_i64: torch.Tensor,
    positions_i64: torch.Tensor,
    *,
    salt: int = 0,
) -> torch.Tensor:
    """Compute bit-exact position-keyed int64 row keys for lossless speculative $T>0$ sampling."""
    salt_offset = _to_s64(int(salt) * _SM64_KSALT)
    s_mixed = _splitmix64_mix_i64(seeds_i64.to(torch.int64) + salt_offset)
    return _splitmix64_mix_i64(s_mixed ^ (positions_i64.to(torch.int64) * _SM64_KPOS))


def keyed_exponential_race_sample(
    probs: torch.Tensor,
    *,
    seeds_i64: torch.Tensor,
    positions_i64: torch.Tensor,
    salt: int = 0,
    vocab_offset: int = 0,
) -> torch.Tensor:
    """Zero-sync position-keyed exponential-race sampler (`argmin_v E(seed, pos, v) / p_v`).

    Bit-compatible with `spec_decode.keyed_exponential_race_sample_numpy`: every absolute
    token position draws an identical Exp(1) race field across AR, draft, and tree verify.
    """
    vocab = int(probs.shape[-1])
    keys = position_row_keys(seeds_i64, positions_i64, salt=salt)
    v_ids = torch.arange(
        vocab_offset + 1,
        vocab_offset + vocab + 1,
        dtype=torch.int64,
        device=probs.device,
    )
    hashed = _splitmix64_mix_i64(keys.unsqueeze(-1) + v_ids * _SM64_GAMMA)
    u53 = (((hashed >> 11) & _MASK_RSHIFT_11).to(torch.float64) + 0.5) * _INV_2POW53
    exp_noise = -torch.log(u53)
    p64 = probs.to(torch.float64)
    race = torch.where(
        p64 > 0.0,
        exp_noise / torch.where(p64 > 0.0, p64, torch.ones_like(p64)),
        torch.full_like(exp_noise, float("inf")),
    )
    return torch.argmin(race, dim=-1).to(torch.int64) + int(vocab_offset)


class SlotPenaltyState:
    """Per-slot GPU ring buffer tracking generated tokens for presence/frequency penalties.

    Lazily instantiated only when a step sets `STEP_FLAG_PENALTY`, consuming zero VRAM
    on workloads without penalties. All operations are pure GPU tensor ops with zero
    host-device sync and full compatibility with `STEP_FLAG_DEVICE_TOKENS` overlap.
    """

    def __init__(
        self,
        max_seqs: int,
        *,
        device: torch.device,
        max_history: int = 4096,
    ) -> None:
        self.max_seqs = max_seqs
        self.max_history = max_history
        self.slot_tokens: torch.Tensor = torch.zeros(
            (max_seqs, max_history), dtype=torch.int32, device=device
        )
        self.slot_counts: torch.Tensor = torch.zeros(max_seqs, dtype=torch.int32, device=device)
        self.slot_write_pos: torch.Tensor = torch.zeros(max_seqs, dtype=torch.int32, device=device)
        self._col_idx: torch.Tensor = torch.arange(
            max_history, dtype=torch.int32, device=device
        ).unsqueeze(0)

    def reset_and_apply_penalties(
        self,
        logits_f32: torch.Tensor,
        *,
        slots: torch.Tensor,
        reset_mask: torch.Tensor,
        presence_penalties: torch.Tensor,
        frequency_penalties: torch.Tensor,
    ) -> torch.Tensor:
        """Reset new-sequence slots and apply OpenAI presence/frequency penalties in float32."""
        num_rows, vocab_dim = logits_f32.shape
        keep = (reset_mask == 0).to(torch.int32)
        cur_counts = self.slot_counts.index_select(0, slots) * keep
        cur_write = self.slot_write_pos.index_select(0, slots) * keep
        self.slot_counts.index_copy_(0, slots, cur_counts)
        self.slot_write_pos.index_copy_(0, slots, cur_write)

        hist = self.slot_tokens.index_select(0, slots)
        valid = (self._col_idx < cur_counts.unsqueeze(-1)) & (hist >= 0) & (hist < vocab_dim)
        safe_idx = torch.where(valid, hist, torch.zeros_like(hist)).to(torch.int64)
        counts = torch.zeros((num_rows, vocab_dim), dtype=torch.float32, device=logits_f32.device)
        counts.scatter_add_(1, safe_idx, valid.to(torch.float32))
        present = (counts > 0.0).to(torch.float32)
        return (
            logits_f32
            - frequency_penalties.float().unsqueeze(-1) * counts
            - presence_penalties.float().unsqueeze(-1) * present
        )

    def record_sampled(self, slots: torch.Tensor, sampled_tokens: torch.Tensor) -> None:
        """Append newly sampled tokens into each slot's GPU history ring buffer."""
        wpos = self.slot_write_pos.index_select(0, slots).to(torch.int64)
        self.slot_tokens[slots, wpos] = sampled_tokens.to(torch.int32)
        new_wpos = torch.remainder(wpos.to(torch.int32) + 1, self.max_history)
        new_counts = (self.slot_counts.index_select(0, slots) + 1).clamp(max=self.max_history)
        self.slot_write_pos.index_copy_(0, slots, new_wpos)
        self.slot_counts.index_copy_(0, slots, new_counts)


_BYTE_BITMASK_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_byte_bitmask_lut(device: torch.device) -> torch.Tensor:
    lut = _BYTE_BITMASK_LUT_CACHE.get(device)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int32)
        bits = torch.arange(8, dtype=torch.int32)
        lut = (((vals[:, None] >> bits[None, :]) & 1) != 0).to(device=device)
        _BYTE_BITMASK_LUT_CACHE[device] = lut
    return lut


def apply_logit_bitmask(
    logits_f32: torch.Tensor,
    row_flags: torch.Tensor,
    bitmask_i32: torch.Tensor,
) -> torch.Tensor:
    """Mask disallowed vocabulary tokens to ``-inf`` on GPU/NPU with zero host sync.

    ``row_flags`` has shape ``[M]`` (`!= 0` activates masking for that row; `0` leaves
    unconstrained rows in the same mixed batch untouched). ``bitmask_i32`` has shape
    ``[M, W]`` where bit ``t & 31`` of word ``t >> 5`` is ``1`` iff token ``t`` is allowed.
    Expands packed little-endian bytes through a cached 2 KiB ``[256, 8]`` LUT via
    ``index_select`` so Ascend NPU executes purely on Vector Core without AiCPU bit-shifts.
    """
    num_rows, vocab_dim = logits_f32.shape
    max_bits = bitmask_i32.shape[1] * 32
    covered = min(vocab_dim, max_bits)
    if covered > 0:
        lut = _get_byte_bitmask_lut(logits_f32.device)
        needed_bytes = (covered + 7) // 8
        bytes_u8 = bitmask_i32.contiguous().view(torch.uint8)[:, :needed_bytes]
        allowed = lut.index_select(0, bytes_u8.reshape(-1).to(torch.int64)).view(
            num_rows, needed_bytes * 8
        )[:, :covered]
    else:
        allowed = torch.zeros((num_rows, 0), dtype=torch.bool, device=logits_f32.device)
    if covered < vocab_dim:
        pad_allowed = torch.zeros(
            (num_rows, vocab_dim - covered),
            dtype=torch.bool,
            device=logits_f32.device,
        )
        allowed = torch.cat([allowed, pad_allowed], dim=1)
    active_row = (row_flags != 0).unsqueeze(-1)
    row_has_any = allowed.any(dim=-1, keepdim=True)
    disallow = active_row & row_has_any & (~allowed)
    return logits_f32.masked_fill(disallow, float("-inf"))


def _deterministic_greedy_top2(
    logits_f32: torch.Tensor,
    *,
    return_top2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic lowest-index greedy top-1 and distinct runner-up via argmax.

    Never mutates ``logits_f32`` in-place (safe for ``torch.inference_mode()`` tensors
    passed outside InferenceMode and preserves caller-owned inputs). Whenever
    ``vocab_dim >= 2``, guarantees ``ru_ids != top1_ids`` even when every non-top1
    token is masked to ``-inf`` (e.g. single-allowed-token ``0``).
    """
    vocab_dim = logits_f32.shape[1]
    top1_ids = torch.argmax(logits_f32, dim=-1)
    top1_idx = top1_ids.unsqueeze(-1)
    top1_vals = torch.gather(logits_f32, dim=-1, index=top1_idx).squeeze(-1)
    if not return_top2 or vocab_dim < 2:
        return top1_ids, top1_vals, top1_ids, top1_vals
    scratch = logits_f32.clone()
    scratch.scatter_(-1, top1_idx, float("-inf"))
    cand_ru = torch.argmax(scratch, dim=-1)
    fallback_ru = torch.where(top1_ids == 0, torch.ones_like(top1_ids), torch.zeros_like(top1_ids))
    ru_ids = torch.where(cand_ru == top1_ids, fallback_ru, cand_ru)
    ru_vals = torch.gather(scratch, dim=-1, index=ru_ids.unsqueeze(-1)).squeeze(-1)
    return top1_ids, top1_vals, ru_ids, ru_vals


def sample_tp8_logits(
    local_logits: torch.Tensor,
    *,
    temperatures: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    rng_seeds: torch.Tensor,
    tp_group: Any | None = None,
    world_size: int = 1,
    vocab_size: int | None = None,
    penalty_state: SlotPenaltyState | None = None,
    slots: torch.Tensor | None = None,
    reset_mask: torch.Tensor | None = None,
    presence_penalties: torch.Tensor | None = None,
    frequency_penalties: torch.Tensor | None = None,
    logit_mask_row_flags: torch.Tensor | None = None,
    logit_mask_bits: torch.Tensor | None = None,
    return_top2: bool = False,
    max_top_k_hint: int = 0,
    no_truncation_hint: bool = False,
    all_greedy_hint: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample global token IDs from TP-sharded `[M, V_local]` logits on GPU.

    Supports mixed greedy (`temperature == 0.0`) and stochastic (`temperature > 0.0`)
    rows as well as OpenAI presence/frequency penalties with zero host-device sync.
    """
    num_rows, local_v = local_logits.shape
    if world_size > 1:
        gathered = torch.empty(
            (world_size, num_rows, local_v),
            dtype=local_logits.dtype,
            device=local_logits.device,
        )
        dist.all_gather_into_tensor(gathered, local_logits.contiguous(), group=tp_group)
        full_logits = gathered.permute(1, 0, 2).reshape(num_rows, world_size * local_v)
    else:
        full_logits = local_logits

    if vocab_size is not None and vocab_size < full_logits.shape[1]:
        full_logits = full_logits[:, :vocab_size]

    vocab_dim = full_logits.shape[1]
    logits_f32 = full_logits.float()
    if (
        penalty_state is not None
        and slots is not None
        and reset_mask is not None
        and presence_penalties is not None
        and frequency_penalties is not None
    ):
        logits_f32 = penalty_state.reset_and_apply_penalties(
            logits_f32,
            slots=slots,
            reset_mask=reset_mask,
            presence_penalties=presence_penalties,
            frequency_penalties=frequency_penalties,
        )
    if logit_mask_row_flags is not None and logit_mask_bits is not None:
        logits_f32 = apply_logit_bitmask(logits_f32, logit_mask_row_flags, logit_mask_bits)
    if all_greedy_hint:
        top1_ids, sampled_logits, ru_ids, runner_up_logits = _deterministic_greedy_top2(
            logits_f32, return_top2=return_top2
        )
        final_tokens = top1_ids.to(torch.int32)
        if penalty_state is not None and slots is not None:
            penalty_state.record_sampled(slots, final_tokens)
        if return_top2:
            return final_tokens, sampled_logits, ru_ids.to(torch.int32), runner_up_logits
        return final_tokens
    safe_temp = torch.clamp(temperatures.float(), min=1e-6).unsqueeze(-1)
    scaled = logits_f32 / safe_temp

    if no_truncation_hint:
        # Exact categorical sampling without sorting the full vocabulary: when
        # every row has top_k <= 0 and top_p >= 1.0, no truncation is applied.
        probs = torch.softmax(scaled, dim=-1)
        raw_cdf = torch.cumsum(probs, dim=-1)
        total_prob = raw_cdf[:, -1:]
        u = splitmix64_uniform_f32(rng_seeds).unsqueeze(-1)
        threshold = u * total_prob
        sampled_tokens = (
            torch.searchsorted(raw_cdf, threshold, right=False).squeeze(-1).clamp(max=vocab_dim - 1)
        )
        greedy_tokens, _, second_greedy_tokens, _ = _deterministic_greedy_top2(
            logits_f32, return_top2=return_top2
        )
    else:
        greedy_tokens, _, second_greedy_tokens, _ = _deterministic_greedy_top2(
            logits_f32, return_top2=return_top2
        )
        if 0 < max_top_k_hint < vocab_dim:
            sort_dim = min(vocab_dim, max(2, max_top_k_hint))
            sorted_logits, sorted_indices = torch.topk(
                scaled, k=sort_dim, dim=-1, largest=True, sorted=True
            )
        else:
            sort_dim = vocab_dim
            sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
        rank_idx = torch.arange(sort_dim, device=logits_f32.device, dtype=torch.int32).unsqueeze(0)

        eff_top_k = torch.where(
            top_k > 0,
            top_k.to(torch.int32),
            torch.full_like(top_k, sort_dim, dtype=torch.int32),
        )
        keep_k = rank_idx < eff_top_k.unsqueeze(-1)
        masked_logits = sorted_logits.masked_fill(~keep_k, float("-inf"))

        probs = torch.softmax(masked_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        prior_cumprobs = cumprobs - probs
        keep_p = (prior_cumprobs < top_p.float().unsqueeze(-1)) | (rank_idx == 0)
        filtered_probs = torch.where(keep_p, probs, torch.zeros_like(probs))

        # Search directly on unnormalized `raw_cdf` with `u * raw_cdf[:, -1:]` and `right=False`:
        # since `raw_cdf[:, k_last] == raw_cdf[:, -1] >= threshold`, searchsorted is mathematically
        # guaranteed to land in `0..=k_last` and never select a zero-probability masked-out token.
        raw_cdf = torch.cumsum(filtered_probs, dim=-1)
        total_prob = raw_cdf[:, -1:]
        u = splitmix64_uniform_f32(rng_seeds).unsqueeze(-1)
        threshold = u * total_prob
        picked_rank = (
            torch.searchsorted(raw_cdf, threshold, right=False).squeeze(-1).clamp(max=sort_dim - 1)
        )
        sampled_tokens = torch.gather(
            sorted_indices,
            dim=-1,
            index=picked_rank.unsqueeze(-1),
        ).squeeze(-1)

    total_prob_flat = total_prob.squeeze(-1)
    valid_stochastic = (
        (temperatures > 0.0) & torch.isfinite(total_prob_flat) & (total_prob_flat > 0.0)
    )
    final_tokens = torch.where(valid_stochastic, sampled_tokens, greedy_tokens).to(torch.int32)
    if penalty_state is not None and slots is not None:
        penalty_state.record_sampled(slots, final_tokens)
    if return_top2:
        sampled_logits = torch.gather(
            logits_f32,
            dim=-1,
            index=final_tokens.to(torch.int64).unsqueeze(-1),
        ).squeeze(-1)
        assert second_greedy_tokens is not None
        runner_up_tokens = torch.where(
            final_tokens.to(torch.int64) == greedy_tokens,
            second_greedy_tokens,
            greedy_tokens,
        ).to(torch.int32)
        runner_up_logits = torch.gather(
            logits_f32,
            dim=-1,
            index=runner_up_tokens.to(torch.int64).unsqueeze(-1),
        ).squeeze(-1)
        return final_tokens, sampled_logits, runner_up_tokens, runner_up_logits
    return final_tokens
