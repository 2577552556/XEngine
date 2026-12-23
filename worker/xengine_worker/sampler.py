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


_ARANGE_CACHE: dict[tuple[torch.device, int, torch.dtype], torch.Tensor] = {}
_INV_ID_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _get_cached_arange(width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, width, dtype)
    cached = _ARANGE_CACHE.get(key)
    if cached is None:
        cached = torch.arange(width, device=device, dtype=dtype).unsqueeze(0)
        _ARANGE_CACHE[key] = cached
    return cached


def _get_cached_inv_id(width: int, device: torch.device) -> torch.Tensor:
    key = (device, width)
    cached = _INV_ID_CACHE.get(key)
    if cached is None:
        cached = (0x3FFF_FFFF - torch.arange(width, dtype=torch.int64, device=device)).unsqueeze(0)
        _INV_ID_CACHE[key] = cached
    return cached


def _deterministic_topk_with_ids(
    vals_f32: torch.Tensor,
    ids_i64: torch.Tensor | None,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact deterministic Top-K ordered strictly by `(-logit, +token_id)`.

    Packs the IEEE-754 order-preserving float32 bits into bits `[61:30]` and
    `((1 << 30) - 1 - token_id)` into bits `[29:0]` of a signed `int64` so every
    candidate has a strictly unique sort key (eliminating tie-breaking drift across
    CPU/CUDA kernels and varying batch `sort_dim`). Requires `0 <= token_id < 2**30`.
    """
    clean = torch.where(
        torch.isnan(vals_f32),
        torch.full_like(vals_f32, float("-inf")),
        vals_f32,
    )
    # Canonicalize -0.0 to +0.0 so both map to the same order key 0.
    clean = clean + 0.0
    bits = clean.contiguous().view(torch.int32).to(torch.int64)
    ordered_f32 = torch.where(bits >= 0, bits, bits ^ 0x7FFF_FFFF)
    if ids_i64 is None:
        width = int(vals_f32.shape[-1])
        inv_id = _get_cached_inv_id(width, vals_f32.device)
        packed = (ordered_f32 << 30) + inv_id
        _, top_pos = torch.topk(packed, k=k, dim=-1, largest=True, sorted=True)
        top_vals = torch.gather(clean, dim=-1, index=top_pos)
        return top_vals, top_pos
    inv_id = 0x3FFF_FFFF - ids_i64
    packed = (ordered_f32 << 30) + inv_id
    _, top_pos = torch.topk(packed, k=k, dim=-1, largest=True, sorted=True)
    top_vals = torch.gather(clean, dim=-1, index=top_pos)
    top_ids = torch.gather(ids_i64, dim=-1, index=top_pos)
    return top_vals, top_ids


def _sample_from_sorted_topk(
    top_raw: torch.Tensor,
    sorted_indices: torch.Tensor,
    *,
    safe_temp: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    rng_seeds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply top-k / top-p truncation and inverse-CDF sampling on sorted candidate logits.

    Returns ``(picked_rank, sampled_tokens, total_prob)`` without host synchronization.
    """
    sort_dim = int(top_raw.shape[-1])
    sorted_logits = top_raw / safe_temp
    rank_idx = _get_cached_arange(sort_dim, top_raw.device, torch.int32)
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
        torch.searchsorted(raw_cdf, threshold, right=False)
        .squeeze(-1)
        .clamp(max=sort_dim - 1)
    )
    sampled_tokens = torch.gather(
        sorted_indices,
        dim=-1,
        index=picked_rank.unsqueeze(-1),
    ).squeeze(-1)
    return picked_rank, sampled_tokens, total_prob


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
    can_dist_topk = (
        world_size > 1
        and tp_group is not None
        and not no_truncation_hint
        and 0 < max_top_k_hint <= 128
        and penalty_state is None
        and logit_mask_row_flags is None
        and local_v >= max(2, max_top_k_hint)
        and world_size * local_v < (1 << 30)
        and (vocab_size is None or vocab_size >= max(2, max_top_k_hint))
    )
    if can_dist_topk:
        # Exact batch-invariant distributed Top-K ordered strictly by (-logit, +global_id):
        # 1. Each shard computes exact deterministic local Top-K (`sort_dim = max(2, max_top_k_hint)`)
        #    via `_deterministic_topk_with_ids` (or O(V) `_deterministic_greedy_top2` when sort_dim==2),
        #    so ties ALWAYS prefer lower local/global token IDs regardless of batch `sort_dim`.
        # 2. A single `all_gather_into_tensor` exchanges `[world_size, num_rows, 2 * sort_dim]`
        #    int32 (~160 KB at 128 rows, K=20 vs ~64 MB full logits).
        # 3. Global Top-K via `_deterministic_topk_with_ids` over the `world_size * sort_dim`
        #    candidates is mathematically identical to global full-vocab Top-K under (-logit, +id):
        #    positions [0, 1] are exact deterministic greedy Top-1/Top-2, and every row's prefix
        #    `[:top_k[i]]` is strictly invariant to co-batched requests' `top_k`.
        sort_dim = max(2, max_top_k_hint)
        rank = dist.get_rank(group=tp_group)
        rank_offset = rank * local_v
        local_f32 = local_logits.float()
        if vocab_size is not None:
            valid_local = max(0, min(local_v, vocab_size - rank_offset))
            if valid_local == 0:
                local_vals = torch.full(
                    (num_rows, sort_dim),
                    float("-inf"),
                    dtype=torch.float32,
                    device=local_logits.device,
                )
                local_idx = (
                    torch.arange(sort_dim, dtype=torch.int64, device=local_logits.device)
                    .unsqueeze(0)
                    .expand(num_rows, sort_dim)
                )
            else:
                if valid_local < local_v:
                    local_f32 = local_f32.clone()
                    local_f32[:, valid_local:] = float("-inf")
                if sort_dim == 2:
                    loc_t1_id, loc_t1_val, loc_t2_id, loc_t2_val = _deterministic_greedy_top2(
                        local_f32, return_top2=True
                    )
                    local_vals = torch.stack([loc_t1_val, loc_t2_val], dim=-1)
                    local_idx = torch.stack([loc_t1_id, loc_t2_id], dim=-1)
                else:
                    local_vals, local_idx = _deterministic_topk_with_ids(
                        local_f32, None, k=sort_dim
                    )
        elif sort_dim == 2:
            loc_t1_id, loc_t1_val, loc_t2_id, loc_t2_val = _deterministic_greedy_top2(
                local_f32, return_top2=True
            )
            local_vals = torch.stack([loc_t1_val, loc_t2_val], dim=-1)
            local_idx = torch.stack([loc_t1_id, loc_t2_id], dim=-1)
        else:
            local_vals, local_idx = _deterministic_topk_with_ids(local_f32, None, k=sort_dim)

        pack_vals = local_vals.contiguous()
        pack_idx = (local_idx + rank_offset).to(torch.int32)
        packed_local = torch.cat([pack_vals.view(torch.int32), pack_idx], dim=-1).contiguous()
        gathered_packed = torch.empty(
            (world_size, num_rows, 2 * sort_dim),
            dtype=torch.int32,
            device=local_logits.device,
        )
        dist.all_gather_into_tensor(gathered_packed, packed_local, group=tp_group)

        cand_raw = (
            gathered_packed[:, :, :sort_dim]
            .contiguous()
            .view(torch.float32)
            .permute(1, 0, 2)
            .reshape(num_rows, world_size * sort_dim)
        )
        cand_idx = (
            gathered_packed[:, :, sort_dim:]
            .permute(1, 0, 2)
            .reshape(num_rows, world_size * sort_dim)
            .to(torch.int64)
        )
        top_raw, sorted_indices = _deterministic_topk_with_ids(cand_raw, cand_idx, k=sort_dim)
        greedy_tokens = sorted_indices[:, 0]
        greedy_raw = top_raw[:, 0]
        second_greedy_tokens = sorted_indices[:, 1]
        second_raw = top_raw[:, 1]

        safe_temp = torch.clamp(temperatures.float(), min=1e-6).unsqueeze(-1)
        picked_rank, sampled_tokens, total_prob = _sample_from_sorted_topk(
            top_raw,
            sorted_indices,
            safe_temp=safe_temp,
            top_k=top_k,
            top_p=top_p,
            rng_seeds=rng_seeds,
        )
        total_prob_flat = total_prob.squeeze(-1)
        valid_stochastic = (
            (temperatures > 0.0) & torch.isfinite(total_prob_flat) & (total_prob_flat > 0.0)
        )
        final_tokens = torch.where(valid_stochastic, sampled_tokens, greedy_tokens).to(torch.int32)
        if return_top2:
            sampled_raw = torch.gather(
                top_raw, dim=-1, index=picked_rank.unsqueeze(-1)
            ).squeeze(-1)
            final_logits = torch.where(valid_stochastic, sampled_raw, greedy_raw)
            is_greedy = final_tokens.to(torch.int64) == greedy_tokens
            runner_up_tokens = torch.where(
                is_greedy, second_greedy_tokens, greedy_tokens
            ).to(torch.int32)
            runner_up_logits = torch.where(is_greedy, second_raw, greedy_raw)
            return final_tokens, final_logits, runner_up_tokens, runner_up_logits
        return final_tokens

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

    if no_truncation_hint:
        # Exact categorical sampling without sorting the full vocabulary: when
        # every row has top_k <= 0 and top_p >= 1.0, no truncation is applied.
        scaled = logits_f32 / safe_temp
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
        # Match distributed Top-K tie-breaking strictly: sort raw logits by (-logit, +global_id)
        # before scaling by temperature so every row's prefix `[:top_k[i]]` is bit-identical
        # across distributed (`<=128`), fallback finite Top-K (`>128`), and full-vocab (`top_k=0`).
        if 0 < max_top_k_hint < vocab_dim and vocab_dim < (1 << 30):
            sort_dim = min(vocab_dim, max(2, max_top_k_hint))
            top_raw, sorted_indices = _deterministic_topk_with_ids(
                logits_f32, None, k=sort_dim
            )
        else:
            sort_dim = vocab_dim
            clean_logits = torch.where(
                torch.isnan(logits_f32),
                torch.full_like(logits_f32, float("-inf")),
                logits_f32,
            )
            clean_logits = clean_logits + 0.0
            top_raw, sorted_indices = torch.sort(
                clean_logits, dim=-1, descending=True, stable=True
            )
        # Reuse the already-sorted deterministic top-1 and runner-up indices instead of
        # cloning the full `[M, V]` FP32 logits tensor for a redundant argmax pass.
        greedy_tokens = sorted_indices[:, 0]
        second_greedy_tokens = (
            sorted_indices[:, 1] if sort_dim >= 2 else greedy_tokens
        )
        _, sampled_tokens, total_prob = _sample_from_sorted_topk(
            top_raw,
            sorted_indices,
            safe_temp=safe_temp,
            top_k=top_k,
            top_p=top_p,
            rng_seeds=rng_seeds,
        )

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
