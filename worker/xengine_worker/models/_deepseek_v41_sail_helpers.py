# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL DeepSeek-V4.1 initialization helpers, SWA page pool, observer, and weight containers."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Pure Python / NumPy Initialization Helpers (Zero `.item()` / `.cpu()`)
# ---------------------------------------------------------------------------


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def _build_engram_tables(
    model_dir: Path,
    *,
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    engram_vocab_size: int,
    n_heads: int,
    pad_token_id: int,
    expected_compressed_vocab: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build exact Engram V2 `token_map`, `multipliers`, `primes`, `offsets`, and `pad_id`."""
    from tokenizers import Regex, Tokenizer, normalizers

    tok_json = model_dir / "tokenizer.json"
    if tok_json.is_file():
        backend = Tokenizer.from_file(str(tok_json))
        total_vocab = backend.get_vocab_size(with_added_tokens=True)
    else:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        backend = hf_tok.backend_tokenizer
        total_vocab = len(hf_tok)

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new: dict[str, int] = {}
    lookup = np.zeros(total_vocab, dtype=np.int64)
    for token_id in range(total_vocab):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    comp_vocab_size = len(key_to_new)
    if expected_compressed_vocab > 0 and comp_vocab_size != expected_compressed_vocab:
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        backend = hf_tok.backend_tokenizer
        total_vocab = len(hf_tok)
        key_to_new.clear()
        lookup = np.zeros(total_vocab, dtype=np.int64)
        for token_id in range(total_vocab):
            text = backend.decode([token_id], skip_special_tokens=False)
            if "\ufffd" in text:
                key = backend.id_to_token(token_id)
            else:
                normalized = normalizer.normalize_str(text)
                key = normalized if normalized else text
            new_id = key_to_new.get(key)
            if new_id is None:
                new_id = len(key_to_new)
                key_to_new[key] = new_id
            lookup[token_id] = new_id
        comp_vocab_size = len(key_to_new)
        if comp_vocab_size != expected_compressed_vocab:
            raise RuntimeError(
                f"Engram compressed vocab mismatch: got {comp_vocab_size}, "
                f"expected {expected_compressed_vocab}"
            )

    seen_primes: set[int] = set()
    primes_list: list[list[int]] = []
    offsets_list: list[list[int]] = []
    for _ in layer_ids:
        flat_layer: list[int] = []
        for _ in range(max_ngram_size - 1):
            cur = engram_vocab_size - 1
            for _ in range(n_heads):
                cand = cur + 1
                while not _is_prime_int(cand) or cand in seen_primes:
                    cand += 1
                seen_primes.add(cand)
                flat_layer.append(cand)
                cur = cand
        primes_list.append(flat_layer)
        offsets_list.append(list(np.cumsum([0, *flat_layer[:-1]], dtype=np.int64)))

    max_long = int(np.iinfo(np.int64).max)
    mult_bound = max(1, (max_long // comp_vocab_size) // 2)
    mult_rows: list[np.ndarray] = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * lid)
        vals = rng.integers(low=0, high=mult_bound, size=(max_ngram_size,), dtype=np.int64)
        mult_rows.append(vals * 2 + 1)

    pad_comp_id = int(lookup[pad_token_id])
    return (
        lookup,
        np.stack(mult_rows, axis=0).astype(np.int64),
        np.asarray(primes_list, dtype=np.int64),
        np.asarray(offsets_list, dtype=np.int64),
        pad_comp_id,
    )


def _precompute_cos_sin_np(
    dim: int,
    max_seq_len: int,
    *,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: int,
    beta_slow: int,
) -> np.ndarray:
    """Build interleaved `[max_seq_len, dim]` FP32 `[cos_0, sin_0, ...]` matching `model.py` YaRN."""
    half = dim // 2
    idx = np.arange(half, dtype=np.float32)
    freqs = 1.0 / (np.float32(base) ** ((2.0 * idx) / np.float32(dim)))
    if original_seq_len > 0:

        def _corr_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2.0 * math.pi)) / (
                2.0 * math.log(base)
            )

        low = max(math.floor(_corr_dim(float(beta_fast))), 0)
        high = min(math.ceil(_corr_dim(float(beta_slow))), dim - 1)
        ramp = np.clip((idx - float(low)) / max(float(high - low), 1.0e-3), 0.0, 1.0).astype(
            np.float32
        )
        smooth = np.float32(1.0) - ramp
        freqs = (freqs / np.float32(factor)) * (np.float32(1.0) - smooth) + freqs * smooth

    angles = np.outer(np.arange(max_seq_len, dtype=np.float32), freqs).astype(np.float32)
    out = np.empty((max_seq_len, dim), dtype=np.float32)
    out[:, 0::2] = np.cos(angles)
    out[:, 1::2] = np.sin(angles)
    return out


class _SwaPagePool:
    """Deterministic LRU pool mapping global 128-token MLA page IDs (`1..N`)
    to physical SWA 128-token pages (`1..M`, `0`=null, `M+1`=dummy)."""

    def __init__(self, num_swa_pages: int, mla_dummy_vb: int) -> None:
        self.num_swa_pages: int = int(num_swa_pages)
        self.swa_dummy_vb: int = self.num_swa_pages + 1
        self.mla_dummy_vb: int = int(mla_dummy_vb)
        self._fwd: np.ndarray = np.zeros(self.mla_dummy_vb + 2, dtype=np.int32)
        self._fwd[self.mla_dummy_vb] = self.swa_dummy_vb
        self._rev: np.ndarray = np.zeros(self.num_swa_pages + 2, dtype=np.int32)
        self._free: list[int] = list(range(self.num_swa_pages, 0, -1))
        self._lru: OrderedDict[int, int] = OrderedDict()
        self.epoch: int = 0

    def lookup(self, mla_vbs: np.ndarray) -> np.ndarray:
        safe = np.clip(mla_vbs, 0, len(self._fwd) - 1)
        return self._fwd[safe]

    def invalidate_mla_pages(self, mla_vbs: list[int] | np.ndarray) -> None:
        """Drop stale SWA mappings for MLA pages newly reloaded by SWA-skipped DRAM H2D."""
        changed = False
        for raw_vb in mla_vbs:
            vb = int(raw_vb)
            if 0 < vb < self.mla_dummy_vb:
                phys = int(self._fwd[vb])
                if phys > 0:
                    self._fwd[vb] = 0
                    self._rev[phys] = 0
                    self._lru.pop(vb, None)
                    self._free.append(phys)
                    changed = True
        if changed:
            self.epoch += 1

    def map_active_windows(
        self,
        active_mla_pt: np.ndarray,
        p_min: np.ndarray,
        p_max: np.ndarray,
    ) -> np.ndarray:
        b, width = active_mla_pt.shape
        needed: set[int] = set()
        # The inclusive range already spans all query rows. Only the first needs history.
        c_lo_arr = np.maximum(0, (p_min - 127) // 128)
        c_hi_arr = np.minimum(width - 1, p_max // 128)
        for i in range(b):
            lo = int(c_lo_arr[i])
            hi = int(c_hi_arr[i])
            for col in range(lo, hi + 1):
                vb = int(active_mla_pt[i, col])
                if 0 < vb < self.mla_dummy_vb:
                    needed.add(vb)
                    if vb in self._lru:
                        self._lru.move_to_end(vb)

        changed = False
        for vb in sorted(needed):
            if self._fwd[vb] > 0:
                continue
            if self._free:
                phys = self._free.pop()
            else:
                evict_vb = None
                for cand_vb in self._lru:
                    if cand_vb not in needed:
                        evict_vb = cand_vb
                        break
                if evict_vb is None:
                    raise RuntimeError("SWA page pool exhausted across active 128-token windows")
                phys = self._lru.pop(evict_vb)
                self._fwd[evict_vb] = 0
            self._fwd[vb] = phys
            self._rev[phys] = vb
            self._lru[vb] = phys
            changed = True
        if changed:
            self.epoch += 1

        out = np.zeros_like(active_mla_pt, dtype=np.int32)
        for i in range(b):
            lo = int(c_lo_arr[i])
            hi = int(c_hi_arr[i])
            if hi >= lo:
                row_vbs = active_mla_pt[i, lo : hi + 1]
                out[i, lo : hi + 1] = self.lookup(row_vbs)
        return out


# ---------------------------------------------------------------------------
# Lightweight CUDA-Event Operator-Family Observer (`XENGINE_SAIL_OBSERVE_PATH`)
# ---------------------------------------------------------------------------


class _SailOperatorObserver:
    """Records unbiased real device CUDA-event durations per operator family when enabled.

    Recycles completed CUDA event pairs across steps (`drain_completed()`) so 100% of
    prefill and decode calls are measured without sampling bias or unbounded event memory.
    """

    FAMILIES: tuple[str, ...] = (
        "icn_allreduce",
        "mxfp4_moe_decode",
        "mxfp4_moe_prefill",
        "sparse_attn_tp8",
        "mhc_mixes",
        "attn_qkv_o_proj",
        "engram_compressor_indexer",
        "lm_head",
    )

    def __init__(self, out_path: str, rank: int, world_size: int) -> None:
        self.out_path = out_path
        self.rank = rank
        self.world_size = world_size
        self.enabled = bool(out_path)
        self.active = False
        self._pending: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {
            fam: [] for fam in self.FAMILIES
        }
        self._free_pool: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._accum_us: dict[str, float] = {fam: 0.0 for fam in self.FAMILIES}
        self._sampled_calls: dict[str, int] = {fam: 0 for fam in self.FAMILIES}
        self._call_counts: dict[str, int] = {fam: 0 for fam in self.FAMILIES}
        self._max_inflight_pairs = 8192

    def activate(self, device: torch.device) -> None:
        if not self.enabled:
            return
        torch.cuda.synchronize(device)
        for fam in self.FAMILIES:
            self._pending[fam].clear()
            self._accum_us[fam] = 0.0
            self._sampled_calls[fam] = 0
            self._call_counts[fam] = 0
        self.active = True

    def drain_completed(self) -> None:
        if not self.active:
            return
        for fam in self.FAMILIES:
            pend = self._pending[fam]
            if not pend:
                continue
            keep_idx = 0
            for idx, (e0, e1) in enumerate(pend):
                if e1.query():
                    self._accum_us[fam] += max(0.0, float(e0.elapsed_time(e1)) * 1000.0)
                    self._sampled_calls[fam] += 1
                    self._free_pool.append((e0, e1))
                    keep_idx = idx + 1
                else:
                    break
            if keep_idx > 0:
                del pend[:keep_idx]

    def begin(self, family: str) -> tuple[torch.cuda.Event, torch.cuda.Event] | None:
        if not self.active or torch.cuda.is_current_stream_capturing():
            return None
        self._call_counts[family] = self._call_counts.get(family, 0) + 1
        pend = self._pending[family]
        if self._free_pool:
            ev0, ev1 = self._free_pool.pop()
        elif len(pend) < self._max_inflight_pairs:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
        else:
            return None
        ev0.record()
        pend.append((ev0, ev1))
        return (ev0, ev1)

    def end(self, pair: tuple[torch.cuda.Event, torch.cuda.Event] | None) -> None:
        if pair is not None:
            pair[1].record()

    def flush_json(self, device: torch.device) -> None:
        if not self.enabled:
            return
        torch.cuda.synchronize(device)
        self.drain_completed()
        summary: dict[str, Any] = {
            "rank": self.rank,
            "world_size": self.world_size,
            "families": {},
        }
        total_us = 0.0
        for fam in self.FAMILIES:
            sampled = int(self._sampled_calls.get(fam, 0))
            fam_sum = float(self._accum_us.get(fam, 0.0))
            calls = int(self._call_counts.get(fam, 0))
            scale = (calls / sampled) if sampled > 0 else 1.0
            est_total_us = fam_sum * scale
            total_us += est_total_us
            summary["families"][fam] = {
                "calls": calls,
                "sampled_calls": sampled,
                "sampled_total_us": round(fam_sum, 3),
                "estimated_total_us": round(est_total_us, 3),
                "mean_us": round(fam_sum / sampled, 3) if sampled > 0 else 0.0,
            }
        summary["total_observed_us"] = round(total_us, 3)
        for fam in self.FAMILIES:
            est = float(summary["families"][fam]["estimated_total_us"])
            summary["families"][fam]["share"] = (
                round(est / total_us, 6) if total_us > 0.0 else 0.0
            )
        target = Path(f"{self.out_path}.rank{self.rank}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Per-Layer Weight Containers
# ---------------------------------------------------------------------------


@dataclass
class _CompressorWeights:
    compress_ratio: int
    comp_idx: int  # 0..2 for cr=2 layers (2, 8, 14), -1 for cr=1 (layer 20)
    norm_weight: torch.Tensor
    wkv_weight: torch.Tensor  # FP32 for cr=2, BF16 for cr=1
    wgate_weight: torch.Tensor | None  # FP32 for cr=2, None for cr=1
    wkv_gate_f32: torch.Tensor | None = None  # [1024, 5120] FP32 for cr=2
    wkv_gate_ozaki_bf16: torch.Tensor | None = None  # [2048, 5120] BF16 for cr=2


@dataclass
class _IndexerWeights:
    owns_k: bool
    kv_src_idx: int
    compress_ratio: int
    is_candidate_source: bool
    uses_candidates: bool
    wq_b_bf16: torch.Tensor  # [4 * 128, 1280] BF16
    weights_proj_bf16: torch.Tensor  # [4, 5120] BF16
    wk_bf16: torch.Tensor | None  # [128, 512] BF16
    k_norm_weight: torch.Tensor | None  # [128] BF16


@dataclass
class _EngramWeights:
    layer_hash_idx: int
    vocab_start_idx: int
    vocab_end_idx: int
    embed_weight_u8: torch.Tensor  # [part_rows, 256] uint8 (FP8 E4M3 bytes)
    embed_scale_u8: torch.Tensor  # [part_rows, 8] uint8 (UE8M0 bytes)
    qk_prod_f32: torch.Tensor  # [4, 5120] FP32 (`q_weight.float() * k_weight.float()`)
    wkv_bf16: torch.Tensor  # [25600, 6144] BF16
    wkv_is_fp8: bool = True


@dataclass
class _LayerWeights:
    layer_id: int
    arena_swa_layer_idx: int
    compress_ratio: int
    kv_src_idx: int  # 0..3 if compress_ratio > 0 else -1
    attn_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    hc_attn_fn_f32: torch.Tensor
    hc_attn_fn_bf16: torch.Tensor
    hc_attn_base_f32: torch.Tensor
    hc_attn_scale_f32: torch.Tensor
    hc_ffn_fn_f32: torch.Tensor
    hc_ffn_fn_bf16: torch.Tensor
    hc_ffn_base_f32: torch.Tensor
    hc_ffn_scale_f32: torch.Tensor
    attn_sink_f32: torch.Tensor  # [8] FP32
    wqkv_a_bf16: torch.Tensor  # [1792, 5120] BF16 (`cat([wq_a, wkv], dim=0)`)
    wq_a_bf16: torch.Tensor  # [1280, 5120] BF16 view
    q_norm_weight: torch.Tensor  # [1280] BF16
    wq_b_bf16: torch.Tensor  # [4096, 1280] BF16
    wq_b_with_idx_bf16: torch.Tensor | None  # [4608, 1280] BF16 on Indexer layers
    wkv_bf16: torch.Tensor  # [512, 5120] BF16 view
    kv_norm_weight: torch.Tensor  # [512] BF16
    wo_a_bf16: torch.Tensor  # [1024, 4096] BF16
    wo_b_bf16: torch.Tensor  # [5120, 1024] BF16
    compressor: _CompressorWeights | None
    indexer: _IndexerWeights | None
    engram: _EngramWeights | None
    gate_weight_f32: torch.Tensor  # [E, 5120] FP32
    gate_bias_f32: torch.Tensor  # [E] FP32
    shared_w13_bf16: torch.Tensor  # [576, 5120] BF16
    shared_w2_bf16: torch.Tensor  # [5120, 288] BF16
    experts_w13_packed: torch.Tensor  # [E, 576, 2560] uint8
    experts_w13_scale: torch.Tensor  # [E, 576, 160] uint8
    experts_w2_packed: torch.Tensor  # [E, 5120, 144] uint8
    experts_w2_scale: torch.Tensor  # [E, 5120, 9] uint8
    top_k: int
    hc_attn_fn_ozaki_bf16: torch.Tensor | None = None
    hc_ffn_fn_ozaki_bf16: torch.Tensor | None = None
    gate_weight_ozaki_bf16: torch.Tensor | None = None
    gate_bias_vl_f32: torch.Tensor | None = None


@dataclass(frozen=True)
class _SailSpecVerifyContext:
    num_sample: int
    sample_rows_np: np.ndarray
    slot_np: np.ndarray
    tok_np: np.ndarray
    pos_np: np.ndarray
    q_start_np: np.ndarray
    pt_np: np.ndarray
    main_x_out: torch.Tensor | None


@dataclass(frozen=True)
class _SailFusedSpecRoundContext:
    num_seqs: int
    width: int
    max_ctx: int
    seq_slots_np: np.ndarray
    pos_starts_np: np.ndarray


@dataclass(frozen=True)
class _SailLaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    spec_ctx: _SailSpecVerifyContext | None = None
    fused_spec_ctx: _SailFusedSpecRoundContext | None = None

