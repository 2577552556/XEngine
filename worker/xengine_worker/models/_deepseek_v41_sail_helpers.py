# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL DeepSeek-V4.1 initialization helpers, SWA page pool, observer, and weight containers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from xengine_worker.models._deepseek_v41_common import (
    _SwaPagePool as _SwaPagePool,
    _build_engram_tables as _build_engram_tables,
    _is_prime_int as _is_prime_int,
    _precompute_cos_sin_np as _precompute_cos_sin_np,
)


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

