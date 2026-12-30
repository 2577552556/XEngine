# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SM120 DeepSeek-V4.1-Flash weight containers and parallel safetensors loader."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import logging
import mmap
import os
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from evokernels.sm120.dsv41_native_ops import (
    B12xMxfp4MoeWeights,
    Mxfp8LinearWeight,
    prepare_b12x_mxfp4_moe_weights,
    prepare_mxfp8_linear_weight,
)
from xengine_worker.models._fp8_scale_utils import (
    slice_fp8_scale_safetensor as _slice_fp8_scale_safetensor,
)


@dataclass
class _Sm120CompressorWeights:
    compress_ratio: int
    comp_idx: int
    norm_weight: torch.Tensor
    wkv_weight: torch.Tensor
    wgate_weight: torch.Tensor | None
    wkv_gate_bf16: torch.Tensor | None


@dataclass
class _Sm120IndexerWeights:
    owns_k: bool
    kv_src_idx: int
    compress_ratio: int
    is_candidate_source: bool
    uses_candidates: bool
    wq_b: Mxfp8LinearWeight
    weights_proj_bf16: torch.Tensor
    wk_bf16: torch.Tensor | None
    k_norm_weight: torch.Tensor | None


@dataclass
class _Sm120EngramWeights:
    layer_hash_idx: int
    vocab_start_idx: int
    vocab_end_idx: int
    embed_weight_u8: torch.Tensor  # pinned host memory (UVA zero-copy!)
    embed_scale_u8: torch.Tensor  # pinned host memory (UVA zero-copy!)
    qk_prod_f32: torch.Tensor
    wkv: Mxfp8LinearWeight


@dataclass
class _Sm120LayerWeights:
    layer_idx: int
    compress_ratio: int
    kv_src_idx: int
    arena_swa_layer_idx: int
    attn_norm_weight: torch.Tensor
    ffn_norm_weight: torch.Tensor
    hc_attn_fn_bf16: torch.Tensor
    hc_attn_base_f32: torch.Tensor
    hc_attn_scale_f32: torch.Tensor
    hc_ffn_fn_bf16: torch.Tensor
    hc_ffn_base_f32: torch.Tensor
    hc_ffn_scale_f32: torch.Tensor
    attn_sink_f32: torch.Tensor
    q_norm_weight: torch.Tensor
    kv_norm_weight: torch.Tensor
    wq_a_kv: Mxfp8LinearWeight
    wq_b: Mxfp8LinearWeight
    wo_a_groups: tuple[Mxfp8LinearWeight, ...]
    wo_b: Mxfp8LinearWeight
    compressor: _Sm120CompressorWeights | None
    indexer: _Sm120IndexerWeights | None
    engram: _Sm120EngramWeights | None
    gate_weight_bf16: torch.Tensor
    gate_bias_f32: torch.Tensor
    gate_bias_vl_f32: torch.Tensor | None
    shared_w13: Mxfp8LinearWeight
    shared_w2: Mxfp8LinearWeight
    moe_weights: B12xMxfp4MoeWeights
    top_k: int
    wkv_only: Mxfp8LinearWeight | None = None


@dataclass
class _Sm120FusedSpecRoundContext:
    num_seqs: int
    width: int
    max_ctx: int
    seq_slots_np: np.ndarray
    pos_starts_np: np.ndarray


@dataclass
class _Sm120LaunchedStep:
    parity: int
    num_out: int
    sample_slots_out: list[int]
    is_spec_step: bool = False
    num_sample: int = 0
    sample_rows_np: np.ndarray | None = None
    slot_np: np.ndarray | None = None
    tok_np: np.ndarray | None = None
    pos_np: np.ndarray | None = None
    q_start_np: np.ndarray | None = None
    pt_np: np.ndarray | None = None
    main_x_out: torch.Tensor | None = None
    fused_spec_ctx: _Sm120FusedSpecRoundContext | None = None



_ENGRAM_STREAM_CHUNK_BYTES = 64 * 1024 * 1024


def _evict_file_page_cache(path: str | Path) -> None:
    """Advise the OS kernel to drop clean page-cache pages for a finished weight shard."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def _alloc_exact_pinned(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    device: torch.device,
    hm_ext: Any,
    registry: list[tuple[int, mmap.mmap]],
) -> torch.Tensor:
    """Allocate 4 KiB page-aligned CUDA-registered host memory without power-of-2 rounding.

    PyTorch's `CachingHostAllocator` rounds `pin_memory=True` allocations up to the next
    power of two (wasting +75 GiB on 6000D Engram tables and +183 GiB on 5090 18-layer
    host-offloaded deployments). Anonymous `mmap` + `cudaHostRegisterMapped` pins only the
    exact 4 KiB-aligned byte count while remaining UVA-mapped and `is_pinned() == True`.
    """
    numel = 1
    for dim in shape:
        numel *= int(dim)
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    aligned = (nbytes + 4095) & ~4095
    mm = mmap.mmap(
        -1,
        aligned,
        flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
        prot=mmap.PROT_READ | mmap.PROT_WRITE,
    )
    try:
        tensor = torch.frombuffer(mm, dtype=dtype, count=numel).view(shape)
        with torch.cuda.device(device):
            hm_ext.register_mapped_host(tensor.data_ptr(), aligned)
    except BaseException:
        mm.close()
        raise
    registry.append((tensor.data_ptr(), mm))
    return tensor


def release_exact_pinned_allocs(
    registry: list[tuple[int, mmap.mmap]],
    hm_ext: Any | None = None,
) -> None:
    """Unregister and unmap exact-pinned host buffers allocated during weight loading."""
    if not registry:
        return
    if hm_ext is None:
        try:
            from evokernels.sm120.shm_allreduce import get_host_mapped_allreduce_extension

            hm_ext = get_host_mapped_allreduce_extension()
        except Exception:
            hm_ext = None
    items = list(registry)
    registry.clear()
    for host_addr, mm in items:
        if hm_ext is not None:
            try:
                hm_ext.unregister_mapped_host(host_addr)
            except Exception:
                logging.getLogger(__name__).warning(
                    "Failed to unregister mapped host memory during cleanup", exc_info=True
                )
        if not mm.closed:
            try:
                mm.close()
            except BufferError:
                pass


def _stream_engram_slice_into(
    rf: Any,
    *,
    header: dict[str, Any],
    header_len: int,
    key: str,
    lo_row: int,
    hi_row: int,
    dst: torch.Tensor,
) -> None:
    """Stream `[lo_row:hi_row]` of a safetensors Engram tensor directly into pinned memory."""
    if hi_row <= lo_row:
        return
    meta = header[key]
    data_lo, data_hi = meta["data_offsets"]
    row_bytes = int(dst.stride(0)) * int(dst.element_size())
    total_rows = int(meta["shape"][0])
    if (data_hi - data_lo) != total_rows * row_bytes:
        raise ValueError(
            f"Unexpected byte size for {key}: data_bytes={data_hi - data_lo}, "
            f"expected {total_rows} * {row_bytes}"
        )
    start_off = 8 + header_len + data_lo + lo_row * row_bytes
    total_bytes = (hi_row - lo_row) * row_bytes
    mv = memoryview(dst.numpy()).cast("B")
    rf.seek(start_off)
    off = 0
    has_fadvise = hasattr(os, "posix_fadvise")
    fd = rf.fileno()
    while off < total_bytes:
        want = min(_ENGRAM_STREAM_CHUNK_BYTES, total_bytes - off)
        n = rf.readinto(mv[off : off + want])
        if not n:
            raise EOFError(f"Short read on {key} at {off}/{total_bytes}")
        if has_fadvise:
            try:
                os.posix_fadvise(fd, start_off + off, n, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        off += n


def load_deepseek_v41_sm120_weights(self: Any) -> None:
    from safetensors import safe_open

    t_load = time.monotonic()
    idx_path = self.model_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]

    r = self.rank
    vpr = self.vocab_per_rank
    ipr = self.inter_per_rank
    local_q_rows = self.local_heads * self.head_dim
    full_q_dim = self.num_heads * self.head_dim
    full_o_lora_dim = self.o_groups * self.o_lora_rank
    local_o_lora = self.o_local_groups * self.o_lora_rank

    self.staged_weights: list[B12xMxfp4MoeWeights] = []
    self.mapped_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    self._exact_pinned_allocs: list[tuple[int, mmap.mmap]] = []
    host_layers = self.runtime_config.dsv41_host_expert_layers
    if host_layers and (self.ep_plan is None or host_layers > self.num_layers):
        raise ValueError("Host expert layers require node EP and cannot exceed model depth")
    from evokernels.sm120.shm_allreduce import get_host_mapped_allreduce_extension

    hm_ext = get_host_mapped_allreduce_extension()
    mapped_view = hm_ext.mapped_expert_view if host_layers else None
    use_node_ep = self.ep_plan is not None
    ep_resident = self.ep_plan.resident_experts(r) if self.ep_plan is not None else ()
    local_num_experts = len(ep_resident) if use_node_ep else self.n_routed_experts
    moe_inter_local = self.moe_inter_size if use_node_ep else ipr
    exp_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for lid in range(self.num_layers):
        # Keep block scales resident. Place packed bytes directly in exact 4 KiB
        # page-aligned pinned memory during loading, avoiding PyTorch power-of-2 padding.
        if lid < host_layers:
            exp_buffers[lid] = (
                _alloc_exact_pinned(
                    (local_num_experts, 2 * moe_inter_local, self.hidden_size // 2),
                    torch.uint8,
                    device=self.device,
                    hm_ext=hm_ext,
                    registry=self._exact_pinned_allocs,
                ),
                torch.empty((local_num_experts, 2 * moe_inter_local, self.hidden_size // 32), dtype=torch.uint8, device=self.device),
                _alloc_exact_pinned(
                    (local_num_experts, self.hidden_size, moe_inter_local // 2),
                    torch.uint8,
                    device=self.device,
                    hm_ext=hm_ext,
                    registry=self._exact_pinned_allocs,
                ),
                torch.empty((local_num_experts, self.hidden_size, moe_inter_local // 32), dtype=torch.uint8, device=self.device),
            )
        else:
            exp_buffers[lid] = (
                torch.empty((local_num_experts, 2 * moe_inter_local, self.hidden_size // 2), dtype=torch.uint8, device=self.device),
                torch.empty((local_num_experts, 2 * moe_inter_local, self.hidden_size // 32), dtype=torch.uint8, device=self.device),
                torch.empty((local_num_experts, self.hidden_size, moe_inter_local // 2), dtype=torch.uint8, device=self.device),
                torch.empty((local_num_experts, self.hidden_size, moe_inter_local // 32), dtype=torch.uint8, device=self.device),
            )
    mtp_exp_buffers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    if self.dspark_enabled:
        for stg in range(self.num_mtp_layers):
            mtp_exp_buffers[stg] = (
                torch.empty((self.dspark_n_experts, 2 * ipr, self.hidden_size // 2), dtype=torch.uint8, device=self.device),
                torch.empty((self.dspark_n_experts, 2 * ipr, self.hidden_size // 32), dtype=torch.uint8, device=self.device),
                torch.empty((self.dspark_n_experts, self.hidden_size, ipr // 2), dtype=torch.uint8, device=self.device),
                torch.empty((self.dspark_n_experts, self.hidden_size, ipr // 32), dtype=torch.uint8, device=self.device),
            )

    # Preallocate exact-size page-aligned pinned-host Engram shards (UVA zero-copy, zero pow2 waste)
    engram_host_bufs: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for eng_idx, lid in enumerate(self.engram_layer_ids):
        tot_rows = self.engram_num_embeddings[eng_idx]
        part_rows = (tot_rows + self.world_size - 1) // self.world_size
        engram_host_bufs[lid] = (
            _alloc_exact_pinned(
                (part_rows, 256),
                torch.uint8,
                device=self.device,
                hm_ext=hm_ext,
                registry=self._exact_pinned_allocs,
            ),
            _alloc_exact_pinned(
                (part_rows, 8),
                torch.uint8,
                device=self.device,
                hm_ext=hm_ext,
                registry=self._exact_pinned_allocs,
            ),
        )

    tasks_by_shard: dict[str, list[tuple[str, Any]]] = {}

    def _add_task(key: str, spec: Any) -> None:
        tasks_by_shard.setdefault(weight_map[key], []).append((key, spec))

    def _add_opt(key: str, spec: Any) -> None:
        if key in weight_map:
            _add_task(key, spec)

    _add_task("embed.weight", ("full",))
    _add_task("norm.weight", ("full",))
    _add_task("head.weight", ("row_slice", r * vpr, (r + 1) * vpr))

    kv_src_map = {lid: i for i, lid in enumerate(self.kv_source_layers)}
    cr2_comp_idx = 0
    comp_idx_map: dict[int, int] = {}
    for lid in self.kv_source_layers:
        if self.compress_ratios[lid] == 2:
            comp_idx_map[lid] = cr2_comp_idx
            cr2_comp_idx += 1
        else:
            comp_idx_map[lid] = -1

    for lid in range(self.num_layers):
        prefix = f"layers.{lid}"
        _add_task(f"{prefix}.attn_norm.weight", ("full",))
        _add_task(f"{prefix}.ffn_norm.weight", ("full",))
        for sub in ("attn", "ffn"):
            _add_task(f"{prefix}.hc_{sub}_fn", ("full",))
            _add_task(f"{prefix}.hc_{sub}_base", ("full",))
            _add_task(f"{prefix}.hc_{sub}_scale", ("full",))

        _add_task(
            f"{prefix}.attn.attn_sink",
            ("row_slice", r * self.local_heads, (r + 1) * self.local_heads),
        )
        _add_task(f"{prefix}.attn.wq_a.weight", ("full",))
        _add_task(f"{prefix}.attn.wq_a.scale", ("full",))
        _add_task(f"{prefix}.attn.q_norm.weight", ("full",))
        _add_task(
            f"{prefix}.attn.wq_b.weight",
            ("row_slice", r * local_q_rows, (r + 1) * local_q_rows),
        )
        _add_task(
            f"{prefix}.attn.wq_b.scale",
            ("scale_row_slice", r * local_q_rows, (r + 1) * local_q_rows, full_q_dim, self.q_lora_rank),
        )
        _add_task(f"{prefix}.attn.wkv.weight", ("full",))
        _add_task(f"{prefix}.attn.wkv.scale", ("full",))
        _add_task(f"{prefix}.attn.kv_norm.weight", ("full",))
        _add_task(
            f"{prefix}.attn.wo_a.weight",
            ("row_slice", r * local_o_lora, (r + 1) * local_o_lora),
        )
        _add_task(
            f"{prefix}.attn.wo_a.scale",
            ("scale_row_slice", r * local_o_lora, (r + 1) * local_o_lora, full_o_lora_dim, 4096),
        )
        _add_task(
            f"{prefix}.attn.wo_b.weight",
            ("col_slice", r * local_o_lora, (r + 1) * local_o_lora),
        )
        _add_task(
            f"{prefix}.attn.wo_b.scale",
            ("scale_col_slice", r * local_o_lora, (r + 1) * local_o_lora, self.hidden_size, full_o_lora_dim),
        )

        if lid in kv_src_map:
            _add_task(f"{prefix}.attn.compressor.norm.weight", ("full",))
            _add_task(f"{prefix}.attn.compressor.wkv.weight", ("full",))
            if self.compress_ratios[lid] > 1:
                _add_task(f"{prefix}.attn.compressor.wgate.weight", ("full",))

        if lid in self.index_source_layers:
            # Replicate all 32 indexer heads (~50 MiB total across 8 layers) to
            # eliminate all 8x FP32 NCCL AllReduces from the decode hot path.
            _add_task(f"{prefix}.attn.indexer.wq_b.weight", ("full",))
            _add_task(f"{prefix}.attn.indexer.wq_b.scale", ("full",))
            _add_task(f"{prefix}.attn.indexer.weights_proj.weight", ("full",))
            if lid in kv_src_map:
                _add_task(f"{prefix}.attn.indexer.wk.weight", ("full",))
                _add_task(f"{prefix}.attn.indexer.k_norm.weight", ("full",))

        if lid in self.engram_layer_ids:
            eng_idx = self.engram_layer_ids.index(lid)
            tot_rows = self.engram_num_embeddings[eng_idx]
            part_rows = (tot_rows + self.world_size - 1) // self.world_size
            lo_e = min(r * part_rows, tot_rows)
            hi_e = min((r + 1) * part_rows, tot_rows)
            _add_task(f"{prefix}.engram.embed.weight", ("engram_host_w", lid, lo_e, hi_e))
            _add_task(f"{prefix}.engram.embed.scale", ("engram_host_s", lid, lo_e, hi_e))
            _add_task(f"{prefix}.engram.q_weight", ("full",))
            _add_task(f"{prefix}.engram.k_weight", ("full",))
            _add_task(f"{prefix}.engram.wkv.weight", ("full",))
            _add_task(f"{prefix}.engram.wkv.scale", ("full",))

        _add_task(f"{prefix}.ffn.gate.weight", ("full",))
        _add_task(f"{prefix}.ffn.gate.bias", ("full",))
        _add_opt(f"{prefix}.ffn.gate.bias_vl", ("full",))
        for sw in ("w1", "w3"):
            _add_task(
                f"{prefix}.ffn.shared_experts.{sw}.weight",
                ("row_slice", r * ipr, (r + 1) * ipr),
            )
            _add_task(
                f"{prefix}.ffn.shared_experts.{sw}.scale",
                ("scale_row_slice", r * ipr, (r + 1) * ipr, self.moe_inter_size, self.hidden_size),
            )
        _add_task(
            f"{prefix}.ffn.shared_experts.w2.weight",
            ("col_slice", r * ipr, (r + 1) * ipr),
        )
        _add_task(
            f"{prefix}.ffn.shared_experts.w2.scale",
            ("scale_col_slice", r * ipr, (r + 1) * ipr, self.hidden_size, self.moe_inter_size),
        )
        if use_node_ep:
            for local_slot, e_id in enumerate(ep_resident):
                _add_task(f"{prefix}.ffn.experts.{e_id}.w1.weight", ("ep_w13_p", lid, local_slot, 0))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w1.scale", ("ep_w13_s", lid, local_slot, 0))
                _add_task(
                    f"{prefix}.ffn.experts.{e_id}.w3.weight",
                    ("ep_w13_p", lid, local_slot, moe_inter_local),
                )
                _add_task(
                    f"{prefix}.ffn.experts.{e_id}.w3.scale",
                    ("ep_w13_s", lid, local_slot, moe_inter_local),
                )
                _add_task(f"{prefix}.ffn.experts.{e_id}.w2.weight", ("ep_w2_p", lid, local_slot))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w2.scale", ("ep_w2_s", lid, local_slot))
        else:
            for e_id in range(self.n_routed_experts):
                _add_task(f"{prefix}.ffn.experts.{e_id}.w1.weight", ("exp_w13_p", lid, e_id, 0))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w1.scale", ("exp_w13_s", lid, e_id, 0))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w3.weight", ("exp_w13_p", lid, e_id, ipr))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w3.scale", ("exp_w13_s", lid, e_id, ipr))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w2.weight", ("exp_w2_p", lid, e_id))
                _add_task(f"{prefix}.ffn.experts.{e_id}.w2.scale", ("exp_w2_s", lid, e_id))

    if self.dspark_enabled:
        _add_task("mtp.0.main_proj.weight", ("full",))
        _add_task("mtp.0.main_proj.scale", ("full",))
        _add_task("mtp.0.main_norm.weight", ("full",))
        last_m = f"mtp.{self.num_mtp_layers - 1}"
        _add_task(f"{last_m}.norm.weight", ("full",))
        _add_task(f"{last_m}.markov_head.embed.weight", ("full",))
        _add_task(
            f"{last_m}.markov_head.head.weight",
            ("row_slice", r * vpr, (r + 1) * vpr),
        )
        for stg in range(self.num_mtp_layers):
            mprefix = f"mtp.{stg}"
            _add_task(f"{mprefix}.attn_norm.weight", ("full",))
            _add_task(f"{mprefix}.ffn_norm.weight", ("full",))
            for sub in ("attn", "ffn"):
                _add_task(f"{mprefix}.hc_{sub}_fn", ("full",))
                _add_task(f"{mprefix}.hc_{sub}_base", ("full",))
                _add_task(f"{mprefix}.hc_{sub}_scale", ("full",))
            _add_task(
                f"{mprefix}.attn.attn_sink",
                ("row_slice", r * self.local_heads, (r + 1) * self.local_heads),
            )
            _add_task(f"{mprefix}.attn.wq_a.weight", ("full",))
            _add_task(f"{mprefix}.attn.wq_a.scale", ("full",))
            _add_task(f"{mprefix}.attn.q_norm.weight", ("full",))
            _add_task(
                f"{mprefix}.attn.wq_b.weight",
                ("row_slice", r * local_q_rows, (r + 1) * local_q_rows),
            )
            _add_task(
                f"{mprefix}.attn.wq_b.scale",
                ("scale_row_slice", r * local_q_rows, (r + 1) * local_q_rows, full_q_dim, self.q_lora_rank),
            )
            _add_task(f"{mprefix}.attn.wkv.weight", ("full",))
            _add_task(f"{mprefix}.attn.wkv.scale", ("full",))
            _add_task(f"{mprefix}.attn.kv_norm.weight", ("full",))
            _add_task(
                f"{mprefix}.attn.wo_a.weight",
                ("row_slice", r * local_o_lora, (r + 1) * local_o_lora),
            )
            _add_task(
                f"{mprefix}.attn.wo_a.scale",
                ("scale_row_slice", r * local_o_lora, (r + 1) * local_o_lora, full_o_lora_dim, 4096),
            )
            _add_task(
                f"{mprefix}.attn.wo_b.weight",
                ("col_slice", r * local_o_lora, (r + 1) * local_o_lora),
            )
            _add_task(
                f"{mprefix}.attn.wo_b.scale",
                ("scale_col_slice", r * local_o_lora, (r + 1) * local_o_lora, self.hidden_size, full_o_lora_dim),
            )
            _add_task(f"{mprefix}.ffn.gate.weight", ("full",))
            _add_task(f"{mprefix}.ffn.gate.bias", ("full",))
            for sw in ("w1", "w3"):
                _add_task(
                    f"{mprefix}.ffn.shared_experts.{sw}.weight",
                    ("row_slice", r * ipr, (r + 1) * ipr),
                )
                _add_task(
                    f"{mprefix}.ffn.shared_experts.{sw}.scale",
                    ("scale_row_slice", r * ipr, (r + 1) * ipr, self.moe_inter_size, self.hidden_size),
                )
            _add_task(
                f"{mprefix}.ffn.shared_experts.w2.weight",
                ("col_slice", r * ipr, (r + 1) * ipr),
            )
            _add_task(
                f"{mprefix}.ffn.shared_experts.w2.scale",
                ("scale_col_slice", r * ipr, (r + 1) * ipr, self.hidden_size, self.moe_inter_size),
            )
            for e_id in range(self.dspark_n_experts):
                _add_task(f"{mprefix}.ffn.experts.{e_id}.w1.weight", ("mtp_w13_p", stg, e_id, 0))
                _add_task(f"{mprefix}.ffn.experts.{e_id}.w1.scale", ("mtp_w13_s", stg, e_id, 0))
                _add_task(f"{mprefix}.ffn.experts.{e_id}.w3.weight", ("mtp_w13_p", stg, e_id, ipr))
                _add_task(f"{mprefix}.ffn.experts.{e_id}.w3.scale", ("mtp_w13_s", stg, e_id, ipr))
                _add_task(f"{mprefix}.ffn.experts.{e_id}.w2.weight", ("mtp_w2_p", stg, e_id))
                _add_task(f"{mprefix}.ffn.experts.{e_id}.w2.scale", ("mtp_w2_s", stg, e_id))

    loaded_cpu: dict[str, torch.Tensor] = {}

    def load_shared_w2(layer_prefix: str) -> Mxfp8LinearWeight:
        # Both the main model and DSpark consume the same padded SwiGLU buffer.
        base = f"{layer_prefix}.ffn.shared_experts.w2"
        weight = prepare_mxfp8_linear_weight(
            loaded_cpu.pop(f"{base}.weight"),
            loaded_cpu.pop(f"{base}.scale"),
            device=self.device,
            pad_k=self.shared_pad_k,
        )
        if weight.in_features != self.inter_per_rank + self.shared_pad_k:
            raise ValueError(f"{base} input width does not match the shared expert buffer")
        return weight

    def _load_shard_cpu(
        shard_item: tuple[str, list[tuple[str, Any]]],
    ) -> list[tuple[str, Any, torch.Tensor | None]]:
        shard_file, entries = shard_item
        shard_path = str(self.model_dir / shard_file)
        out_items: list[tuple[str, Any, torch.Tensor | None]] = []
        # Pure-Engram shards (94 GiB each in DS-V4.1) bypass safe_open mmap completely
        # and stream directly into pinned host buffers with zero temporary copies.
        if entries and all(spec[0] in ("engram_host_w", "engram_host_s") for _, spec in entries):
            with open(shard_path, "rb", buffering=0) as rf:
                header_len = struct.unpack("<Q", rf.read(8))[0]
                header = json.loads(rf.read(header_len))
                for key, spec in entries:
                    kind, eng_lid, lo_e, hi_e = spec
                    if hi_e > lo_e:
                        dst = engram_host_bufs[eng_lid][0 if kind == "engram_host_w" else 1][: hi_e - lo_e]
                        _stream_engram_slice_into(
                            rf,
                            header=header,
                            header_len=header_len,
                            key=key,
                            lo_row=lo_e,
                            hi_row=hi_e,
                            dst=dst,
                        )
                    out_items.append((key, spec, None))
            return out_items

        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key, spec in entries:
                kind = spec[0]
                sl = f.get_slice(key)
                if kind == "full":
                    out_items.append((key, spec, sl[:].contiguous()))
                elif kind == "row_slice":
                    out_items.append((key, spec, sl[spec[1] : spec[2]].contiguous()))
                elif kind == "col_slice":
                    out_items.append((key, spec, sl[:, spec[1] : spec[2]].contiguous()))
                elif kind in ("scale_row_slice", "scale_col_slice"):
                    _, lo_s, hi_s, full_out_s, full_in_s = spec
                    out_items.append(
                        (
                            key,
                            spec,
                            _slice_fp8_scale_safetensor(
                                sl,
                                key=key,
                                kind=kind,
                                lo=lo_s,
                                hi=hi_s,
                                full_out_features=full_out_s,
                                full_in_features=full_in_s,
                            ),
                        )
                    )
                elif kind in ("engram_host_w", "engram_host_s"):
                    _, eng_lid, lo_e, hi_e = spec
                    if hi_e > lo_e:
                        dst = engram_host_bufs[eng_lid][0 if kind == "engram_host_w" else 1][: hi_e - lo_e]
                        with open(shard_path, "rb", buffering=0) as rf:
                            header_len = struct.unpack("<Q", rf.read(8))[0]
                            header = json.loads(rf.read(header_len))
                            _stream_engram_slice_into(
                                rf,
                                header=header,
                                header_len=header_len,
                                key=key,
                                lo_row=lo_e,
                                hi_row=hi_e,
                                dst=dst,
                            )
                    out_items.append((key, spec, None))
                elif kind in ("exp_w13_p", "exp_w13_s", "mtp_w13_p", "mtp_w13_s"):
                    out_items.append(
                        (key, spec, sl[r * ipr : (r + 1) * ipr].contiguous().view(torch.uint8))
                    )
                elif kind in ("exp_w2_p", "mtp_w2_p"):
                    out_items.append(
                        (
                            key,
                            spec,
                            sl[:, r * (ipr // 2) : (r + 1) * (ipr // 2)].contiguous().view(torch.uint8),
                        )
                    )
                elif kind in ("exp_w2_s", "mtp_w2_s"):
                    out_items.append(
                        (
                            key,
                            spec,
                            sl[:, r * (ipr // 32) : (r + 1) * (ipr // 32)].contiguous().view(torch.uint8),
                        )
                    )
                elif kind == "ep_w13_p" and spec[1] < host_layers:
                    _, lid_h, slot_h, row_off_h = spec
                    exp_buffers[lid_h][0][slot_h, row_off_h : row_off_h + moe_inter_local].copy_(
                        sl[:].contiguous().view(torch.uint8)
                    )
                    out_items.append((key, ("_done",), None))
                elif kind == "ep_w2_p" and spec[1] < host_layers:
                    _, lid_h, slot_h = spec
                    exp_buffers[lid_h][2][slot_h].copy_(sl[:].contiguous().view(torch.uint8))
                    out_items.append((key, ("_done",), None))
                elif kind in ("ep_w13_p", "ep_w13_s", "ep_w2_p", "ep_w2_s"):
                    out_items.append((key, spec, sl[:].contiguous().view(torch.uint8)))
        _evict_file_page_cache(shard_path)
        return out_items

    shard_items = sorted(tasks_by_shard.items())
    load_workers = self.runtime_config.dsv41_load_workers
    if load_workers <= 0:
        load_workers = 1 if host_layers > 0 else 4
    with ThreadPoolExecutor(max_workers=load_workers) as pool:
        for b_start in range(0, len(shard_items), load_workers):
            for shard_out in pool.map(_load_shard_cpu, shard_items[b_start : b_start + load_workers]):
                for key, spec, cpu_t in shard_out:
                    kind = spec[0]
                    if kind in ("full", "row_slice", "col_slice", "scale_row_slice", "scale_col_slice"):
                        assert cpu_t is not None
                        loaded_cpu[key] = cpu_t
                    elif kind == "exp_w13_p":
                        assert cpu_t is not None
                        _, lid, e_id, row_off = spec
                        exp_buffers[lid][0][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                    elif kind == "exp_w13_s":
                        assert cpu_t is not None
                        _, lid, e_id, row_off = spec
                        exp_buffers[lid][1][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                    elif kind == "exp_w2_p":
                        assert cpu_t is not None
                        _, lid, e_id = spec
                        exp_buffers[lid][2][e_id].copy_(cpu_t, non_blocking=True)
                    elif kind == "exp_w2_s":
                        assert cpu_t is not None
                        _, lid, e_id = spec
                        exp_buffers[lid][3][e_id].copy_(cpu_t, non_blocking=True)
                    elif kind == "ep_w13_p":
                        assert cpu_t is not None
                        _, lid, slot_id, row_off = spec
                        exp_buffers[lid][0][slot_id, row_off : row_off + moe_inter_local].copy_(
                            cpu_t, non_blocking=True
                        )
                    elif kind == "ep_w13_s":
                        assert cpu_t is not None
                        _, lid, slot_id, row_off = spec
                        exp_buffers[lid][1][slot_id, row_off : row_off + moe_inter_local].copy_(
                            cpu_t, non_blocking=True
                        )
                    elif kind == "ep_w2_p":
                        assert cpu_t is not None
                        _, lid, slot_id = spec
                        exp_buffers[lid][2][slot_id].copy_(cpu_t, non_blocking=True)
                    elif kind == "ep_w2_s":
                        assert cpu_t is not None
                        _, lid, slot_id = spec
                        exp_buffers[lid][3][slot_id].copy_(cpu_t, non_blocking=True)
                    elif kind == "mtp_w13_p":
                        assert cpu_t is not None
                        _, stg, e_id, row_off = spec
                        mtp_exp_buffers[stg][0][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                    elif kind == "mtp_w13_s":
                        assert cpu_t is not None
                        _, stg, e_id, row_off = spec
                        mtp_exp_buffers[stg][1][e_id, row_off : row_off + ipr].copy_(cpu_t, non_blocking=True)
                    elif kind == "mtp_w2_p":
                        assert cpu_t is not None
                        _, stg, e_id = spec
                        mtp_exp_buffers[stg][2][e_id].copy_(cpu_t, non_blocking=True)
                    elif kind == "mtp_w2_s":
                        assert cpu_t is not None
                        _, stg, e_id = spec
                        mtp_exp_buffers[stg][3][e_id].copy_(cpu_t, non_blocking=True)
            torch.cuda.synchronize(self.device)

    if dist.is_initialized() and getattr(self, "exchange_group", None) is not None:
        dist.barrier(group=self.exchange_group)
    if r == 0:
        for sf in set(weight_map.values()):
            _evict_file_page_cache(self.model_dir / sf)

    if self.runtime_config.dsv41_host_embedding:
        with torch.cuda.device(self.device):
            ew = loaded_cpu.pop("embed.weight")
            ep = _alloc_exact_pinned(
                tuple(ew.shape),
                torch.bfloat16,
                device=self.device,
                hm_ext=hm_ext,
                registry=self._exact_pinned_allocs,
            )
            ep.copy_(ew)
            del ew
            self.embed_weight = hm_ext.mapped_expert_view(ep.view(torch.uint8)).view(torch.bfloat16)
    else:
        self.embed_weight = loaded_cpu.pop("embed.weight").to(device=self.device, dtype=torch.bfloat16).contiguous()
    self.final_norm_weight = loaded_cpu.pop("norm.weight").to(device=self.device, dtype=torch.bfloat16).contiguous()
    self.head_weight_bf16 = loaded_cpu.pop("head.weight").to(device=self.device, dtype=torch.bfloat16).contiguous()

    layers: list[_Sm120LayerWeights] = []
    for lid in range(self.num_layers):
        prefix = f"layers.{lid}"
        cr = self.compress_ratios[lid]
        cur_kv_src = -1
        if cr > 0:
            for src_i, src_lid in enumerate(self.kv_source_layers):
                if src_lid <= lid and self.compress_ratios[src_lid] == cr:
                    cur_kv_src = src_i

        comp_w: _Sm120CompressorWeights | None = None
        if lid in kv_src_map:
            cn = loaded_cpu.pop(f"{prefix}.attn.compressor.norm.weight").to(self.device, torch.bfloat16).contiguous()
            if cr > 1:
                cwkv_cpu = loaded_cpu.pop(f"{prefix}.attn.compressor.wkv.weight")
                cwgate_cpu = loaded_cpu.pop(f"{prefix}.attn.compressor.wgate.weight")
                if cwkv_cpu.dtype != torch.bfloat16 or cwgate_cpu.dtype != torch.bfloat16:
                    raise ValueError("Expected BF16 compressor weights")
                cwkv_gate = torch.cat([cwkv_cpu, cwgate_cpu], dim=0).to(self.device).contiguous()
                cwkv = cwkv_gate[: self.head_dim]
                cwgate = cwkv_gate[self.head_dim :]
            else:
                cwkv = loaded_cpu.pop(f"{prefix}.attn.compressor.wkv.weight").to(self.device, torch.bfloat16).contiguous()
                cwgate = None
                cwkv_gate = None
            comp_w = _Sm120CompressorWeights(
                compress_ratio=cr,
                comp_idx=comp_idx_map[lid],
                norm_weight=cn,
                wkv_weight=cwkv,
                wgate_weight=cwgate,
                wkv_gate_bf16=cwkv_gate,
            )

        idx_w: _Sm120IndexerWeights | None = None
        if lid in self.index_source_layers:
            owns_k = lid in kv_src_map
            iwq = prepare_mxfp8_linear_weight(
                loaded_cpu.pop(f"{prefix}.attn.indexer.wq_b.weight"),
                loaded_cpu.pop(f"{prefix}.attn.indexer.wq_b.scale"),
                device=self.device,
            )
            iwp = loaded_cpu.pop(f"{prefix}.attn.indexer.weights_proj.weight").to(self.device, torch.bfloat16).contiguous()
            iwk = (
                loaded_cpu.pop(f"{prefix}.attn.indexer.wk.weight").to(self.device, torch.bfloat16).contiguous()
                if owns_k
                else None
            )
            ikn = (
                loaded_cpu.pop(f"{prefix}.attn.indexer.k_norm.weight").to(self.device, torch.bfloat16).contiguous()
                if owns_k
                else None
            )
            idx_w = _Sm120IndexerWeights(
                owns_k=owns_k,
                kv_src_idx=cur_kv_src,
                compress_ratio=cr,
                is_candidate_source=(lid == self.candidate_source_layer),
                uses_candidates=(0 <= self.candidate_source_layer < lid),
                wq_b=iwq,
                weights_proj_bf16=iwp,
                wk_bf16=iwk,
                k_norm_weight=ikn,
            )

        eng_w: _Sm120EngramWeights | None = None
        if lid in self.engram_layer_ids:
            eh_idx = self.engram_layer_ids.index(lid)
            tot_rows = self.engram_num_embeddings[eh_idx]
            part_rows = (tot_rows + self.world_size - 1) // self.world_size
            qw = loaded_cpu.pop(f"{prefix}.engram.q_weight").to(self.device, torch.float32)
            kw = loaded_cpu.pop(f"{prefix}.engram.k_weight").to(self.device, torch.float32)
            ewkv = prepare_mxfp8_linear_weight(
                loaded_cpu.pop(f"{prefix}.engram.wkv.weight"),
                loaded_cpu.pop(f"{prefix}.engram.wkv.scale"),
                device=self.device,
            )
            eng_w = _Sm120EngramWeights(
                layer_hash_idx=eh_idx,
                vocab_start_idx=r * part_rows,
                vocab_end_idx=min((r + 1) * part_rows, tot_rows),
                embed_weight_u8=engram_host_bufs[lid][0],
                embed_scale_u8=engram_host_bufs[lid][1],
                qk_prod_f32=(qw * kw).contiguous(),
                wkv=ewkv,
            )

        wo_a_w_cpu = loaded_cpu.pop(f"{prefix}.attn.wo_a.weight")
        wo_a_s_cpu = loaded_cpu.pop(f"{prefix}.attn.wo_a.scale")
        wo_a_groups: list[Mxfp8LinearWeight] = []
        for g in range(self.o_local_groups):
            glo = g * self.o_lora_rank
            ghi = glo + self.o_lora_rank
            wo_a_groups.append(
                prepare_mxfp8_linear_weight(
                    wo_a_w_cpu[glo:ghi],
                    wo_a_s_cpu[glo // 32 : ghi // 32],
                    device=self.device,
                )
            )

        w13_p, w13_s, w2_p, w2_s = exp_buffers.pop(lid)
        if lid < host_layers:
            assert mapped_view is not None
            w13_p = mapped_view(w13_p)
            w2_p = mapped_view(w2_p)
        moe_w = prepare_b12x_mxfp4_moe_weights(
            w13_p,
            w13_s,
            w2_p,
            w2_s,
            num_experts=local_num_experts,
            hidden_size=self.hidden_size,
            inter_per_rank=moe_inter_local,
            top_k=self.num_experts_per_tok,
            swiglu_limit=self.swiglu_limit,
        )
        if lid < host_layers:
            impl = moe_w.prepared_experts._impl
            if impl.w1_fp4.data_ptr() != w13_p.data_ptr() or impl.w2_fp4.data_ptr() != w2_p.data_ptr():
                raise RuntimeError("b12x repack did not retain mapped expert storage")
            if self.runtime_config.dsv41_stage_min_rows:
                if not self.staged_weights:
                    self.stage_pair = (
                        torch.empty_like(w13_p, device=self.device),
                        torch.empty_like(w2_p, device=self.device),
                    )
                    self.active_slots = torch.empty(local_num_experts, dtype=torch.int32, device=self.device)
                staged = prepare_b12x_mxfp4_moe_weights(
                    self.stage_pair[0], w13_s, self.stage_pair[1], w2_s,
                    num_experts=local_num_experts,
                    hidden_size=self.hidden_size,
                    inter_per_rank=moe_inter_local,
                    top_k=self.num_experts_per_tok,
                    swiglu_limit=self.swiglu_limit,
                )
                packed = staged.prepared_experts._impl
                if (packed.w1_fp4.data_ptr(), packed.w2_fp4.data_ptr()) != tuple(
                    t.data_ptr() for t in self.stage_pair
                ):
                    raise RuntimeError("b12x repacked the shared staging buffer")
                self.staged_weights.append(staged)
                self.mapped_pairs.append((w13_p, w2_p))
        del w13_p, w13_s, w2_p, w2_s

        # Fuse `wq_a` (1536 x 5120) + `wkv` (512 x 5120) into one [2048, 5120] MXFP8 GEMM,
        # and fuse `shared_experts.w1` + `w3` into one [2 * ipr, 5120] MXFP8 GEMM.
        wqa_w = loaded_cpu.pop(f"{prefix}.attn.wq_a.weight")
        wqa_s = loaded_cpu.pop(f"{prefix}.attn.wq_a.scale")
        wkv_w = loaded_cpu.pop(f"{prefix}.attn.wkv.weight")
        wkv_s = loaded_cpu.pop(f"{prefix}.attn.wkv.scale")
        wqa_kv = prepare_mxfp8_linear_weight(
            torch.cat([wqa_w, wkv_w], dim=0),
            torch.cat([wqa_s, wkv_s], dim=0),
            device=self.device,
        )
        sw1_w = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w1.weight")
        sw1_s = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w1.scale")
        sw3_w = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w3.weight")
        sw3_s = loaded_cpu.pop(f"{prefix}.ffn.shared_experts.w3.scale")
        sw13 = prepare_mxfp8_linear_weight(
            torch.cat([sw1_w, sw3_w], dim=0),
            torch.cat([sw1_s, sw3_s], dim=0),
            device=self.device,
        )

        bias_vl_cpu = loaded_cpu.pop(f"{prefix}.ffn.gate.bias_vl", None)
        layers.append(
            _Sm120LayerWeights(
                layer_idx=lid,
                compress_ratio=cr,
                kv_src_idx=cur_kv_src,
                arena_swa_layer_idx=lid,
                attn_norm_weight=loaded_cpu.pop(f"{prefix}.attn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                ffn_norm_weight=loaded_cpu.pop(f"{prefix}.ffn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                hc_attn_fn_bf16=loaded_cpu.pop(f"{prefix}.hc_attn_fn").to(self.device, torch.bfloat16).contiguous(),
                hc_attn_base_f32=loaded_cpu.pop(f"{prefix}.hc_attn_base").to(self.device, torch.float32).contiguous(),
                hc_attn_scale_f32=loaded_cpu.pop(f"{prefix}.hc_attn_scale").to(self.device, torch.float32).contiguous(),
                hc_ffn_fn_bf16=loaded_cpu.pop(f"{prefix}.hc_ffn_fn").to(self.device, torch.bfloat16).contiguous(),
                hc_ffn_base_f32=loaded_cpu.pop(f"{prefix}.hc_ffn_base").to(self.device, torch.float32).contiguous(),
                hc_ffn_scale_f32=loaded_cpu.pop(f"{prefix}.hc_ffn_scale").to(self.device, torch.float32).contiguous(),
                attn_sink_f32=loaded_cpu.pop(f"{prefix}.attn.attn_sink").to(self.device, torch.float32).contiguous(),
                q_norm_weight=loaded_cpu.pop(f"{prefix}.attn.q_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                kv_norm_weight=loaded_cpu.pop(f"{prefix}.attn.kv_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                wq_a_kv=wqa_kv,
                wq_b=prepare_mxfp8_linear_weight(
                    loaded_cpu.pop(f"{prefix}.attn.wq_b.weight"),
                    loaded_cpu.pop(f"{prefix}.attn.wq_b.scale"),
                    device=self.device,
                ),
                wo_a_groups=tuple(wo_a_groups),
                wo_b=prepare_mxfp8_linear_weight(
                    loaded_cpu.pop(f"{prefix}.attn.wo_b.weight"),
                    loaded_cpu.pop(f"{prefix}.attn.wo_b.scale"),
                    device=self.device,
                ),
                compressor=comp_w,
                indexer=idx_w,
                engram=eng_w,
                gate_weight_bf16=loaded_cpu.pop(f"{prefix}.ffn.gate.weight").to(self.device, torch.bfloat16).contiguous(),
                gate_bias_f32=loaded_cpu.pop(f"{prefix}.ffn.gate.bias").to(self.device, torch.float32).contiguous(),
                gate_bias_vl_f32=(
                    bias_vl_cpu.to(self.device, torch.float32).contiguous()
                    if bias_vl_cpu is not None
                    else None
                ),
                shared_w13=sw13,
                shared_w2=load_shared_w2(prefix),
                moe_weights=moe_w,
                top_k=self.num_experts_per_tok,
            )
        )

    self.layers = layers
    self.mtp_layers = []
    if self.dspark_enabled:
        self.dspark_main_proj = prepare_mxfp8_linear_weight(
            loaded_cpu.pop("mtp.0.main_proj.weight"),
            loaded_cpu.pop("mtp.0.main_proj.scale"),
            device=self.device,
        )
        self.dspark_main_norm_weight = (
            loaded_cpu.pop("mtp.0.main_norm.weight").to(self.device, torch.bfloat16).contiguous()
        )
        last_m = f"mtp.{self.num_mtp_layers - 1}"
        self.dspark_final_norm_weight = (
            loaded_cpu.pop(f"{last_m}.norm.weight").to(self.device, torch.bfloat16).contiguous()
        )
        self.dspark_markov_embed_bf16 = (
            loaded_cpu.pop(f"{last_m}.markov_head.embed.weight")
            .to(self.device, torch.bfloat16)
            .contiguous()
        )
        self.dspark_markov_head_bf16_t = (
            loaded_cpu.pop(f"{last_m}.markov_head.head.weight")
            .to(self.device, torch.bfloat16)
            .t()
            .contiguous()
        )
        for stg in range(self.num_mtp_layers):
            mprefix = f"mtp.{stg}"
            wo_a_w_cpu = loaded_cpu.pop(f"{mprefix}.attn.wo_a.weight")
            wo_a_s_cpu = loaded_cpu.pop(f"{mprefix}.attn.wo_a.scale")
            wo_a_groups = [
                prepare_mxfp8_linear_weight(
                    wo_a_w_cpu[g * self.o_lora_rank : (g + 1) * self.o_lora_rank],
                    wo_a_s_cpu[(g * self.o_lora_rank) // 32 : ((g + 1) * self.o_lora_rank) // 32],
                    device=self.device,
                )
                for g in range(self.o_local_groups)
            ]
            mw13_p, mw13_s, mw2_p, mw2_s = mtp_exp_buffers.pop(stg)
            mtp_moe_w = prepare_b12x_mxfp4_moe_weights(
                mw13_p,
                mw13_s,
                mw2_p,
                mw2_s,
                num_experts=self.dspark_n_experts,
                hidden_size=self.hidden_size,
                inter_per_rank=ipr,
                top_k=self.dspark_top_k,
                swiglu_limit=self.swiglu_limit,
            )
            del mw13_p, mw13_s, mw2_p, mw2_s
            wqa_w = loaded_cpu.pop(f"{mprefix}.attn.wq_a.weight")
            wqa_s = loaded_cpu.pop(f"{mprefix}.attn.wq_a.scale")
            wkv_w = loaded_cpu.pop(f"{mprefix}.attn.wkv.weight")
            wkv_s = loaded_cpu.pop(f"{mprefix}.attn.wkv.scale")
            wqa_kv = prepare_mxfp8_linear_weight(
                torch.cat([wqa_w, wkv_w], dim=0),
                torch.cat([wqa_s, wkv_s], dim=0),
                device=self.device,
            )
            wkv_only = prepare_mxfp8_linear_weight(wkv_w, wkv_s, device=self.device)
            sw1_w = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w1.weight")
            sw1_s = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w1.scale")
            sw3_w = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w3.weight")
            sw3_s = loaded_cpu.pop(f"{mprefix}.ffn.shared_experts.w3.scale")
            sw13 = prepare_mxfp8_linear_weight(
                torch.cat([sw1_w, sw3_w], dim=0),
                torch.cat([sw1_s, sw3_s], dim=0),
                device=self.device,
            )
            self.mtp_layers.append(
                _Sm120LayerWeights(
                    layer_idx=self.num_layers + stg,
                    compress_ratio=0,
                    kv_src_idx=-1,
                    arena_swa_layer_idx=self.num_layers + stg,
                    attn_norm_weight=loaded_cpu.pop(f"{mprefix}.attn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    ffn_norm_weight=loaded_cpu.pop(f"{mprefix}.ffn_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    hc_attn_fn_bf16=loaded_cpu.pop(f"{mprefix}.hc_attn_fn").to(self.device, torch.bfloat16).contiguous(),
                    hc_attn_base_f32=loaded_cpu.pop(f"{mprefix}.hc_attn_base").to(self.device, torch.float32).contiguous(),
                    hc_attn_scale_f32=loaded_cpu.pop(f"{mprefix}.hc_attn_scale").to(self.device, torch.float32).contiguous(),
                    hc_ffn_fn_bf16=loaded_cpu.pop(f"{mprefix}.hc_ffn_fn").to(self.device, torch.bfloat16).contiguous(),
                    hc_ffn_base_f32=loaded_cpu.pop(f"{mprefix}.hc_ffn_base").to(self.device, torch.float32).contiguous(),
                    hc_ffn_scale_f32=loaded_cpu.pop(f"{mprefix}.hc_ffn_scale").to(self.device, torch.float32).contiguous(),
                    attn_sink_f32=loaded_cpu.pop(f"{mprefix}.attn.attn_sink").to(self.device, torch.float32).contiguous(),
                    q_norm_weight=loaded_cpu.pop(f"{mprefix}.attn.q_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    kv_norm_weight=loaded_cpu.pop(f"{mprefix}.attn.kv_norm.weight").to(self.device, torch.bfloat16).contiguous(),
                    wq_a_kv=wqa_kv,
                    wq_b=prepare_mxfp8_linear_weight(
                        loaded_cpu.pop(f"{mprefix}.attn.wq_b.weight"),
                        loaded_cpu.pop(f"{mprefix}.attn.wq_b.scale"),
                        device=self.device,
                    ),
                    wo_a_groups=tuple(wo_a_groups),
                    wo_b=prepare_mxfp8_linear_weight(
                        loaded_cpu.pop(f"{mprefix}.attn.wo_b.weight"),
                        loaded_cpu.pop(f"{mprefix}.attn.wo_b.scale"),
                        device=self.device,
                    ),
                    compressor=None,
                    indexer=None,
                    engram=None,
                    gate_weight_bf16=loaded_cpu.pop(f"{mprefix}.ffn.gate.weight").to(self.device, torch.bfloat16).contiguous(),
                    gate_bias_f32=loaded_cpu.pop(f"{mprefix}.ffn.gate.bias").to(self.device, torch.float32).contiguous(),
                    gate_bias_vl_f32=None,
                    shared_w13=sw13,
                    shared_w2=load_shared_w2(mprefix),
                    moe_weights=mtp_moe_w,
                    top_k=self.dspark_top_k,
                    wkv_only=wkv_only,
                )
            )
    loaded_cpu.clear()
    gc.collect()
    torch.cuda.empty_cache()
    if self.rank == 0:
        print(
            f"[DeepSeekV41Sm120StepRunner] loaded {len(self.layers)} backbone + "
            f"{len(self.mtp_layers)} DSpark MTP layers (MXFP8 + b12x MXFP4 + UVA Engram) "
            f"in {time.monotonic() - t_load:.1f}s",
            flush=True,
        )
