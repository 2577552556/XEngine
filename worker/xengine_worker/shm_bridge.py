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

"""Zero-copy POSIX shared-memory views matching crates/xe-wire/src/lib.rs."""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

XENGINE_SHM_MAGIC: int = 0x5845_4E47_494E_4531
XENGINE_PROTOCOL_VERSION: int = 8
SHM_SUPERBLOCK_STRUCT_BYTES: int = 128
SHM_SUPERBLOCK_REGION_BYTES: int = 4096
SUPERBLOCK_TOTAL_BYTES_OFFSET: int = 48
SUPERBLOCK_PLAN_OFFSETS_OFFSET: int = 56
SUPERBLOCK_PLAN_STRIDE_OFFSET: int = 72
SUPERBLOCK_RESULT_OFFSETS_OFFSET: int = 80
SUPERBLOCK_RESULT_STRIDE_OFFSET: int = 96
SUPERBLOCK_LAYOUT_HASH_OFFSET: int = 104
SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET: int = 112
SUPERBLOCK_ABORT_OFFSET: int = 128
STEP_HEADER_BYTES: int = 64
STEP_HEADER_FLAGS_OFFSET: int = 40
STEP_RESULT_HEADER_BYTES: int = 64
SEQ_STEP_OUTPUT_BYTES: int = 104
SEQ_OUTPUT_LOGPROBS_OFFSET: int = 72
WORKER_STATE_BYTES: int = 64
WORKER_STATES_OFFSET: int = 4096
WORKER_STATES_REGION_BYTES: int = 4096
WORKER_HEARTBEAT_OFFSET: int = 8
WORKER_PID_OFFSET: int = 16
WORKER_SM_ARCH_OFFSET: int = 20
WORKER_STATUS_OFFSET: int = 24
WORKER_ERROR_OFFSET: int = 28
WORKER_FREE_VRAM_OFFSET: int = 32
WORKER_TOTAL_VRAM_OFFSET: int = 36
WORKER_NUMA_OFFSET: int = 40
WORKER_TRITON_RECOMP_OFFSET: int = 44
WORKER_WATCHED_KERNELS_OFFSET: int = 48
WORKER_KV_PAGES_OFFSET: int = 52
WORKER_SWA_PAGES_OFFSET: int = 56
VEC_ALIGN: int = 256
PAGE_ALIGN: int = 4096
ATOMIC_ACQUIRE: int = 2
ATOMIC_RELEASE: int = 3
STEP_FLAG_DECODE_ONLY: int = 1
STEP_FLAG_DEVICE_TOKENS: int = 1 << 1
STEP_FLAG_NEXT_PREPUBLISHED: int = 1 << 2
STEP_FLAG_SAMPLING: int = 1 << 3
STEP_FLAG_PENALTY: int = 1 << 4
STEP_FLAG_LOGIT_MASK: int = 1 << 5
STEP_FLAG_MULTIMODAL: int = 1 << 6
MAX_LOGIT_MASK_VOCAB: int = 262_144
LOGIT_MASK_WORDS: int = MAX_LOGIT_MASK_VOCAB // 32
MM_MANIFEST_PATH_BYTES: int = 512
DECODE_GRAPH_BUCKETS: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    10,
    12,
    16,
    20,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
)
MAX_DECODE_GRAPH_SEQS: int = 512


_WORKER_STATE_TAIL_STRUCT = struct.Struct("<IIIiII")
_WORKER_STATE_PID_ARCH_STRUCT = struct.Struct("<II")
_STEP_HEADER_STRUCT = struct.Struct("<12I")
_STEP_RESULT_HEADER_STRUCT = struct.Struct("<QIII11I")
_SEQ_STEP_OUTPUT_STRUCT = struct.Struct("<II8i8i8I")
_STEP_RESULT_HEADER_ZEROS = (0,) * 11


def _align_up(offset: int, align: int) -> int:
    return (offset + align - 1) & ~(align - 1)


def compute_result_slot_stride(max_seqs: int) -> int:
    """Compute the page-aligned byte stride of one `StepResultSlot`."""
    if max_seqs <= 0:
        raise ValueError(f"max_seqs must be positive, got {max_seqs}")
    payload = STEP_RESULT_HEADER_BYTES + max_seqs * SEQ_STEP_OUTPUT_BYTES
    return _align_up(payload, PAGE_ALIGN)


def select_decode_bucket(num_seqs: int, max_bucket: int) -> int:
    """Select the smallest decode CUDA Graph bucket `>= num_seqs` without silent truncation."""
    if num_seqs <= 0 or num_seqs > max_bucket:
        raise ValueError(
            f"decode num_seqs={num_seqs} is outside supported CUDA Graph range [1, {max_bucket}]"
        )
    for bucket in DECODE_GRAPH_BUCKETS:
        if bucket >= num_seqs and bucket <= max_bucket:
            return bucket
    if max_bucket >= num_seqs:
        return max_bucket
    raise ValueError(
        f"decode num_seqs={num_seqs} exceeds max_graph_bucket={max_bucket}"
    )


@dataclass(frozen=True)
class ShmGeometry:
    """Geometry parameters mirrored identically from Rust `xe_wire::ShmGeometry`."""

    world_size: int
    max_seqs: int
    max_step_tokens: int
    max_decoder_rows: int
    max_pages_per_seq: int
    page_block_tokens: int
    spec_verify_width: int

    @classmethod
    def from_vram_budget(
        cls,
        *,
        world_size: int,
        per_gpu_vram_mb: int,
        reserved_weights_and_workspace_mb: int,
        kv_bytes_per_token_per_gpu: int,
        max_seqs: int,
        max_step_tokens: int,
        max_decoder_rows: int,
        page_block_tokens: int,
        spec_verify_width: int,
    ) -> ShmGeometry | None:
        if (
            world_size <= 0
            or world_size > 16
            or max_seqs <= 0
            or max_step_tokens <= 0
            or max_decoder_rows <= 0
            or max_decoder_rows > max_step_tokens
            or page_block_tokens <= 0
            or kv_bytes_per_token_per_gpu <= 0
            or per_gpu_vram_mb <= reserved_weights_and_workspace_mb
        ):
            return None
        kv_budget_bytes = (per_gpu_vram_mb - reserved_weights_and_workspace_mb) * 1024 * 1024
        bytes_per_page = kv_bytes_per_token_per_gpu * page_block_tokens
        total_pages = kv_budget_bytes // bytes_per_page
        if total_pages <= 0:
            return None
        return cls(
            world_size=world_size,
            max_seqs=max_seqs,
            max_step_tokens=max_step_tokens,
            max_decoder_rows=max_decoder_rows,
            max_pages_per_seq=min(total_pages, 4096),
            page_block_tokens=page_block_tokens,
            spec_verify_width=spec_verify_width,
        )


@dataclass(frozen=True)
class StepPlanLayout:
    """Byte offsets inside one double-buffered `StepPlanSlot`."""

    total_slot_bytes: int
    header_offset: int
    token_ids_offset: int
    positions_offset: int
    req_slot_ids_offset: int
    replay_mask_offset: int
    engram_prev_window_offset: int
    narrow_keep_indices_offset: int
    sample_row_indices_offset: int
    seq_lens_offset: int
    query_start_loc_offset: int
    global_kv_page_table_offset: int
    swa_page_table_offset: int
    compressor_slot_ids_offset: int
    temperatures_offset: int
    top_p_offset: int
    top_k_offset: int
    rng_seeds_offset: int
    presence_penalties_offset: int
    frequency_penalties_offset: int
    penalty_reset_mask_offset: int
    logit_mask_row_flags_offset: int
    logit_mask_bits_offset: int
    mm_manifest_path_offset: int

    @classmethod
    def compute(cls, g: ShmGeometry) -> StepPlanLayout:
        max_t = g.max_step_tokens
        max_dec = g.max_decoder_rows
        max_b = g.max_seqs
        max_p = g.max_pages_per_seq

        header_offset = 0
        cursor = _align_up(STEP_HEADER_BYTES, VEC_ALIGN)

        token_ids_offset = cursor
        cursor = _align_up(cursor + max_t * 4, VEC_ALIGN)

        positions_offset = cursor
        cursor = _align_up(cursor + max_t * 4, VEC_ALIGN)

        req_slot_ids_offset = cursor
        cursor = _align_up(cursor + max_t * 4, VEC_ALIGN)

        replay_mask_offset = cursor
        cursor = _align_up(cursor + max_t, VEC_ALIGN)

        engram_prev_window_offset = cursor
        cursor = _align_up(cursor + max_t * 3 * 4, VEC_ALIGN)

        narrow_keep_indices_offset = cursor
        cursor = _align_up(cursor + max_dec * 4, VEC_ALIGN)

        sample_row_indices_offset = cursor
        cursor = _align_up(cursor + max_dec * 4, VEC_ALIGN)

        seq_lens_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        query_start_loc_offset = cursor
        cursor = _align_up(cursor + (max_b + 1) * 4, VEC_ALIGN)

        global_kv_page_table_offset = cursor
        cursor = _align_up(cursor + max_b * max_p * 4, VEC_ALIGN)

        swa_page_table_offset = cursor
        cursor = _align_up(cursor + max_b * 4 * 4, VEC_ALIGN)

        compressor_slot_ids_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        temperatures_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        top_p_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        top_k_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        rng_seeds_offset = cursor
        cursor = _align_up(cursor + max_b * 8, VEC_ALIGN)

        presence_penalties_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        frequency_penalties_offset = cursor
        cursor = _align_up(cursor + max_b * 4, VEC_ALIGN)

        penalty_reset_mask_offset = cursor
        cursor = _align_up(cursor + max_b, VEC_ALIGN)

        logit_mask_row_flags_offset = cursor
        cursor = _align_up(cursor + max_b, VEC_ALIGN)

        logit_mask_bits_offset = cursor
        cursor = _align_up(cursor + max_b * LOGIT_MASK_WORDS * 4, VEC_ALIGN)

        mm_manifest_path_offset = cursor
        cursor = _align_up(cursor + MM_MANIFEST_PATH_BYTES, 4096)

        return cls(
            total_slot_bytes=cursor,
            header_offset=header_offset,
            token_ids_offset=token_ids_offset,
            positions_offset=positions_offset,
            req_slot_ids_offset=req_slot_ids_offset,
            replay_mask_offset=replay_mask_offset,
            engram_prev_window_offset=engram_prev_window_offset,
            narrow_keep_indices_offset=narrow_keep_indices_offset,
            sample_row_indices_offset=sample_row_indices_offset,
            seq_lens_offset=seq_lens_offset,
            query_start_loc_offset=query_start_loc_offset,
            global_kv_page_table_offset=global_kv_page_table_offset,
            swa_page_table_offset=swa_page_table_offset,
            compressor_slot_ids_offset=compressor_slot_ids_offset,
            temperatures_offset=temperatures_offset,
            top_p_offset=top_p_offset,
            top_k_offset=top_k_offset,
            rng_seeds_offset=rng_seeds_offset,
            presence_penalties_offset=presence_penalties_offset,
            frequency_penalties_offset=frequency_penalties_offset,
            penalty_reset_mask_offset=penalty_reset_mask_offset,
            logit_mask_row_flags_offset=logit_mask_row_flags_offset,
            logit_mask_bits_offset=logit_mask_bits_offset,
            mm_manifest_path_offset=mm_manifest_path_offset,
        )


@dataclass(frozen=True)
class ShmSuperblock:
    magic: int
    protocol_version: int
    geometry: ShmGeometry
    master_pid: int
    total_shm_bytes: int
    plan_slot_offsets: tuple[int, int]
    plan_slot_stride: int
    result_slot_offsets: tuple[int, int]
    result_slot_stride: int
    layout_hash: int
    max_decode_graph_seqs: int


def compute_layout_hash(layout: StepPlanLayout, result_slot_stride: int) -> int:
    """Match `xe_wire::StepPlanLayout::layout_hash` 64-bit FNV-1a wire ABI hash."""
    fnv_hash = 0xCBF2_9CE4_8422_2325
    fnv_prime = 0x0000_0100_0000_01B3
    mask64 = 0xFFFF_FFFF_FFFF_FFFF
    words = (
        XENGINE_PROTOCOL_VERSION,
        SHM_SUPERBLOCK_STRUCT_BYTES,
        WORKER_STATE_BYTES,
        STEP_HEADER_BYTES,
        STEP_RESULT_HEADER_BYTES,
        SEQ_STEP_OUTPUT_BYTES,
        SUPERBLOCK_ABORT_OFFSET,
        WORKER_STATES_OFFSET,
        STEP_FLAG_DECODE_ONLY,
        STEP_FLAG_DEVICE_TOKENS,
        STEP_FLAG_NEXT_PREPUBLISHED,
        STEP_FLAG_SAMPLING,
        STEP_FLAG_PENALTY,
        STEP_FLAG_LOGIT_MASK,
        STEP_FLAG_MULTIMODAL,
        LOGIT_MASK_WORDS,
        MM_MANIFEST_PATH_BYTES,
        MAX_DECODE_GRAPH_SEQS,
        SUPERBLOCK_TOTAL_BYTES_OFFSET,
        SUPERBLOCK_PLAN_OFFSETS_OFFSET,
        SUPERBLOCK_PLAN_STRIDE_OFFSET,
        SUPERBLOCK_RESULT_OFFSETS_OFFSET,
        SUPERBLOCK_RESULT_STRIDE_OFFSET,
        SUPERBLOCK_LAYOUT_HASH_OFFSET,
        SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET,
        WORKER_HEARTBEAT_OFFSET,
        WORKER_STATUS_OFFSET,
        WORKER_NUMA_OFFSET,
        WORKER_TRITON_RECOMP_OFFSET,
        WORKER_WATCHED_KERNELS_OFFSET,
        WORKER_KV_PAGES_OFFSET,
        WORKER_SWA_PAGES_OFFSET,
        STEP_HEADER_FLAGS_OFFSET,
        SEQ_OUTPUT_LOGPROBS_OFFSET,
        layout.total_slot_bytes,
        layout.header_offset,
        layout.token_ids_offset,
        layout.positions_offset,
        layout.req_slot_ids_offset,
        layout.replay_mask_offset,
        layout.engram_prev_window_offset,
        layout.narrow_keep_indices_offset,
        layout.sample_row_indices_offset,
        layout.seq_lens_offset,
        layout.query_start_loc_offset,
        layout.global_kv_page_table_offset,
        layout.swa_page_table_offset,
        layout.compressor_slot_ids_offset,
        layout.temperatures_offset,
        layout.top_p_offset,
        layout.top_k_offset,
        layout.rng_seeds_offset,
        layout.presence_penalties_offset,
        layout.frequency_penalties_offset,
        layout.penalty_reset_mask_offset,
        layout.logit_mask_row_flags_offset,
        layout.logit_mask_bits_offset,
        layout.mm_manifest_path_offset,
        result_slot_stride,
    )
    for word in words:
        for byte in int(word).to_bytes(8, "little", signed=False):
            fnv_hash ^= byte
            fnv_hash = (fnv_hash * fnv_prime) & mask64
    return fnv_hash


@dataclass(frozen=True, slots=True)
class StepHeader:
    step_id: int
    opcode: int
    num_seqs: int
    num_encoder_tokens: int
    encoder_graph_bucket: int
    num_decoder_rows: int
    decoder_graph_bucket: int
    num_sample_rows: int
    is_dspark_verify: int
    flags: int


@dataclass(frozen=True, slots=True)
class WorkerState:
    ready_step_id: int
    status_code: int
    error_code: int
    device_sm_arch: int
    free_vram_mb: int
    total_vram_mb: int
    numa_node: int


@dataclass(frozen=True, slots=True)
class SeqResult:
    req_slot: int
    accepted_token: int
    accepted_logprob_bits: int
    runner_up_token: int = -1
    runner_up_logprob_bits: int = 0
    accepted_tokens: list[int] | None = None
    accepted_logprobs_bits: list[int] | None = None
    next_draft_tokens: list[int] | None = None


_ATOMIC_OPS: tuple[Any, Any, Any, Any] | None = None


def _get_atomic_ops() -> tuple[Any, Any, Any, Any]:
    global _ATOMIC_OPS
    if _ATOMIC_OPS is not None:
        return _ATOMIC_OPS
    last_err: OSError | None = None
    libatomic: ctypes.CDLL | None = None
    for candidate in ("libatomic.so.1", "libatomic.so"):
        try:
            libatomic = ctypes.CDLL(candidate)
            break
        except OSError as exc:
            last_err = exc
    if libatomic is None:
        raise RuntimeError(f"failed to load libatomic.so.1 for C11 SHM atomics: {last_err}")
    load_8 = libatomic["__atomic_load_8"]
    load_8.argtypes = [ctypes.c_void_p, ctypes.c_int]
    load_8.restype = ctypes.c_uint64
    store_8 = libatomic["__atomic_store_8"]
    store_8.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int]
    store_8.restype = None
    load_4 = libatomic["__atomic_load_4"]
    load_4.argtypes = [ctypes.c_void_p, ctypes.c_int]
    load_4.restype = ctypes.c_uint32
    store_4 = libatomic["__atomic_store_4"]
    store_4.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int]
    store_4.restype = None
    _ATOMIC_OPS = (load_8, store_8, load_4, store_4)
    return _ATOMIC_OPS


class ShmBridge:
    """Owned worker attachment with atomic headers and zero-copy payload arrays."""

    def __init__(self, *, name: str, shm_fd: int = -1) -> None:
        if not name or "/" in name or name in {".", ".."}:
            raise ValueError("SHM name must be one nonempty path component")
        self.name = name
        self._closed = False
        (
            self._atomic_load_8,
            self._atomic_store_8,
            self._atomic_load_4,
            self._atomic_store_4,
        ) = _get_atomic_ops()

        if shm_fd >= 0:
            fd = shm_fd
        else:
            path = f"/dev/shm/{name}"
            fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
        try:
            prefix = os.pread(fd, 4096, 0)
            if len(prefix) != 4096:
                raise RuntimeError("SHM superblock is truncated")
            self.superblock = self._parse_superblock(prefix)
            self._mapping = mmap.mmap(
                fd,
                self.superblock.total_shm_bytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        finally:
            os.close(fd)
        _base_probe = ctypes.c_char.from_buffer(self._mapping, 0)
        self._base_addr: int = ctypes.addressof(_base_probe)
        del _base_probe
        self._pid: int = os.getpid()
        self.layout = StepPlanLayout.compute(self.superblock.geometry)
        if self.layout.total_slot_bytes != self.superblock.plan_slot_stride:
            raise RuntimeError(
                f"StepPlanLayout stride mismatch: python={self.layout.total_slot_bytes} "
                f"!= rust={self.superblock.plan_slot_stride}"
            )
        expected_result_stride = compute_result_slot_stride(self.superblock.geometry.max_seqs)
        if self.superblock.result_slot_stride != expected_result_stride:
            raise RuntimeError(
                f"StepResultSlot stride mismatch: superblock={self.superblock.result_slot_stride} "
                f"!= expected={expected_result_stride}"
            )
        expected_hash = compute_layout_hash(self.layout, expected_result_stride)
        if self.superblock.layout_hash != expected_hash:
            raise RuntimeError(
                f"SHM layout hash mismatch: superblock=0x{self.superblock.layout_hash:016x} "
                f"!= expected=0x{expected_hash:016x}"
            )
        expected_plans_base = SHM_SUPERBLOCK_REGION_BYTES + WORKER_STATES_REGION_BYTES
        expected_results_base = expected_plans_base + 2 * self.layout.total_slot_bytes
        expected_total_bytes = expected_results_base + 2 * expected_result_stride
        if (
            self.superblock.plan_slot_offsets
            != (expected_plans_base, expected_plans_base + self.layout.total_slot_bytes)
            or self.superblock.result_slot_offsets
            != (expected_results_base, expected_results_base + expected_result_stride)
            or self.superblock.total_shm_bytes != expected_total_bytes
        ):
            raise RuntimeError("SHM region offsets or total_shm_bytes failed validation")
        self._plan_views: tuple[StepPlanView, ...] = (
            StepPlanView(
                bridge=self,
                base=self.superblock.plan_slot_offsets[0],
                layout=self.layout,
            ),
            StepPlanView(
                bridge=self,
                base=self.superblock.plan_slot_offsets[1],
                layout=self.layout,
            ),
        )
        self._result_views: tuple[StepResultView, ...] = (
            StepResultView(
                bridge=self,
                base=self.superblock.result_slot_offsets[0],
                max_seqs=self.superblock.geometry.max_seqs,
            ),
            StepResultView(
                bridge=self,
                base=self.superblock.result_slot_offsets[1],
                max_seqs=self.superblock.geometry.max_seqs,
            ),
        )

    @staticmethod
    def _parse_superblock(prefix: bytes) -> ShmSuperblock:
        values = struct.unpack_from("<Q9I", prefix, 0)
        magic = values[0]
        protocol_version = values[1]
        if magic != XENGINE_SHM_MAGIC or protocol_version != XENGINE_PROTOCOL_VERSION:
            raise RuntimeError("SHM magic or protocol version mismatch")
        geometry = ShmGeometry(
            world_size=values[2],
            max_seqs=values[3],
            max_step_tokens=values[4],
            max_decoder_rows=values[5],
            max_pages_per_seq=values[6],
            page_block_tokens=values[7],
            spec_verify_width=values[8],
        )
        total_shm_bytes = struct.unpack_from("<Q", prefix, SUPERBLOCK_TOTAL_BYTES_OFFSET)[0]
        plan_slot_offsets = struct.unpack_from("<2Q", prefix, SUPERBLOCK_PLAN_OFFSETS_OFFSET)
        plan_slot_stride = struct.unpack_from("<Q", prefix, SUPERBLOCK_PLAN_STRIDE_OFFSET)[0]
        result_slot_offsets = struct.unpack_from("<2Q", prefix, SUPERBLOCK_RESULT_OFFSETS_OFFSET)
        result_slot_stride = struct.unpack_from("<Q", prefix, SUPERBLOCK_RESULT_STRIDE_OFFSET)[0]
        layout_hash = struct.unpack_from("<Q", prefix, SUPERBLOCK_LAYOUT_HASH_OFFSET)[0]
        max_decode_graph_seqs = struct.unpack_from(
            "<I", prefix, SUPERBLOCK_MAX_DECODE_GRAPH_SEQS_OFFSET
        )[0]
        if max_decode_graph_seqs == 0 or max_decode_graph_seqs > MAX_DECODE_GRAPH_SEQS:
            raise RuntimeError(
                f"SHM max_decode_graph_seqs={max_decode_graph_seqs} outside [1, {MAX_DECODE_GRAPH_SEQS}]"
            )
        return ShmSuperblock(
            magic=magic,
            protocol_version=protocol_version,
            geometry=geometry,
            master_pid=values[9],
            total_shm_bytes=total_shm_bytes,
            plan_slot_offsets=plan_slot_offsets,
            plan_slot_stride=plan_slot_stride,
            result_slot_offsets=result_slot_offsets,
            result_slot_stride=result_slot_stride,
            layout_hash=layout_hash,
            max_decode_graph_seqs=max_decode_graph_seqs,
        )

    def _address(self, offset: int) -> int:
        return self._base_addr + offset

    def load_u64(self, offset: int) -> int:
        return int(self._atomic_load_8(self._address(offset), ATOMIC_ACQUIRE))

    def store_u64(self, offset: int, value: int) -> None:
        self._atomic_store_8(self._address(offset), value, ATOMIC_RELEASE)

    def load_u32(self, offset: int) -> int:
        return int(self._atomic_load_4(self._address(offset), ATOMIC_ACQUIRE))

    def store_u32(self, offset: int, value: int) -> None:
        self._atomic_store_4(self._address(offset), value, ATOMIC_RELEASE)

    def store_i32(self, offset: int, value: int) -> None:
        self._atomic_store_4(self._address(offset), value & 0xFFFF_FFFF, ATOMIC_RELEASE)

    def plan(self, step_id: int) -> StepPlanView:
        return self._plan_views[step_id & 1]

    def result(self, step_id: int) -> StepResultView:
        return self._result_views[step_id & 1]

    def is_aborted(self) -> bool:
        return self.load_u32(SUPERBLOCK_ABORT_OFFSET) != 0

    def touch_heartbeat(self, rank: int) -> None:
        base = WORKER_STATES_OFFSET + rank * WORKER_STATE_BYTES
        self.store_u64(base + WORKER_HEARTBEAT_OFFSET, time.monotonic_ns())

    def write_worker_state(
        self,
        *,
        rank: int,
        ready_step_id: int,
        status_code: int,
        error_code: int,
        device_sm_arch: int,
        free_vram_mb: int,
        total_vram_mb: int,
        numa_node: int,
        triton_recompilations: int = 0,
        watched_kernels: int = 0,
        kv_pages: int = 0,
        swa_pages: int = 0,
    ) -> None:
        base = WORKER_STATES_OFFSET + rank * WORKER_STATE_BYTES
        # Update heartbeat strictly via atomic release store to prevent torn writes with
        # the background `_watchdog_loop` thread (`touch_heartbeat`).
        self.store_u64(base + WORKER_HEARTBEAT_OFFSET, time.monotonic_ns())
        _WORKER_STATE_PID_ARCH_STRUCT.pack_into(
            self._mapping,
            base + WORKER_PID_OFFSET,
            self._pid,
            device_sm_arch,
        )
        _WORKER_STATE_TAIL_STRUCT.pack_into(
            self._mapping,
            base + WORKER_ERROR_OFFSET,
            error_code,
            free_vram_mb,
            total_vram_mb,
            numa_node,
            triton_recompilations,
            watched_kernels,
        )
        self.store_u32(base + WORKER_KV_PAGES_OFFSET, kv_pages)
        self.store_u32(base + WORKER_SWA_PAGES_OFFSET, swa_pages)
        self.store_u64(base, ready_step_id)
        self.store_u32(base + WORKER_STATUS_OFFSET, status_code)

    def array(self, *, offset: int, count: int, dtype: np.dtype) -> np.ndarray:
        return np.frombuffer(self._mapping, dtype=dtype, count=count, offset=offset)

    def close(self) -> None:
        if not self._closed:
            for view in self._plan_views:
                view._release()
            self._plan_views = ()
            self._result_views = ()
            self._mapping.close()
            self._closed = True


class StepPlanView:
    def __init__(self, *, bridge: ShmBridge, base: int, layout: StepPlanLayout) -> None:
        self.bridge = bridge
        self.base = base
        self.layout = layout
        geom = bridge.superblock.geometry
        max_t = geom.max_step_tokens
        max_dec = geom.max_decoder_rows
        max_b = geom.max_seqs
        max_p = geom.max_pages_per_seq
        i32 = np.dtype(np.int32)
        u8 = np.dtype(np.uint8)
        u32 = np.dtype(np.uint32)
        u64 = np.dtype(np.uint64)
        f32 = np.dtype(np.float32)
        self._token_ids: np.ndarray | None = bridge.array(
            offset=base + layout.token_ids_offset, count=max_t, dtype=i32
        )
        self._positions: np.ndarray | None = bridge.array(
            offset=base + layout.positions_offset, count=max_t, dtype=i32
        )
        self._req_slot_ids: np.ndarray | None = bridge.array(
            offset=base + layout.req_slot_ids_offset, count=max_t, dtype=i32
        )
        self._replay_mask: np.ndarray | None = bridge.array(
            offset=base + layout.replay_mask_offset, count=max_t, dtype=u8
        )
        self._engram_prev_window: np.ndarray | None = bridge.array(
            offset=base + layout.engram_prev_window_offset, count=max_t * 3, dtype=i32
        ).reshape(max_t, 3)
        self._narrow_keep_indices: np.ndarray | None = bridge.array(
            offset=base + layout.narrow_keep_indices_offset, count=max_dec, dtype=i32
        )
        self._sample_row_indices: np.ndarray | None = bridge.array(
            offset=base + layout.sample_row_indices_offset, count=max_dec, dtype=i32
        )
        self._seq_lens: np.ndarray | None = bridge.array(
            offset=base + layout.seq_lens_offset, count=max_b, dtype=i32
        )
        self._query_start_loc: np.ndarray | None = bridge.array(
            offset=base + layout.query_start_loc_offset, count=max_b + 1, dtype=i32
        )
        self._global_kv_page_table: np.ndarray | None = bridge.array(
            offset=base + layout.global_kv_page_table_offset, count=max_b * max_p, dtype=i32
        ).reshape(max_b, max_p)
        self._swa_page_table: np.ndarray | None = bridge.array(
            offset=base + layout.swa_page_table_offset, count=max_b * 4, dtype=i32
        ).reshape(max_b, 4)
        self._compressor_slot_ids: np.ndarray | None = bridge.array(
            offset=base + layout.compressor_slot_ids_offset, count=max_b, dtype=i32
        )
        self._temperatures: np.ndarray | None = bridge.array(
            offset=base + layout.temperatures_offset, count=max_b, dtype=f32
        )
        self._top_p: np.ndarray | None = bridge.array(
            offset=base + layout.top_p_offset, count=max_b, dtype=f32
        )
        self._top_k: np.ndarray | None = bridge.array(
            offset=base + layout.top_k_offset, count=max_b, dtype=i32
        )
        self._rng_seeds: np.ndarray | None = bridge.array(
            offset=base + layout.rng_seeds_offset, count=max_b, dtype=u64
        )
        self._presence_penalties: np.ndarray | None = bridge.array(
            offset=base + layout.presence_penalties_offset, count=max_b, dtype=f32
        )
        self._frequency_penalties: np.ndarray | None = bridge.array(
            offset=base + layout.frequency_penalties_offset, count=max_b, dtype=f32
        )
        self._penalty_reset_mask: np.ndarray | None = bridge.array(
            offset=base + layout.penalty_reset_mask_offset, count=max_b, dtype=u8
        )
        self._logit_mask_row_flags: np.ndarray | None = bridge.array(
            offset=base + layout.logit_mask_row_flags_offset, count=max_b, dtype=u8
        )
        self._logit_mask_bits: np.ndarray | None = bridge.array(
            offset=base + layout.logit_mask_bits_offset,
            count=max_b * LOGIT_MASK_WORDS,
            dtype=u32,
        ).reshape(max_b, LOGIT_MASK_WORDS)

    def _release(self) -> None:
        """Drop exported mmap buffer views before `mmap.close()`."""
        self._token_ids = None
        self._positions = None
        self._req_slot_ids = None
        self._replay_mask = None
        self._engram_prev_window = None
        self._narrow_keep_indices = None
        self._sample_row_indices = None
        self._seq_lens = None
        self._query_start_loc = None
        self._global_kv_page_table = None
        self._swa_page_table = None
        self._compressor_slot_ids = None
        self._temperatures = None
        self._top_p = None
        self._top_k = None
        self._rng_seeds = None
        self._presence_penalties = None
        self._frequency_penalties = None
        self._penalty_reset_mask = None
        self._logit_mask_row_flags = None
        self._logit_mask_bits = None

    def header(self) -> StepHeader:
        # C11 Acquire load paired with the Rust master's Release store in `StepPlanSlotMut::publish`.
        step_id = self.bridge.load_u64(self.base)
        fields = _STEP_HEADER_STRUCT.unpack_from(self.bridge._mapping, self.base + 8)
        if self.bridge.load_u64(self.base) != step_id:
            raise RuntimeError("StepHeader slot was overwritten while being acquired")
        return StepHeader(
            step_id=step_id,
            opcode=fields[0],
            num_seqs=fields[1],
            num_encoder_tokens=fields[2],
            encoder_graph_bucket=fields[3],
            num_decoder_rows=fields[4],
            decoder_graph_bucket=fields[5],
            num_sample_rows=fields[6],
            is_dspark_verify=fields[7],
            flags=fields[8],
        )

    def token_ids(self, count: int) -> np.ndarray:
        assert self._token_ids is not None
        return self._token_ids[:count]

    def positions(self, count: int) -> np.ndarray:
        assert self._positions is not None
        return self._positions[:count]

    def req_slot_ids(self, count: int) -> np.ndarray:
        assert self._req_slot_ids is not None
        return self._req_slot_ids[:count]

    def replay_mask(self, count: int) -> np.ndarray:
        assert self._replay_mask is not None
        return self._replay_mask[:count]

    def engram_prev_window(self, num_seqs: int) -> np.ndarray:
        assert self._engram_prev_window is not None
        return self._engram_prev_window[:num_seqs]

    def narrow_keep_indices(self, count: int) -> np.ndarray:
        assert self._narrow_keep_indices is not None
        return self._narrow_keep_indices[:count]

    def sample_row_indices(self, count: int) -> np.ndarray:
        assert self._sample_row_indices is not None
        return self._sample_row_indices[:count]

    def seq_lens(self, count: int) -> np.ndarray:
        assert self._seq_lens is not None
        return self._seq_lens[:count]

    def query_start_loc(self, count: int) -> np.ndarray:
        assert self._query_start_loc is not None
        return self._query_start_loc[:count]

    def global_kv_page_table(self, num_seqs: int) -> np.ndarray:
        assert self._global_kv_page_table is not None
        return self._global_kv_page_table[:num_seqs]

    def swa_page_table(self, num_seqs: int) -> np.ndarray:
        assert self._swa_page_table is not None
        return self._swa_page_table[:num_seqs]

    def compressor_slot_ids(self, num_seqs: int) -> np.ndarray:
        assert self._compressor_slot_ids is not None
        return self._compressor_slot_ids[:num_seqs]

    def temperatures(self, num_seqs: int) -> np.ndarray:
        assert self._temperatures is not None
        return self._temperatures[:num_seqs]

    def top_p(self, num_seqs: int) -> np.ndarray:
        assert self._top_p is not None
        return self._top_p[:num_seqs]

    def top_k(self, num_seqs: int) -> np.ndarray:
        assert self._top_k is not None
        return self._top_k[:num_seqs]

    def rng_seeds(self, num_seqs: int) -> np.ndarray:
        assert self._rng_seeds is not None
        return self._rng_seeds[:num_seqs]

    def presence_penalties(self, num_seqs: int) -> np.ndarray:
        assert self._presence_penalties is not None
        return self._presence_penalties[:num_seqs]

    def frequency_penalties(self, num_seqs: int) -> np.ndarray:
        assert self._frequency_penalties is not None
        return self._frequency_penalties[:num_seqs]

    def penalty_reset_mask(self, num_seqs: int) -> np.ndarray:
        assert self._penalty_reset_mask is not None
        return self._penalty_reset_mask[:num_seqs]

    def logit_mask_row_flags(self, num_seqs: int) -> np.ndarray:
        assert self._logit_mask_row_flags is not None
        return self._logit_mask_row_flags[:num_seqs]

    def logit_mask_bits(self, num_seqs: int) -> np.ndarray:
        assert self._logit_mask_bits is not None
        return self._logit_mask_bits[:num_seqs]

    def mm_manifest_path(self, length: int) -> str:
        if length < 0 or length > MM_MANIFEST_PATH_BYTES:
            raise ValueError(
                f"mm_manifest_path length {length} exceeds limit {MM_MANIFEST_PATH_BYTES}"
            )
        if length == 0:
            return ""
        start = self.base + self.layout.mm_manifest_path_offset
        return bytes(self.bridge._mapping[start : start + length]).decode("utf-8")


def _u32_ieee_bits(val: int) -> int:
    """Normalize a signed int32 or unsigned u32 IEEE-754 bit pattern into `0..=0xFFFF_FFFF`."""
    iv = int(val)
    if not (-0x8000_0000 <= iv <= 0xFFFF_FFFF):
        raise ValueError(f"IEEE-754 logprob bits out of 32-bit range: {iv}")
    return iv & 0xFFFF_FFFF


class StepResultView:
    def __init__(self, *, bridge: ShmBridge, base: int, max_seqs: int) -> None:
        self.bridge = bridge
        self.base = base
        self.max_seqs = max_seqs

    def write(
        self,
        *,
        step_id: int,
        gpu_exec_us: int,
        status_code: int,
        outputs: list[SeqResult],
    ) -> None:
        if len(outputs) > self.max_seqs:
            raise ValueError("too many sequence outputs for result slot")
        mapping = self.bridge._mapping
        _STEP_RESULT_HEADER_STRUCT.pack_into(
            mapping,
            self.base,
            0,
            gpu_exec_us,
            status_code,
            len(outputs),
            *_STEP_RESULT_HEADER_ZEROS,
        )
        offset = self.base + STEP_RESULT_HEADER_BYTES
        for output in outputs:
            acc_src = output.accepted_tokens
            if acc_src is None:
                a0 = output.accepted_token
                a1 = output.runner_up_token
                a2 = a3 = a4 = a5 = a6 = a7 = -1
                l0 = _u32_ieee_bits(output.accepted_logprob_bits)
                l1 = _u32_ieee_bits(output.runner_up_logprob_bits)
                l2 = l3 = l4 = l5 = l6 = l7 = 0
                num_accepted = 1
            else:
                num_accepted = len(acc_src)
                if not 1 <= num_accepted <= 8:
                    raise ValueError("accepted_tokens must contain 1..=8 token IDs")
                a0 = acc_src[0]
                a1 = acc_src[1] if num_accepted > 1 else -1
                a2 = acc_src[2] if num_accepted > 2 else -1
                a3 = acc_src[3] if num_accepted > 3 else -1
                a4 = acc_src[4] if num_accepted > 4 else -1
                a5 = acc_src[5] if num_accepted > 5 else -1
                a6 = acc_src[6] if num_accepted > 6 else -1
                a7 = acc_src[7] if num_accepted > 7 else -1
                lp_src = output.accepted_logprobs_bits
                if lp_src is None:
                    l0 = l1 = l2 = l3 = l4 = l5 = l6 = l7 = 0
                else:
                    n_lp = len(lp_src)
                    if n_lp > num_accepted:
                        raise ValueError("more accepted logprobs than accepted tokens")
                    l0 = _u32_ieee_bits(lp_src[0]) if n_lp > 0 else 0
                    l1 = _u32_ieee_bits(lp_src[1]) if n_lp > 1 else 0
                    l2 = _u32_ieee_bits(lp_src[2]) if n_lp > 2 else 0
                    l3 = _u32_ieee_bits(lp_src[3]) if n_lp > 3 else 0
                    l4 = _u32_ieee_bits(lp_src[4]) if n_lp > 4 else 0
                    l5 = _u32_ieee_bits(lp_src[5]) if n_lp > 5 else 0
                    l6 = _u32_ieee_bits(lp_src[6]) if n_lp > 6 else 0
                    l7 = _u32_ieee_bits(lp_src[7]) if n_lp > 7 else 0
            drafts_source = output.next_draft_tokens
            if not drafts_source:
                d0 = d1 = d2 = d3 = d4 = d5 = d6 = d7 = -1
            else:
                n_dr = len(drafts_source)
                if n_dr > 8:
                    raise ValueError("next_draft_tokens cannot exceed 8 entries")
                d0 = drafts_source[0]
                d1 = drafts_source[1] if n_dr > 1 else -1
                d2 = drafts_source[2] if n_dr > 2 else -1
                d3 = drafts_source[3] if n_dr > 3 else -1
                d4 = drafts_source[4] if n_dr > 4 else -1
                d5 = drafts_source[5] if n_dr > 5 else -1
                d6 = drafts_source[6] if n_dr > 6 else -1
                d7 = drafts_source[7] if n_dr > 7 else -1
            _SEQ_STEP_OUTPUT_STRUCT.pack_into(
                mapping,
                offset,
                output.req_slot,
                num_accepted,
                a0,
                a1,
                a2,
                a3,
                a4,
                a5,
                a6,
                a7,
                d0,
                d1,
                d2,
                d3,
                d4,
                d5,
                d6,
                d7,
                l0,
                l1,
                l2,
                l3,
                l4,
                l5,
                l6,
                l7,
            )
            offset += SEQ_STEP_OUTPUT_BYTES
        self.bridge.store_u64(self.base, step_id)
