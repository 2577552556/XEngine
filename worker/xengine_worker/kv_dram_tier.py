# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""NUMA-local Pinned Host DRAM KV cache arena and Copy-Engine transfer engine.

Executes `StepOpcode::KvTransfer` (`opcode = 4`) commands issued by the Rust master
to demote HBM LRU victims (`direction = 0`, D2H) into Exclusive Host DRAM and reload
DRAM-resident prefix blocks (`direction = 1`, H2D) into the 10% HBM Loading Area.

Supports both NVIDIA CUDA (`cuMemcpyBatchAsync` + `torch.cuda.Stream`) and Huawei
Ascend 910C CANN (`THNPUCachingHostAllocator` `aclrtMallocHost` pinned memory +
dedicated `torch.npu.Stream` ordered through `c10_npu` `TASK_QUEUE`), as well as
optional lossless (`lossless_zkv1`, `0 ULP` CRC32) and on-device symmetric per-row
INT8 (`int8`, `~1.99x` PCIe + Host DRAM compression) codecs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from xengine_worker.env_config import VALID_KV_DRAM_CODECS
from xengine_worker.kv_lossless_codec import (
    decode_lossless_kv_packet,
    encode_lossless_kv_packet,
)
from xengine_worker.kv_offload_policy import (
    INVARIANT_EXCEPTION_TYPES,
    BoundaryRecurrentOffloadStore,
    CopyEngineErrorContainment,
    DramKvChecksumError,
    DramKvTransferError,
    OffloadErrorEvent,
    OffloadHealthStatus,
    TransferBatchOutcome,
    compute_kv_page_checksum,
    verify_kv_page_checksum,
)
from xengine_worker.numa_pin import bind_memory_to_numa_node

if TYPE_CHECKING:
    from xengine_worker.cuda_driver import CudaDriverGuard

_LOG = logging.getLogger(__name__)

KV_TRANSFER_DIR_D2H: int = 0
KV_TRANSFER_DIR_H2D: int = 1


def _int8_row_dim(bytes_per_block: int) -> int:
    if bytes_per_block <= 0 or (bytes_per_block & 1) != 0:
        raise ValueError(
            f"codec='int8' requires even BF16 byte length per layer slice (got {bytes_per_block})"
        )
    elems = bytes_per_block // 2
    for d in (512, 128, 64, 32):
        if elems % d == 0:
            return d
    return elems


@dataclass(frozen=True)
class _LayerSliceSpec:
    """Flattened byte-view layout for one device KV cache layer buffer."""

    gpu_flat: torch.Tensor  # shape: [total_hbm_blocks, bytes_per_block], dtype=uint8
    dram_offset: int
    bytes_per_block: int
    int8_offset: int = 0
    int8_bytes: int = 0
    int8_dim: int = 0


class HostDramKvTier:
    """NUMA-pinned Host DRAM KV arena backed by a dedicated hardware Copy Engine stream.

    Strict fail-stop is enforced on the production `execute_transfers()` API (`contain_transfer_errors=False`
    by default): any D2H/H2D copy-engine failure, checksum mismatch, quarantined-slot access, or
    degraded-tier call quarantines affected DRAM slot(s), records a structured `OffloadErrorEvent`,
    and raises `DramKvTransferError` / `DramKvChecksumError` immediately so un-restored pages can
    never be read by attention or published to APC/L2.

    Full per-request retry/recompute across Rust Master <-> Worker SHM requires a future SHM
    wire-protocol extension (per-op status feedback in `StepResultSlot`), so fail-stop is enforced
    until that protocol exists. Callers that explicitly handle structured transfer failures may
    opt into `try_transfer(...) -> TransferBatchOutcome`.
    """

    def __init__(
        self,
        kv_raw_buffers: Sequence[torch.Tensor],
        *,
        total_hbm_blocks: int,
        num_dram_blocks: int,
        device: torch.device,
        numa_node: int = -1,
        enable_driver_batch_memcpy: bool = True,
        cuda_driver: CudaDriverGuard | None = None,
        codec: str = "none",
        contain_transfer_errors: bool = False,
        verify_checksums: bool = False,
        checksum_algorithm: str = "blake2b",
        recurrent_offload_slots: int = 0,
        enable_preemption_store: bool = False,
    ) -> None:
        if total_hbm_blocks <= 0:
            raise ValueError(f"total_hbm_blocks must be > 0 (got {total_hbm_blocks})")
        if num_dram_blocks <= 0:
            raise ValueError(f"num_dram_blocks must be > 0 (got {num_dram_blocks})")
        norm_codec = codec.strip().lower() or "none"
        if norm_codec not in VALID_KV_DRAM_CODECS:
            raise ValueError(
                f"Unsupported HostDramKvTier codec={codec!r}; expected one of {sorted(VALID_KV_DRAM_CODECS)}"
            )

        self.total_hbm_blocks: int = int(total_hbm_blocks)
        self.num_dram_blocks: int = int(num_dram_blocks)
        self.device: torch.device = device
        self.numa_node: int = int(numa_node)
        self.codec: str = norm_codec
        self._layers: list[_LayerSliceSpec] = []

        offset = 0
        int8_off = 0
        max_int8_slice = 0
        for idx, buf in enumerate(kv_raw_buffers):
            if buf.shape[0] % self.total_hbm_blocks != 0:
                raise ValueError(
                    f"KV buffer #{idx} dim0={buf.shape[0]} is not divisible by "
                    f"total_hbm_blocks={self.total_hbm_blocks}"
                )
            if not buf.is_contiguous():
                raise ValueError(
                    f"KV buffer #{idx} must be contiguous so HostDramKvTier aliases live GPU memory"
                )
            flat = buf.view(torch.uint8).view(self.total_hbm_blocks, -1)
            bpb = int(flat.shape[1])
            if self.codec == "int8":
                d_i8 = _int8_row_dim(bpb)
                rows_i8 = (bpb // 2) // d_i8
                i8_len = rows_i8 * (d_i8 + 2)
                max_int8_slice = max(max_int8_slice, i8_len)
            else:
                d_i8 = 0
                i8_len = 0
            self._layers.append(
                _LayerSliceSpec(
                    gpu_flat=flat,
                    dram_offset=offset,
                    bytes_per_block=bpb,
                    int8_offset=int8_off,
                    int8_bytes=i8_len,
                    int8_dim=d_i8,
                )
            )
            offset += bpb
            int8_off += i8_len

        self.bytes_per_block: int = offset
        self.arena_row_bytes: int = int8_off if self.codec == "int8" else offset
        self.total_dram_bytes: int = self.num_dram_blocks * self.arena_row_bytes

        is_cuda = device.type == "cuda" and torch.cuda.is_available()
        is_npu = device.type == "npu" and hasattr(torch, "npu") and torch.npu.is_available()
        pin = is_cuda or is_npu

        # On Ascend NPU, `pin_memory=True` allocates via `THNPUCachingHostAllocator`
        # (`aclrtMallocHost`) so `dram_arena.is_pinned()` is True and `.copy_(..., non_blocking=True)`
        # dispatches `aclrtMemcpyAsync` strictly ordered through `c10_npu`'s `TASK_QUEUE`.
        self.dram_arena: torch.Tensor = torch.empty(
            (self.num_dram_blocks, self.arena_row_bytes),
            dtype=torch.uint8,
            pin_memory=pin,
        )
        self.pinned: bool = bool(self.dram_arena.is_pinned()) if pin else False
        # Hardware invariant (Ascend `devmm` SVM): `pin_memory=True` sub-allocates inside
        # CANN's monolithic SVM VMA, where `mbind()` triggers `split_vma -> devmm_vm_open`
        # and poisons `svm_proc` (`aclrtMallocPhysical` error 507899). Rely on caller's
        # `pin_process_to_device_numa` CPU affinity first-touch on NPU instead of `mbind`.
        self.numa_bound: bool = (
            False
            if is_npu
            else bind_memory_to_numa_node(
                int(self.dram_arena.data_ptr()) if self.total_dram_bytes > 0 else 0,
                self.total_dram_bytes,
                self.numa_node,
            )
        )
        self._copy_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if is_cuda else None
        )
        self._npu_copy_stream: Any = torch.npu.Stream(device=device) if is_npu else None
        self._npu_compute_ready_ev: Any = torch.npu.Event() if is_npu else None
        self._npu_copy_done_ev: Any = torch.npu.Event() if is_npu else None

        self._cuda_driver: CudaDriverGuard | None = None
        self._compute_ready_event: int = 0
        self._copy_done_event: int = 0
        if enable_driver_batch_memcpy and (cuda_driver is not None or is_cuda):
            from xengine_worker.cuda_driver import load_cuda_driver

            driver = (
                cuda_driver if cuda_driver is not None else (load_cuda_driver() if is_cuda else None)
            )
            if driver is not None and driver.has_event_ops:
                ready_ev = driver.create_event()
                try:
                    done_ev = driver.create_event()
                except BaseException:
                    try:
                        driver.destroy_event(ready_ev)
                    except Exception as cleanup_exc:
                        _LOG.warning(
                            "HostDramKvTier partial-init destroy_event(%s) failed: %s",
                            ready_ev,
                            cleanup_exc,
                        )
                    raise
                self._cuda_driver = driver
                self._compute_ready_event = ready_ev
                self._copy_done_event = done_ev

        self._int8_dev_stage: torch.Tensor | None = (
            torch.empty((max(1, max_int8_slice),), dtype=torch.uint8, device=device)
            if self.codec == "int8" and max_int8_slice > 0
            else None
        )
        self._closed: bool = False
        self.contain_transfer_errors: bool = bool(contain_transfer_errors)
        self.verify_checksums: bool = bool(verify_checksums)
        self.checksum_algorithm: str = checksum_algorithm.strip().lower() or "blake2b"
        self.error_containment: CopyEngineErrorContainment = CopyEngineErrorContainment()
        self.recurrent_store: BoundaryRecurrentOffloadStore | None = (
            BoundaryRecurrentOffloadStore(
                max_slots=int(recurrent_offload_slots),
                enable_boundary_trigger=True,
                enable_preemption_trigger=bool(enable_preemption_store),
                checksum_algorithm=self.checksum_algorithm,
                containment=self.error_containment,
            )
            if int(recurrent_offload_slots) > 0
            else None
        )
        self._slot_checksums: list[str | None] = [None] * self.num_dram_blocks
        self.kv_checksum_verified_blocks: int = 0
        self.kv_checksum_mismatches: int = 0
        self.offload_ops: int = 0
        self.reload_ops: int = 0
        self.batch_memcpy_calls: int = 0
        self.batch_memcpy_segments: int = 0
        self.last_batch_mode: str = "torch_copy"
        self.raw_bytes_offloaded: int = 0
        self.compressed_bytes_offloaded: int = 0
        self.crc32_verified_blocks: int = 0
        self.gpu_rans_chunks_encoded: int = 0
        self.gpu_rans_chunks_decoded: int = 0
        self._compressed_packets: list[bytes | None] = (
            [None] * self.num_dram_blocks if self.codec == "lossless" else []
        )
        self._gpu_rans_slots: list[tuple[list[bytes], list[int], list[int]] | None] = (
            [None] * self.num_dram_blocks if self.codec == "rans_gpu" else []
        )
        self._rans_ext: object | None = None
        self._rans_gpu_slot_buf: torch.Tensor | None = None
        self._rans_gpu_chunk_buf: torch.Tensor | None = None
        self._rans_gpu_split_buf: torch.Tensor | None = None
        self._rans_gpu_lens: torch.Tensor | None = None
        self._rans_gpu_crc: torch.Tensor | None = None
        self._rans_cpu_lens: torch.Tensor | None = None
        self._rans_cpu_crc: torch.Tensor | None = None
        self._rans_gpu_err: torch.Tensor | None = None
        is_sm120_cuda = (
            is_cuda
            and not bool(getattr(getattr(torch, "version", None), "hip", None))
            and torch.cuda.get_device_capability(device) == (12, 0)
        )
        if self.codec == "rans_gpu" and is_sm120_cuda:
            from evokernels.sm120.kv_rans_codec import get_kv_rans_codec_extension

            ext = get_kv_rans_codec_extension()
            slot_stride = int(ext.kv_rans_slot_stride())
            n_layers = max(1, len(self._layers))
            self._rans_ext = ext
            self._rans_gpu_slot_buf = torch.empty(
                (n_layers, slot_stride), dtype=torch.uint8, device=device
            )
            self._rans_gpu_chunk_buf = torch.empty((74752,), dtype=torch.uint8, device=device)
            self._rans_gpu_split_buf = torch.empty((74752,), dtype=torch.uint8, device=device)
            self._rans_gpu_lens = torch.empty((n_layers,), dtype=torch.int32, device=device)
            self._rans_gpu_crc = torch.empty((n_layers,), dtype=torch.int32, device=device)
            self._rans_cpu_lens = torch.empty((n_layers,), dtype=torch.int32, pin_memory=True)
            self._rans_cpu_crc = torch.empty((n_layers,), dtype=torch.int32, pin_memory=True)
            self._rans_gpu_err = torch.zeros((1,), dtype=torch.int32, device=device)
        _LOG.info(
            "Initialized HostDramKvTier: blocks=%d, layers=%d, bytes_per_block=%d "
            "(arena=%.2f GiB), pinned=%s, npu_stream=%s, numa_node=%d, numa_bound=%s, "
            "driver_batch=%s, codec=%s",
            self.num_dram_blocks,
            len(self._layers),
            self.bytes_per_block,
            self.total_dram_bytes / (1024.0**3),
            self.pinned,
            self._npu_copy_stream is not None,
            self.numa_node,
            self.numa_bound,
            self._cuda_driver.batch_memcpy_version if self._cuda_driver is not None else 0,
            self.codec,
        )

    @property
    def compression_ratio(self) -> float:
        """Measured compression ratio across offloaded KV blocks (`1.0` when `codec='none'`)."""
        if self.compressed_bytes_offloaded <= 0:
            return 1.0
        return self.raw_bytes_offloaded / float(self.compressed_bytes_offloaded)

    @property
    def degraded(self) -> bool:
        return self.error_containment.degraded

    @property
    def quarantined_slots(self) -> frozenset[int]:
        return self.error_containment.quarantined_slots

    @property
    def offload_error_events(self) -> tuple[OffloadErrorEvent, ...]:
        return self.error_containment.events

    def drain_error_events(self) -> list[OffloadErrorEvent]:
        return self.error_containment.drain_events()

    def health_status(self) -> OffloadHealthStatus:
        return self.error_containment.status()

    def close(self) -> None:
        """Destroy pre-allocated driver events and drain async copy streams safely."""
        if self._closed:
            return
        self._closed = True
        driver = self._cuda_driver
        self._cuda_driver = None
        ready_ev = self._compute_ready_event
        done_ev = self._copy_done_event
        self._compute_ready_event = 0
        self._copy_done_event = 0
        if driver is not None:
            for ev in (ready_ev, done_ev):
                if ev:
                    try:
                        driver.destroy_event(ev)
                    except Exception as exc:
                        _LOG.warning("HostDramKvTier.destroy_event(%s) failed: %s", ev, exc)
        if self._npu_copy_stream is not None:
            try:
                self._npu_copy_stream.synchronize()
            except Exception as exc:
                _LOG.warning("HostDramKvTier._npu_copy_stream.synchronize() failed: %s", exc)
            self._npu_copy_stream = None
            self._npu_compute_ready_ev = None
            self._npu_copy_done_ev = None

    def _validate_ops(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
    ) -> list[tuple[int, int, int]]:
        ops: list[tuple[int, int, int]] = []
        for i in range(count):
            hbm_id = int(hbm_page_ids[i])
            dram_id = int(dram_slot_ids[i])
            direction = int(directions[i])
            if not (0 <= hbm_id < self.total_hbm_blocks):
                raise ValueError(
                    f"KvTransfer hbm_page_id={hbm_id} out of bounds [0, {self.total_hbm_blocks})"
                )
            if not (0 <= dram_id < self.num_dram_blocks):
                raise ValueError(
                    f"KvTransfer dram_slot_id={dram_id} out of bounds [0, {self.num_dram_blocks})"
                )
            if direction not in (KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_H2D):
                raise ValueError(f"Unknown KvTransfer direction={direction}")
            ops.append((hbm_id, dram_id, direction))
        return ops

    def _batch_direction_label(self, ops: Sequence[tuple[int, int, int]]) -> str:
        has_d2h = any(op[2] == KV_TRANSFER_DIR_D2H for op in ops)
        has_h2d = any(op[2] == KV_TRANSFER_DIR_H2D for op in ops)
        return "mixed" if (has_d2h and has_h2d) else ("d2h" if has_d2h else "h2d")

    def execute_transfers(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
    ) -> None:
        """Execute `count` D2H/H2D KV page transfers with strict atomic fail-stop semantics.

        Caller input/invariant violations (`ValueError`, `AssertionError`, etc.) always raise.
        Any backend copy-engine failure, checksum mismatch, quarantined-slot access, or call on a
        degraded tier quarantines affected DRAM slot(s), records a structured `OffloadErrorEvent`,
        and raises `DramKvTransferError` / `DramKvChecksumError` immediately so un-restored pages
        can never be read by attention or published to APC/L2.
        """
        if count <= 0 or not self._layers:
            return
        ops = self._validate_ops(hbm_page_ids, dram_slot_ids, directions, count)
        touched_slots = tuple(dict.fromkeys(op[1] for op in ops))
        dir_label = self._batch_direction_label(ops)

        if self.error_containment.degraded:
            self.error_containment.record_skipped_op(len(ops))
            event = self.error_containment.record_error(
                error_kind="tier_degraded",
                direction=dir_label,
                slot_ids=touched_slots,
                exc_or_message=(
                    f"HostDramKvTier is degraded after a prior copy-engine fault; "
                    f"refusing {dir_label} transfer on slots {touched_slots}"
                ),
                fatal=False,
                quarantine_slots=False,
            )
            raise DramKvTransferError(
                event.message,
                direction=dir_label,
                slot_ids=touched_slots,
                event=event,
            )

        quarantined_in_batch = tuple(
            dict.fromkeys(
                op[1] for op in ops if self.error_containment.is_slot_quarantined(op[1])
            )
        )
        if quarantined_in_batch:
            event = self.error_containment.record_error(
                error_kind="slot_quarantined",
                direction=dir_label,
                slot_ids=quarantined_in_batch,
                exc_or_message=(
                    f"Refusing {dir_label} transfer batch touching quarantined DRAM slot(s) "
                    f"{quarantined_in_batch}"
                ),
                fatal=False,
                quarantine_slots=False,
            )
            raise DramKvTransferError(
                event.message,
                direction=dir_label,
                slot_ids=quarantined_in_batch,
                event=event,
            )

        try:
            self._execute_validated_transfers(hbm_page_ids, dram_slot_ids, directions, count, ops)
        except (*INVARIANT_EXCEPTION_TYPES, DramKvTransferError):
            raise
        except Exception as exc:
            for sid in touched_slots:
                self._slot_checksums[sid] = None
            event = self.error_containment.record_error(
                error_kind="copy_engine_fatal",
                direction=dir_label,
                slot_ids=touched_slots,
                exc_or_message=exc,
                fatal=True,
                quarantine_slots=True,
            )
            _LOG.error(
                "HostDramKvTier fatal copy-engine error (%s) on slots %s: %s",
                type(exc).__name__,
                touched_slots,
                exc,
            )
            raise DramKvTransferError(
                f"HostDramKvTier {dir_label} transfer failed on slots {touched_slots}: {exc}",
                direction=dir_label,
                slot_ids=touched_slots,
                event=event,
            ) from exc

    def try_transfer(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
    ) -> TransferBatchOutcome:
        """Explicit opt-in non-raising transfer API returning `TransferBatchOutcome`.

        Unlike `execute_transfers()`, this method returns a structured `TransferBatchOutcome`
        on `DramKvTransferError` / `DramKvChecksumError` instead of raising, while still
        enforcing atomic batch abort on checksum failures and propagating invariant violations
        (`ValueError`, `AssertionError`, etc.).
        """
        if count <= 0 or not self._layers:
            return TransferBatchOutcome(
                succeeded=True,
                degraded=self.error_containment.degraded,
                skipped=False,
                ops_executed=0,
            )
        ops = self._validate_ops(hbm_page_ids, dram_slot_ids, directions, count)
        touched_slots = tuple(dict.fromkeys(op[1] for op in ops))
        if self.error_containment.degraded:
            self.error_containment.record_skipped_op(len(ops))
            return TransferBatchOutcome(
                succeeded=False,
                degraded=True,
                skipped=True,
                ops_executed=0,
                failed_slots=touched_slots,
                error_event=None,
            )
        try:
            self.execute_transfers(hbm_page_ids, dram_slot_ids, directions, count)
        except DramKvTransferError as exc:
            return TransferBatchOutcome(
                succeeded=False,
                degraded=self.error_containment.degraded,
                skipped=False,
                ops_executed=0,
                failed_slots=exc.slot_ids or touched_slots,
                error_event=exc.event,
            )
        return TransferBatchOutcome(
            succeeded=True,
            degraded=self.error_containment.degraded,
            skipped=False,
            ops_executed=len(ops),
        )

    def _execute_validated_transfers(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
        ops: list[tuple[int, int, int]],
    ) -> None:
        if self.codec == "int8":
            self._verify_h2d_checksums_atomic(ops)
            self._execute_int8_transfers(hbm_page_ids, dram_slot_ids, directions, count)
            if self.verify_checksums and any(op[2] == KV_TRANSFER_DIR_D2H for op in ops):
                if self._copy_stream is not None:
                    self._copy_stream.synchronize()
                elif self._npu_copy_stream is not None:
                    self._npu_copy_stream.synchronize()
                self._record_d2h_checksums(ops)
            return
        if self.codec != "none":
            self._execute_codec_transfers(hbm_page_ids, dram_slot_ids, directions, count)
            return
        # Verify ALL H2D checksums atomically BEFORE scheduling any copy in the batch.
        self._verify_h2d_checksums_atomic(ops)
        if self._copy_stream is not None and self._cuda_driver is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            self._dispatch_driver_batch(
                hbm_page_ids,
                dram_slot_ids,
                directions,
                count,
                compute_stream_ptr=int(compute_stream.cuda_stream),
                copy_stream_ptr=int(self._copy_stream.cuda_stream),
            )
            if self.verify_checksums and any(op[2] == KV_TRANSFER_DIR_D2H for op in ops):
                self._copy_stream.synchronize()
                self._record_d2h_checksums(ops)
            return
        if self._npu_copy_stream is not None:
            compute_stream = torch.npu.current_stream(self.device)
            self._npu_compute_ready_ev.record(compute_stream)
            self._npu_copy_stream.wait_event(self._npu_compute_ready_ev)
            with torch.npu.stream(self._npu_copy_stream):
                self._dispatch_validated_copies(ops, non_blocking=True)
            self._npu_copy_done_ev.record(self._npu_copy_stream)
            compute_stream.wait_event(self._npu_copy_done_ev)
            if self.verify_checksums and any(op[2] == KV_TRANSFER_DIR_D2H for op in ops):
                self._npu_copy_stream.synchronize()
                self._record_d2h_checksums(ops)
            self.batch_memcpy_calls += 1
            self.batch_memcpy_segments += len(ops) * len(self._layers)
            self.last_batch_mode = "npu_pinned_async"
            return
        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(compute_stream)
            with torch.cuda.stream(self._copy_stream):
                self._dispatch_validated_copies(ops, non_blocking=True)
            compute_stream.wait_stream(self._copy_stream)
            if self.verify_checksums and any(op[2] == KV_TRANSFER_DIR_D2H for op in ops):
                self._copy_stream.synchronize()
                self._record_d2h_checksums(ops)
        else:
            self._dispatch_validated_copies(ops, non_blocking=False)
            if self.verify_checksums:
                self._record_d2h_checksums(ops)

    def _dispatch_driver_batch(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
        *,
        compute_stream_ptr: int,
        copy_stream_ptr: int,
    ) -> None:
        driver = self._cuda_driver
        assert driver is not None
        ops = self._validate_ops(hbm_page_ids, dram_slot_ids, directions, count)
        dram_base = int(self.dram_arena.data_ptr())
        dsts: list[int] = []
        srcs: list[int] = []
        sizes: list[int] = []
        d2h_ops = 0
        h2d_ops = 0

        for hbm_id, dram_id, direction in ops:
            dram_row_ptr = dram_base + dram_id * self.arena_row_bytes
            if direction == KV_TRANSFER_DIR_D2H:
                for layer in self._layers:
                    bpb = layer.bytes_per_block
                    dsts.append(dram_row_ptr + layer.dram_offset)
                    srcs.append(int(layer.gpu_flat.data_ptr()) + hbm_id * bpb)
                    sizes.append(bpb)
                d2h_ops += 1
            else:
                for layer in self._layers:
                    bpb = layer.bytes_per_block
                    dsts.append(int(layer.gpu_flat.data_ptr()) + hbm_id * bpb)
                    srcs.append(dram_row_ptr + layer.dram_offset)
                    sizes.append(bpb)
                h2d_ops += 1

        driver.record_event(self._compute_ready_event, compute_stream_ptr)
        driver.stream_wait_event(copy_stream_ptr, self._compute_ready_event)
        mode = driver.memcpy_batch_async(dsts, srcs, sizes, copy_stream_ptr)
        driver.record_event(self._copy_done_event, copy_stream_ptr)
        driver.stream_wait_event(compute_stream_ptr, self._copy_done_event)

        self.offload_ops += d2h_ops
        self.reload_ops += h2d_ops
        self.batch_memcpy_calls += 1
        self.batch_memcpy_segments += len(dsts)
        self.last_batch_mode = mode

    def _verify_h2d_checksums_atomic(
        self,
        ops: list[tuple[int, int, int]],
    ) -> None:
        """Atomically verify every H2D page checksum before writing any page to HBM.

        If any page in the batch fails verification, every failed DRAM slot is quarantined,
        an `OffloadErrorEvent` is recorded, and `DramKvChecksumError` is raised before any
        copy is scheduled so neither failed nor partial sibling pages are silently returned.
        """
        if not self.verify_checksums:
            return
        failed: list[tuple[int, int]] = []
        verified_count = 0
        for hbm_id, dram_id, direction in ops:
            if direction != KV_TRANSFER_DIR_H2D:
                continue
            expected = self._slot_checksums[dram_id]
            if expected is None:
                continue
            dram_row = self.dram_arena[dram_id]
            if not verify_kv_page_checksum(
                dram_row.numpy(),
                expected,
                algorithm=self.checksum_algorithm,
            ):
                self._slot_checksums[dram_id] = None
                self.kv_checksum_mismatches += 1
                failed.append((hbm_id, dram_id))
            else:
                verified_count += 1
        if failed:
            failed_slots = tuple(dict.fromkeys(dram_id for _hbm_id, dram_id in failed))
            failed_hbm = tuple(hbm_id for hbm_id, _dram_id in failed)
            event = self.error_containment.record_error(
                error_kind="checksum_mismatch",
                direction="h2d",
                slot_ids=failed_slots,
                exc_or_message=(
                    f"KV page checksum mismatch on DRAM slot(s) {failed_slots} "
                    f"before H2D reload into HBM block(s) {failed_hbm}; aborting restore batch"
                ),
                fatal=False,
                quarantine_slots=True,
            )
            raise DramKvChecksumError(
                event.message,
                direction="h2d",
                slot_ids=failed_slots,
                event=event,
            )
        self.kv_checksum_verified_blocks += verified_count

    def _record_d2h_checksums(self, ops: list[tuple[int, int, int]]) -> None:
        for _hbm_id, dram_id, direction in ops:
            if direction == KV_TRANSFER_DIR_D2H:
                self._slot_checksums[dram_id] = compute_kv_page_checksum(
                    self.dram_arena[dram_id].numpy(),
                    algorithm=self.checksum_algorithm,
                )

    def _dispatch_validated_copies(
        self,
        ops: list[tuple[int, int, int]],
        *,
        non_blocking: bool,
    ) -> None:
        for hbm_id, dram_id, direction in ops:
            dram_row = self.dram_arena[dram_id]
            if direction == KV_TRANSFER_DIR_D2H:
                for layer in self._layers:
                    dst = dram_row[layer.dram_offset : layer.dram_offset + layer.bytes_per_block]
                    dst.copy_(layer.gpu_flat[hbm_id], non_blocking=non_blocking)
                self.offload_ops += 1
            else:
                for layer in self._layers:
                    src = dram_row[layer.dram_offset : layer.dram_offset + layer.bytes_per_block]
                    layer.gpu_flat[hbm_id].copy_(src, non_blocking=non_blocking)
                self.reload_ops += 1

    def _execute_int8_transfers(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
    ) -> None:
        """On-device symmetric per-row INT8 + BF16-scale KV compression (`~1.99x` saving)."""
        ops = self._validate_ops(hbm_page_ids, dram_slot_ids, directions, count)
        assert self._int8_dev_stage is not None
        stage_buf = self._int8_dev_stage

        if self._npu_copy_stream is not None:
            compute_stream = torch.npu.current_stream(self.device)
            self._npu_compute_ready_ev.record(compute_stream)
            self._npu_copy_stream.wait_event(self._npu_compute_ready_ev)
            with torch.npu.stream(self._npu_copy_stream):
                self._run_int8_ops(ops, stage_buf, non_blocking=True)
            self._npu_copy_done_ev.record(self._npu_copy_stream)
            compute_stream.wait_event(self._npu_copy_done_ev)
            return

        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(compute_stream)
            with torch.cuda.stream(self._copy_stream):
                self._run_int8_ops(ops, stage_buf, non_blocking=True)
            compute_stream.wait_stream(self._copy_stream)
            return

        self._run_int8_ops(ops, stage_buf, non_blocking=False)

    def _run_int8_ops(
        self,
        ops: list[tuple[int, int, int]],
        stage_buf: torch.Tensor,
        *,
        non_blocking: bool,
    ) -> None:
        for hbm_id, dram_id, direction in ops:
            dram_row = self.dram_arena[dram_id]
            if direction == KV_TRANSFER_DIR_D2H:
                for layer in self._layers:
                    d_i8 = layer.int8_dim
                    i8_len = layer.int8_bytes
                    src_bf16 = layer.gpu_flat[hbm_id].view(torch.bfloat16).view(-1, d_i8)
                    rows = int(src_bf16.shape[0])
                    src_f = src_bf16.float()
                    sc_f = src_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * (1.0 / 127.0)
                    q_u8 = torch.round(src_f / sc_f).clamp(-127.0, 127.0).to(torch.int8).view(torch.uint8)
                    sc_u8 = sc_f.to(torch.bfloat16).view(torch.uint8)
                    dev_slice = stage_buf[:i8_len].view(rows, d_i8 + 2)
                    dev_slice[:, :d_i8].copy_(q_u8)
                    dev_slice[:, d_i8:].copy_(sc_u8)
                    dram_row[layer.int8_offset : layer.int8_offset + i8_len].copy_(
                        stage_buf[:i8_len], non_blocking=non_blocking
                    )
                self.raw_bytes_offloaded += self.bytes_per_block
                self.compressed_bytes_offloaded += self.arena_row_bytes
                self.offload_ops += 1
            else:
                for layer in self._layers:
                    d_i8 = layer.int8_dim
                    i8_len = layer.int8_bytes
                    rows = (layer.bytes_per_block // 2) // d_i8
                    stage_buf[:i8_len].copy_(
                        dram_row[layer.int8_offset : layer.int8_offset + i8_len],
                        non_blocking=non_blocking,
                    )
                    dev_slice = stage_buf[:i8_len].view(rows, d_i8 + 2)
                    q_f = dev_slice[:, :d_i8].view(torch.int8).float()
                    sc_f = dev_slice[:, d_i8:].contiguous().view(torch.bfloat16).float()
                    rec_u8 = (q_f * sc_f).to(torch.bfloat16).view(torch.uint8).reshape(-1)
                    layer.gpu_flat[hbm_id].copy_(rec_u8)
                self.reload_ops += 1
        self.last_batch_mode = "int8_symm"

    def _execute_codec_transfers(
        self,
        hbm_page_ids: np.ndarray,
        dram_slot_ids: np.ndarray,
        directions: np.ndarray,
        count: int,
    ) -> None:
        """Execute lossless CRC32-authenticated multi-plane KV transfers (`rans_gpu` or `lossless`)."""
        ops = self._validate_ops(hbm_page_ids, dram_slot_ids, directions, count)
        use_gpu_rans = (
            self.codec == "rans_gpu"
            and self._rans_ext is not None
            and self._copy_stream is not None
        )
        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(compute_stream)
        elif self._npu_copy_stream is not None:
            compute_stream = torch.npu.current_stream(self.device)
            self._npu_compute_ready_ev.record(compute_stream)
            self._npu_copy_stream.wait_event(self._npu_compute_ready_ev)

        for hbm_id, dram_id, direction in ops:
            if use_gpu_rans and all(layer.bytes_per_block <= 74752 for layer in self._layers):
                self._dispatch_single_gpu_rans(hbm_id, dram_id, direction)
            else:
                self._dispatch_single_host_lossless(hbm_id, dram_id, direction)

        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            compute_stream.wait_stream(self._copy_stream)
        elif self._npu_copy_stream is not None:
            compute_stream = torch.npu.current_stream(self.device)
            self._npu_copy_done_ev.record(self._npu_copy_stream)
            compute_stream.wait_event(self._npu_copy_done_ev)

    def _dispatch_single_gpu_rans(self, hbm_id: int, dram_id: int, direction: int) -> None:
        assert self._rans_ext is not None and self._copy_stream is not None
        assert self._rans_gpu_slot_buf is not None and self._rans_gpu_chunk_buf is not None
        assert self._rans_gpu_split_buf is not None and self._rans_gpu_lens is not None
        assert self._rans_gpu_crc is not None and self._rans_gpu_err is not None
        assert self._rans_cpu_lens is not None and self._rans_cpu_crc is not None
        ext: Any = self._rans_ext
        stream_ptr = int(self._copy_stream.cuda_stream)
        n_layers = len(self._layers)

        with torch.cuda.stream(self._copy_stream):
            if direction == KV_TRANSFER_DIR_D2H:
                # Enqueue all layers' split + rANS encode on `_copy_stream` before a single
                # stream synchronization and metadata readback (60x fewer sync stalls).
                for li, layer in enumerate(self._layers):
                    bpb = layer.bytes_per_block
                    src_gpu = layer.gpu_flat[hbm_id]
                    if bpb in (37376, 74752):
                        rows = bpb // 584
                        split_view = self._rans_gpu_split_buf[:bpb]
                        ext.launch_kv_page_split(split_view, src_gpu, rows, 584, 1, 0, stream_ptr)
                        enc_in = split_view
                    elif bpb in (36864, 73728):
                        rows = bpb // 576
                        split_view = self._rans_gpu_split_buf[:bpb]
                        ext.launch_kv_page_split(split_view, src_gpu, rows, 576, 1, 0, stream_ptr)
                        enc_in = split_view
                    else:
                        enc_in = src_gpu
                    ext.launch_kv_rans32_encode(
                        enc_in,
                        bpb,
                        self._rans_gpu_slot_buf[li],
                        self._rans_gpu_lens[li : li + 1],
                        self._rans_gpu_crc[li : li + 1],
                        1,
                        stream_ptr,
                    )
                self._rans_cpu_lens[:n_layers].copy_(
                    self._rans_gpu_lens[:n_layers], non_blocking=True
                )
                self._rans_cpu_crc[:n_layers].copy_(
                    self._rans_gpu_crc[:n_layers], non_blocking=True
                )
                self._copy_stream.synchronize()

                # Bit 31 (`0x8000_0000`) is `RAW_FLAG` for incompressible chunks; preserve the
                # tagged int32 word for decode while masking to get actual payload byte lengths.
                lens_words = [int(v) for v in self._rans_cpu_lens[:n_layers].tolist()]
                payload_lens = [w & 0x7FFF_FFFF for w in lens_words]
                crc_list = [int(v) for v in self._rans_cpu_crc[:n_layers].tolist()]
                total_comp = sum(payload_lens)
                # Copy compressed payloads D2H asynchronously into pinned arena slices, then one sync.
                arena_row = self.dram_arena[dram_id]
                offsets: list[tuple[int, int]] = []
                blobs: list[bytes] = []
                if total_comp <= int(arena_row.numel()):
                    cursor = 0
                    for li, plen in enumerate(payload_lens):
                        arena_row[cursor : cursor + plen].copy_(
                            self._rans_gpu_slot_buf[li, :plen], non_blocking=True
                        )
                        offsets.append((cursor, cursor + plen))
                        cursor += plen
                    self._copy_stream.synchronize()
                    raw_np = arena_row[:total_comp].numpy()
                    for lo, hi in offsets:
                        blobs.append(raw_np[lo:hi].tobytes())
                else:
                    for li, plen in enumerate(payload_lens):
                        host_slice = arena_row[:plen]
                        host_slice.copy_(self._rans_gpu_slot_buf[li, :plen], non_blocking=False)
                        blobs.append(bytes(host_slice.numpy().tobytes()))
                self.gpu_rans_chunks_encoded += n_layers
                self._gpu_rans_slots[dram_id] = (blobs, lens_words, crc_list)
                self.raw_bytes_offloaded += self.bytes_per_block
                self.compressed_bytes_offloaded += total_comp
                self.offload_ops += 1
                self.last_batch_mode = "rans_gpu"
            else:
                slot_entry = self._gpu_rans_slots[dram_id]
                if slot_entry is None:
                    raise ValueError(f"DRAM slot {dram_id} has no encoded rANS payload")
                blobs, lens_words, crc_list = slot_entry
                payload_lens = [w & 0x7FFF_FFFF for w in lens_words]
                self._rans_gpu_err.zero_()
                for li, (blob, raw_word, plen, crc_val) in enumerate(
                    zip(blobs, lens_words, payload_lens, crc_list, strict=True)
                ):
                    if len(blob) != plen:
                        raise ValueError("Corrupted rANS slot payload length")
                    self._rans_cpu_lens[li] = raw_word
                    self._rans_cpu_crc[li] = crc_val
                self._rans_gpu_lens[:n_layers].copy_(
                    self._rans_cpu_lens[:n_layers], non_blocking=True
                )
                self._rans_gpu_crc[:n_layers].copy_(
                    self._rans_cpu_crc[:n_layers], non_blocking=True
                )
                arena_row = self.dram_arena[dram_id]
                total_comp = sum(payload_lens)
                if total_comp <= int(arena_row.numel()):
                    packed = b"".join(blobs)
                    arena_row[:total_comp].copy_(
                        torch.frombuffer(bytearray(packed), dtype=torch.uint8)
                    )
                    cursor = 0
                    for li, plen in enumerate(payload_lens):
                        self._rans_gpu_slot_buf[li, :plen].copy_(
                            arena_row[cursor : cursor + plen], non_blocking=True
                        )
                        cursor += plen
                else:
                    for li, (blob, plen) in enumerate(zip(blobs, payload_lens, strict=True)):
                        host_slice = arena_row[:plen]
                        host_slice.copy_(torch.frombuffer(bytearray(blob), dtype=torch.uint8))
                        self._rans_gpu_slot_buf[li, :plen].copy_(host_slice, non_blocking=False)

                for li, layer in enumerate(self._layers):
                    bpb = layer.bytes_per_block
                    if bpb in (37376, 74752):
                        rows, stride = bpb // 584, 584
                        dec_out = self._rans_gpu_split_buf[:bpb]
                    elif bpb in (36864, 73728):
                        rows, stride = bpb // 576, 576
                        dec_out = self._rans_gpu_split_buf[:bpb]
                    else:
                        rows, stride = 0, 0
                        dec_out = layer.gpu_flat[hbm_id]
                    ext.launch_kv_rans32_decode(
                        self._rans_gpu_slot_buf[li],
                        self._rans_gpu_lens[li : li + 1],
                        self._rans_gpu_crc[li : li + 1],
                        dec_out,
                        bpb,
                        1,
                        self._rans_gpu_err,
                        stream_ptr,
                    )
                    if stride in (576, 584):
                        ext.launch_kv_page_split(
                            layer.gpu_flat[hbm_id], dec_out, rows, stride, 1, 1, stream_ptr
                        )
                    self.gpu_rans_chunks_decoded += 1
                self._copy_stream.synchronize()
                err_code = int(self._rans_gpu_err[0].item())
                if err_code != 0:
                    self._gpu_rans_slots[dram_id] = None
                    self.kv_checksum_mismatches += 1
                    event = self.error_containment.record_error(
                        error_kind="checksum_mismatch",
                        direction="h2d",
                        slot_ids=(dram_id,),
                        exc_or_message=(
                            f"GPU rANS KV decode failed CRC32/bounds verification "
                            f"on DRAM slot {dram_id} (err_flag={err_code})"
                        ),
                        fatal=False,
                        quarantine_slots=True,
                    )
                    raise DramKvChecksumError(
                        event.message,
                        direction="h2d",
                        slot_ids=(dram_id,),
                        event=event,
                    )
                self.crc32_verified_blocks += 1
                self.reload_ops += 1
                self.last_batch_mode = "rans_gpu"

    def _dispatch_single_host_lossless(self, hbm_id: int, dram_id: int, direction: int) -> None:
        dram_row = self.dram_arena[dram_id]
        if direction == KV_TRANSFER_DIR_D2H:
            if self._npu_copy_stream is not None:
                with torch.npu.stream(self._npu_copy_stream):
                    for layer in self._layers:
                        dst = dram_row[
                            layer.dram_offset : layer.dram_offset + layer.bytes_per_block
                        ]
                        dst.copy_(layer.gpu_flat[hbm_id], non_blocking=True)
                self._npu_copy_stream.synchronize()
            else:
                for layer in self._layers:
                    dst = dram_row[layer.dram_offset : layer.dram_offset + layer.bytes_per_block]
                    dst.copy_(layer.gpu_flat[hbm_id], non_blocking=False)
            raw_bytes = bytes(dram_row.numpy().tobytes())
            row_stride = (
                584
                if self.bytes_per_block == 128 * 584
                else (576 if self.bytes_per_block == 128 * 576 else 0)
            )
            pkt, stats = encode_lossless_kv_packet(
                raw_bytes, rows=128 if row_stride else 0, row_stride=row_stride
            )
            self._compressed_packets[dram_id] = pkt
            self.raw_bytes_offloaded += stats.raw_bytes
            self.compressed_bytes_offloaded += stats.compressed_bytes
            self.offload_ops += 1
            self.last_batch_mode = "lossless_zkv1"
        else:
            pkt_opt = self._compressed_packets[dram_id]
            if pkt_opt is None:
                raise ValueError(f"DRAM slot {dram_id} has no lossless packet stored")
            row_stride = (
                584
                if self.bytes_per_block == 128 * 584
                else (576 if self.bytes_per_block == 128 * 576 else 0)
            )
            try:
                restored = decode_lossless_kv_packet(
                    pkt_opt, rows=128 if row_stride else 0, row_stride=row_stride
                )
            except ValueError as exc:
                self._compressed_packets[dram_id] = None
                self.kv_checksum_mismatches += 1
                event = self.error_containment.record_error(
                    error_kind="checksum_mismatch",
                    direction="h2d",
                    slot_ids=(dram_id,),
                    exc_or_message=f"Lossless KV CRC32 verification failed on DRAM slot {dram_id}: {exc}",
                    fatal=False,
                    quarantine_slots=True,
                )
                raise DramKvChecksumError(
                    event.message,
                    direction="h2d",
                    slot_ids=(dram_id,),
                    event=event,
                ) from exc
            if len(restored) != self.bytes_per_block:
                raise ValueError("Restored KV block byte length mismatch")
            dram_row.copy_(torch.frombuffer(bytearray(restored), dtype=torch.uint8))
            if self._npu_copy_stream is not None:
                with torch.npu.stream(self._npu_copy_stream):
                    for layer in self._layers:
                        src = dram_row[
                            layer.dram_offset : layer.dram_offset + layer.bytes_per_block
                        ]
                        layer.gpu_flat[hbm_id].copy_(src, non_blocking=True)
                self._npu_copy_stream.synchronize()
            else:
                for layer in self._layers:
                    src = dram_row[layer.dram_offset : layer.dram_offset + layer.bytes_per_block]
                    layer.gpu_flat[hbm_id].copy_(src, non_blocking=False)
            self.crc32_verified_blocks += 1
            self.reload_ops += 1
            self.last_batch_mode = "lossless_zkv1"
