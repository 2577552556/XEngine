# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""HCCL AIV collectives for Ascend 910C (`torch_npu` + `NPUGraph`-capturable).

Follows the verified Ascend 910C playbook:
- `HCCL_OP_EXPANSION_MODE=AIV` keeps collective execution on AIV cores and allows
  `dist.all_reduce` / `dist.all_gather` inside `torch.npu.NPUGraph` capture.
- Zero `.item()`, `.cpu()`, `.tolist()`, or `dist.barrier()` on per-step hot paths.
- `world_size == 1` executes pure local copies/top-2 with zero collective overhead.
"""

from __future__ import annotations

from contextlib import suppress
import ctypes
import os
from typing import Any

import torch
import torch.distributed as dist

from xengine_worker.ascend_config import apply_hccl_op_expansion_mode_env

_P2P_SYM_SLOT_BYTES = 8 * 1024 * 1024
_P2P_SYM_TOTAL_BYTES = 8192 + 4 * _P2P_SYM_SLOT_BYTES
_P2P_MC_SYM_SLOT_BYTES = 32 * 1024 * 1024
_P2P_MC_SYM_TOTAL_BYTES = 32768 + 4 * _P2P_MC_SYM_SLOT_BYTES
# Small messages (<=64 KB/rank) run on world_size cores with minimum dispatch overhead;
# larger messages (>64 KB/rank, up to 16 MB total/slot) run on 32-core multi-core HCCS P2P
# (4 cores/peer on TP=8, 8 cores/peer on TP=4), beating HCCL AIV up through prefill mc=128.
_P2P_SMALL_AG_CHUNK_BYTES = 64 * 1024
_P2P_SMALL_RS_SLICE_ELEMS = 32768
_P2P_MAX_AG_CHUNK_BYTES = 256 * 1024
_P2P_MAX_RS_SLICE_ELEMS = 131072


class AscendHcclCollectives:
    """NPUGraph-safe HCCL collective wrapper for Ascend 910C TP/EP ranks."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        hccl_group: dist.ProcessGroup | None = None,
        hccl_op_expansion_mode: str = "AIV",
        max_top2_rows: int = 512,
        enable_mc_p2p: bool = False,
        p2p_bootstrap: Any | None = None,
        max_p2p_ar_total_bytes: int | None = None,
        max_mc_ag_chunk_bytes: int | None = None,
        max_mc_rs_chunk_bytes: int | None = None,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.device = device
        self.hccl_group = hccl_group
        self.hccl_op_expansion_mode = hccl_op_expansion_mode
        self._enable_mc_p2p = bool(enable_mc_p2p)
        self._p2p_bootstrap = p2p_bootstrap
        self._max_p2p_ar_total_bytes = (
            int(max_p2p_ar_total_bytes) if max_p2p_ar_total_bytes is not None else None
        )
        self._max_mc_ag_chunk_bytes = (
            int(max_mc_ag_chunk_bytes) if max_mc_ag_chunk_bytes is not None else None
        )
        self._max_mc_rs_chunk_bytes = (
            int(max_mc_rs_chunk_bytes) if max_mc_rs_chunk_bytes is not None else None
        )
        if self.world_size > 1:
            apply_hccl_op_expansion_mode_env(hccl_op_expansion_mode)
            os.environ.setdefault("HCCL_BUFFSIZE", "128")

        # Static NPUGraph-safe staging buffers for distributed Top-2 greedy argmax.
        self._max_top2_rows = int(max_top2_rows)
        self._ag_vals_buf = torch.empty(
            (self.world_size, self._max_top2_rows, 2),
            dtype=torch.float32,
            device=self.device,
        )
        self._ag_ids_buf = torch.empty(
            (self.world_size, self._max_top2_rows, 2),
            dtype=torch.int64,
            device=self.device,
        )
        self._ag_vals_list: list[torch.Tensor] = [
            self._ag_vals_buf[r] for r in range(self.world_size)
        ]
        self._ag_ids_list: list[torch.Tensor] = [
            self._ag_ids_buf[r] for r in range(self.world_size)
        ]
        # 32B-aligned static staging buffers for small HCCS P2P all_gather ops
        # (top1_argmax, top2_argmax, and small unaligned all_gather_i32).
        max_top2_pad = (self._max_top2_rows + 3) & ~3
        self._top2_local_pad = torch.zeros((max_top2_pad, 4), dtype=torch.int32, device=self.device)
        self._top2_all_pad = torch.empty(
            (self.world_size * max_top2_pad * 4,), dtype=torch.int32, device=self.device
        )
        self._top1_local_pad = torch.zeros((max_top2_pad, 2), dtype=torch.int32, device=self.device)
        self._top1_all_pad = torch.empty(
            (self.world_size * max_top2_pad * 2,), dtype=torch.int32, device=self.device
        )
        self._small_i32_max = 1024
        self._small_i32_local = torch.zeros(
            (self._small_i32_max,), dtype=torch.int32, device=self.device
        )
        self._small_i32_all = torch.empty(
            (self.world_size * self._small_i32_max,), dtype=torch.int32, device=self.device
        )

        # Optional direct HCCS P2P symmetric memory (3.5x faster than HCCL on Atlas A3!)
        self._p2p_ext: Any | None = None
        self._p2p_peer_ptrs: torch.Tensor | None = None
        self._p2p_epoch: torch.Tensor | None = None
        self._p2p_local_ptr: int = 0
        self._p2p_export_key: bytes | None = None
        self._p2p_acl: Any | None = None
        self._p2p_enabled: bool = False
        self._p2p_mc_peer_ptrs: torch.Tensor | None = None
        self._p2p_mc_epoch: torch.Tensor | None = None
        self._p2p_mc_local_ptr: int = 0
        self._p2p_mc_export_key: bytes | None = None
        self._p2p_mc_enabled: bool = False
        if (
            self.world_size > 1
            and (self.hccl_group is not None or self._p2p_bootstrap is not None)
            and self.device.type == "npu"
        ):
            self._init_hccs_p2p()

    def _is_local_only(self) -> bool:
        return self.world_size == 1 or (self.hccl_group is None and not self._p2p_enabled)

    def _init_hccs_p2p(self) -> None:
        from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

        ext = ascend_ops.get_ascend_ops_extension()
        if ext is None or not ext.has_hccs_p2p():
            return
        try:
            acl = ctypes.CDLL("libascendcl.so")
            acl.aclrtDeviceCanAccessPeer.argtypes = [
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            acl.aclrtDeviceCanAccessPeer.restype = ctypes.c_int32
            acl.aclrtDeviceEnablePeerAccess.argtypes = [ctypes.c_int32, ctypes.c_uint32]
            acl.aclrtDeviceEnablePeerAccess.restype = ctypes.c_int32
            acl.aclrtMalloc.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_size_t,
                ctypes.c_int32,
            ]
            acl.aclrtMalloc.restype = ctypes.c_int32
            acl.aclrtMemset.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_size_t,
            ]
            acl.aclrtMemset.restype = ctypes.c_int32
            acl.aclrtFree.argtypes = [ctypes.c_void_p]
            acl.aclrtFree.restype = ctypes.c_int32
            acl.aclrtIpcMemGetExportKey.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ]
            acl.aclrtIpcMemGetExportKey.restype = ctypes.c_int32
            acl.aclrtIpcMemImportByKey.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_uint64,
            ]
            acl.aclrtIpcMemImportByKey.restype = ctypes.c_int32
            acl.aclrtIpcMemClose.argtypes = [ctypes.c_char_p]
            acl.aclrtIpcMemClose.restype = ctypes.c_int32

            my_dev = int(self.device.index if self.device.index is not None else 0)
            local_ptr = ctypes.c_void_p(0)
            if acl.aclrtMalloc(ctypes.byref(local_ptr), _P2P_SYM_TOTAL_BYTES, 0) != 0:
                return
            acl.aclrtMemset(local_ptr, _P2P_SYM_TOTAL_BYTES, 0, _P2P_SYM_TOTAL_BYTES)
            key_buf = ctypes.create_string_buffer(128)
            # Flag 1 = ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION
            if acl.aclrtIpcMemGetExportKey(local_ptr, _P2P_SYM_TOTAL_BYTES, key_buf, 128, 1) != 0:
                acl.aclrtFree(local_ptr)
                return
            my_key = key_buf.value
            if self._p2p_bootstrap is not None:
                raw_gathered = self._p2p_bootstrap.all_gather_json(
                    "p2p_sym", {"key": my_key.decode("latin1"), "dev": my_dev}
                )
                gathered: list[Any] = [
                    (entry["key"].encode("latin1"), int(entry["dev"])) for entry in raw_gathered
                ]
            else:
                gathered = [None] * self.world_size
                dist.all_gather_object(gathered, (my_key, my_dev), group=self.hccl_group)

            peer_ptrs: list[int] = []
            for p in range(self.world_size):
                p_key, p_dev = gathered[p]
                if p == self.rank:
                    peer_ptrs.append(int(local_ptr.value or 0))
                    continue
                can = ctypes.c_int32(0)
                if (
                    acl.aclrtDeviceCanAccessPeer(ctypes.byref(can), my_dev, int(p_dev)) != 0
                    or can.value == 0
                ):
                    return
                # Ignore already-enabled return code; import validates peer access
                acl.aclrtDeviceEnablePeerAccess(int(p_dev), 0)
                pptr = ctypes.c_void_p(0)
                # Flag 1 = ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS
                if acl.aclrtIpcMemImportByKey(ctypes.byref(pptr), p_key, 1) != 0:
                    return
                peer_ptrs.append(int(pptr.value or 0))

            self._p2p_ext = ext
            self._p2p_acl = acl
            self._p2p_local_ptr = int(local_ptr.value or 0)
            self._p2p_export_key = my_key
            self._p2p_peer_ptrs = torch.tensor(peer_ptrs, dtype=torch.int64, device=self.device)
            self._p2p_epoch = torch.zeros(
                (self.world_size, 16), dtype=torch.int64, device=self.device
            )
            self._p2p_enabled = True

            if self._enable_mc_p2p and ext.has_hccs_p2p_mc() and self.world_size in (4, 8):
                mc_ptr = ctypes.c_void_p(0)
                if acl.aclrtMalloc(ctypes.byref(mc_ptr), _P2P_MC_SYM_TOTAL_BYTES, 0) == 0:
                    acl.aclrtMemset(mc_ptr, _P2P_MC_SYM_TOTAL_BYTES, 0, _P2P_MC_SYM_TOTAL_BYTES)
                    mc_key_buf = ctypes.create_string_buffer(128)
                    if (
                        acl.aclrtIpcMemGetExportKey(
                            mc_ptr, _P2P_MC_SYM_TOTAL_BYTES, mc_key_buf, 128, 1
                        )
                        == 0
                    ):
                        mc_key = mc_key_buf.value
                        if self._p2p_bootstrap is not None:
                            mc_raw = self._p2p_bootstrap.all_gather_json(
                                "p2p_mc_sym", {"key": mc_key.decode("latin1")}
                            )
                            mc_gathered: list[Any] = [
                                entry["key"].encode("latin1") for entry in mc_raw
                            ]
                        else:
                            mc_gathered = [None] * self.world_size
                            dist.all_gather_object(mc_gathered, mc_key, group=self.hccl_group)
                        mc_ptrs: list[int] = []
                        ok_mc = True
                        for p in range(self.world_size):
                            if p == self.rank:
                                mc_ptrs.append(int(mc_ptr.value or 0))
                                continue
                            pptr = ctypes.c_void_p(0)
                            if (
                                acl.aclrtIpcMemImportByKey(ctypes.byref(pptr), mc_gathered[p], 1)
                                != 0
                            ):
                                ok_mc = False
                                break
                            mc_ptrs.append(int(pptr.value or 0))
                        if ok_mc:
                            self._p2p_mc_local_ptr = int(mc_ptr.value or 0)
                            self._p2p_mc_export_key = mc_key
                            self._p2p_mc_peer_ptrs = torch.tensor(
                                mc_ptrs, dtype=torch.int64, device=self.device
                            )
                            self._p2p_mc_epoch = torch.zeros(
                                (64, 16), dtype=torch.int64, device=self.device
                            )
                            self._p2p_mc_enabled = True
                        else:
                            with suppress(Exception):
                                acl.aclrtIpcMemClose(mc_key)
                            with suppress(Exception):
                                acl.aclrtFree(mc_ptr)
                    else:
                        with suppress(Exception):
                            acl.aclrtFree(mc_ptr)
        except Exception:
            self._p2p_enabled = False

    def all_reduce_bf16(
        self,
        tensor: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        prefer_p2p: bool = True,
    ) -> torch.Tensor:
        dst = tensor if output is None else output
        if self._is_local_only():
            if dst.data_ptr() != tensor.data_ptr():
                dst.copy_(tensor)
            return dst
        num_elems = int(tensor.numel())
        if (
            prefer_p2p
            and self._p2p_enabled
            and self._p2p_ext is not None
            and self._p2p_ext.has_hccs_p2p_allreduce_bf16()
            and self._p2p_peer_ptrs is not None
            and self._p2p_epoch is not None
            and num_elems > 0
            and (num_elems & 63) == 0
            and self.world_size * num_elems * 2 <= _P2P_SYM_SLOT_BYTES
            and (
                self.hccl_group is None
                or self._max_p2p_ar_total_bytes is None
                or self.world_size * num_elems * 2 <= self._max_p2p_ar_total_bytes
            )
            and tensor.is_contiguous()
            and dst.is_contiguous()
        ):
            self._p2p_ext.hccs_p2p_allreduce_bf16(
                tensor,
                dst,
                self._p2p_peer_ptrs,
                self._p2p_epoch,
                rank=self.rank,
                world_size=self.world_size,
                num_elems=num_elems,
            )
            return dst
        if dst.data_ptr() != tensor.data_ptr():
            dst.copy_(tensor)
        # CANN 9.2.1 HCCL_OP_EXPANSION_MODE=AIV with 128 MiB HCCL_BUFFSIZE faults with
        # rtsPointerGetAttributes on single AllReduce payloads > 16 MiB (e.g. chunk=2048
        # DP2 MoE 32 MiB); slice contiguous 1D view into <=16 MiB chunks (zero overhead <=16 MiB).
        max_bf16_elems = 8 * 1024 * 1024  # 16 MiB
        if num_elems > max_bf16_elems and dst.is_contiguous():
            flat = dst.view(-1)
            for off in range(0, num_elems, max_bf16_elems):
                sl = flat[off : off + max_bf16_elems]
                if off == 0:
                    dist.all_reduce(sl, op=dist.ReduceOp.SUM, group=self.hccl_group)
                else:
                    # CANN 9.2.1 HCCL requires zero storage_offset on AllReduce input/output.
                    chunk = sl.clone()
                    dist.all_reduce(chunk, op=dist.ReduceOp.SUM, group=self.hccl_group)
                    sl.copy_(chunk)
        else:
            dist.all_reduce(dst, op=dist.ReduceOp.SUM, group=self.hccl_group)
        return dst

    def all_reduce_f32(
        self,
        tensor: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dst = tensor if output is None else output
        if dst.data_ptr() != tensor.data_ptr():
            dst.copy_(tensor)
        if self.world_size > 1 and self.hccl_group is not None:
            num_elems = int(dst.numel())
            max_f32_elems = 4 * 1024 * 1024  # 16 MiB
            if num_elems > max_f32_elems and dst.is_contiguous():
                flat = dst.view(-1)
                for off in range(0, num_elems, max_f32_elems):
                    sl = flat[off : off + max_f32_elems]
                    if off == 0:
                        dist.all_reduce(sl, op=dist.ReduceOp.SUM, group=self.hccl_group)
                    else:
                        chunk = sl.clone()
                        dist.all_reduce(chunk, op=dist.ReduceOp.SUM, group=self.hccl_group)
                        sl.copy_(chunk)
            else:
                dist.all_reduce(dst, op=dist.ReduceOp.SUM, group=self.hccl_group)
        return dst

    def all_gather_bytes(
        self,
        local_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self._is_local_only():
            output.copy_(local_tensor)
            return output
        chunk_bytes = int(local_tensor.numel() * local_tensor.element_size())
        if (
            self._p2p_mc_enabled
            and self._p2p_ext is not None
            and self._p2p_mc_peer_ptrs is not None
            and self._p2p_mc_epoch is not None
            and chunk_bytes > _P2P_SMALL_AG_CHUNK_BYTES
            and (chunk_bytes & 31) == 0
            and self.world_size * chunk_bytes <= _P2P_MC_SYM_SLOT_BYTES
            and (
                self.hccl_group is None
                or self._max_mc_ag_chunk_bytes is None
                or chunk_bytes <= self._max_mc_ag_chunk_bytes
            )
            and local_tensor.is_contiguous()
            and output.is_contiguous()
        ):
            self._p2p_ext.hccs_p2p_allgather_mc(
                local_tensor,
                output,
                self._p2p_mc_peer_ptrs,
                self._p2p_mc_epoch,
                rank=self.rank,
                world_size=self.world_size,
                chunk_bytes=chunk_bytes,
            )
            return output
        if (
            self._p2p_enabled
            and self._p2p_ext is not None
            and self._p2p_peer_ptrs is not None
            and self._p2p_epoch is not None
            and chunk_bytes > 0
            and chunk_bytes <= _P2P_MAX_AG_CHUNK_BYTES
            and (chunk_bytes & 31) == 0
            and self.world_size * chunk_bytes <= _P2P_SYM_SLOT_BYTES
            and (
                self.hccl_group is None
                or self._max_mc_ag_chunk_bytes is None
                or chunk_bytes <= self._max_mc_ag_chunk_bytes
            )
            and local_tensor.is_contiguous()
            and output.is_contiguous()
        ):
            self._p2p_ext.hccs_p2p_allgather(
                local_tensor,
                output,
                self._p2p_peer_ptrs,
                self._p2p_epoch,
                rank=self.rank,
                world_size=self.world_size,
                chunk_bytes=chunk_bytes,
            )
            return output
        dist.all_gather_into_tensor(output, local_tensor, group=self.hccl_group)
        return output

    def all_gather_bf16(
        self,
        local_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        return self.all_gather_bytes(local_tensor, output=output)

    @property
    def has_p2p_qx_sx(self) -> bool:
        return bool(
            self._p2p_enabled and self._p2p_ext is not None and self._p2p_ext.has_hccs_p2p_qx_sx()
        )

    def all_gather_qx_sx(
        self,
        local_qx: torch.Tensor,
        local_sx: torch.Tensor,
        *,
        out_qx: torch.Tensor,
        out_sx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused single-handshake AllGather of per-token quantized `(qx [M, H] i8, sx [M] f32)`."""
        if self._is_local_only():
            out_qx.copy_(local_qx)
            out_sx.copy_(local_sx)
            return out_qx, out_sx
        mhc_rows = int(local_sx.numel())
        qx_chunk_bytes = int(local_qx.numel() * local_qx.element_size())
        sx_base_off = ((self.world_size * qx_chunk_bytes + 31) // 32) * 32
        sx_stride_b = ((mhc_rows * 4 + 31) // 32) * 32
        total_sym_need = sx_base_off + self.world_size * sx_stride_b
        if (
            self._p2p_ext is not None
            and self._p2p_ext.has_hccs_p2p_qx_sx()
            and 0 < mhc_rows <= 512
            and self.world_size * mhc_rows <= 2048
            and qx_chunk_bytes > 0
            and (qx_chunk_bytes & 31) == 0
            and local_qx.is_contiguous()
            and local_sx.is_contiguous()
            and out_qx.is_contiguous()
            and out_sx.is_contiguous()
        ):
            if (
                self._p2p_mc_enabled
                and self._p2p_mc_peer_ptrs is not None
                and self._p2p_mc_epoch is not None
                and qx_chunk_bytes > _P2P_SMALL_AG_CHUNK_BYTES
                and total_sym_need <= _P2P_MC_SYM_SLOT_BYTES
            ):
                self._p2p_ext.hccs_p2p_allgather_qx_sx(
                    local_qx,
                    local_sx,
                    out_qx,
                    out_sx,
                    self._p2p_mc_peer_ptrs,
                    self._p2p_mc_epoch,
                    rank=self.rank,
                    world_size=self.world_size,
                    mhc_rows=mhc_rows,
                    qx_chunk_bytes=qx_chunk_bytes,
                    use_mc_layout=True,
                )
                return out_qx, out_sx
            if (
                self._p2p_enabled
                and self._p2p_peer_ptrs is not None
                and self._p2p_epoch is not None
                and qx_chunk_bytes <= _P2P_MAX_AG_CHUNK_BYTES
                and total_sym_need <= _P2P_SYM_SLOT_BYTES
            ):
                self._p2p_ext.hccs_p2p_allgather_qx_sx(
                    local_qx,
                    local_sx,
                    out_qx,
                    out_sx,
                    self._p2p_peer_ptrs,
                    self._p2p_epoch,
                    rank=self.rank,
                    world_size=self.world_size,
                    mhc_rows=mhc_rows,
                    qx_chunk_bytes=qx_chunk_bytes,
                    use_mc_layout=False,
                )
                return out_qx, out_sx
        dist.all_gather_into_tensor(out_qx, local_qx, group=self.hccl_group)
        dist.all_gather_into_tensor(out_sx, local_sx, group=self.hccl_group)
        return out_qx, out_sx

    def all_gather_i32(
        self,
        local_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self._is_local_only():
            output.copy_(local_tensor)
            return output
        n = int(local_tensor.numel())
        if (n & 7) != 0 and self._p2p_enabled:
            n_pad = (n + 7) & ~7
            if n_pad <= self._small_i32_max:
                src_pad = self._small_i32_local[:n_pad]
                src_pad[:n].copy_(local_tensor.reshape(-1))
                dst_pad = self._small_i32_all[: self.world_size * n_pad].view(
                    self.world_size, n_pad
                )
                self.all_gather_bytes(src_pad, output=dst_pad)
                output.reshape(self.world_size, n).copy_(dst_pad[:, :n])
                return output
        return self.all_gather_bytes(local_tensor, output=output)

    def reduce_scatter_bf16(
        self,
        input_tensor: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if self._is_local_only():
            output.copy_(input_tensor[: output.shape[0]])
            return output
        slice_elems = int(output.numel())
        if (
            self._p2p_mc_enabled
            and self._p2p_ext is not None
            and self._p2p_mc_peer_ptrs is not None
            and self._p2p_mc_epoch is not None
            and slice_elems > _P2P_SMALL_RS_SLICE_ELEMS
            and (slice_elems & 63) == 0
            and self.world_size * slice_elems * 2 <= _P2P_MC_SYM_SLOT_BYTES
            and (
                self.hccl_group is None
                or self._max_mc_rs_chunk_bytes is None
                or slice_elems * 2 <= self._max_mc_rs_chunk_bytes
            )
            and input_tensor.is_contiguous()
            and output.is_contiguous()
        ):
            self._p2p_ext.hccs_p2p_reducescatter_bf16_mc(
                input_tensor,
                output,
                self._p2p_mc_peer_ptrs,
                self._p2p_mc_epoch,
                rank=self.rank,
                world_size=self.world_size,
                slice_elems=slice_elems,
            )
            return output
        if (
            self._p2p_enabled
            and self._p2p_ext is not None
            and self._p2p_peer_ptrs is not None
            and self._p2p_epoch is not None
            and slice_elems > 0
            and slice_elems <= _P2P_MAX_RS_SLICE_ELEMS
            and (slice_elems & 63) == 0
            and self.world_size * slice_elems * 2 <= _P2P_SYM_SLOT_BYTES
            and (
                self.hccl_group is None
                or self._max_mc_rs_chunk_bytes is None
                or slice_elems * 2 <= self._max_mc_rs_chunk_bytes
            )
            and input_tensor.is_contiguous()
            and output.is_contiguous()
        ):
            self._p2p_ext.hccs_p2p_reducescatter_bf16(
                input_tensor,
                output,
                self._p2p_peer_ptrs,
                self._p2p_epoch,
                rank=self.rank,
                world_size=self.world_size,
                slice_elems=slice_elems,
            )
            return output
        dist.reduce_scatter_tensor(
            output, input_tensor, op=dist.ReduceOp.SUM, group=self.hccl_group
        )
        return output

    def top2_argmax(
        self,
        local_logits: torch.Tensor,
        *,
        vocab_per_rank: int,
        out_tokens: torch.Tensor,
        out_logprobs: torch.Tensor,
        out_packed: torch.Tensor | None = None,
    ) -> None:
        """Compute deterministic global Top-2 `(token_id, logit_bits)` across TP ranks.

        Uses single-pass Ascend C `dsv41_bf16_top2_pack` when available (zero full FP32
        cast, zero `torch.topk` over VPR) or exact 2-pass BF16 `max` fallback, zero CPU sync.
        """
        rows = int(local_logits.shape[0])
        v_cols = int(local_logits.shape[1])
        vocab_offset = self.rank * vocab_per_rank
        rows_pad = (rows + 1) & ~1

        use_ascendc_pack = False
        if (
            local_logits.device.type == "npu"
            and local_logits.dtype == torch.bfloat16
            and local_logits.is_contiguous()
            and v_cols >= 16
            and (v_cols & 15) == 0
            and rows_pad <= self._top2_local_pad.shape[0]
        ):
            from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

            ext = ascend_ops.get_ascend_ops_extension()
            if ext is not None and ext.has_bf16_top2_pack():
                src_pad = self._top2_local_pad[:rows_pad]
                ext.bf16_top2_pack(local_logits, src_pad, vocab_offset=vocab_offset)
                use_ascendc_pack = True
            elif 0 < rows <= 64 and v_cols <= 65536:
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_bf16_top2_pack,
                )

                if is_triton_mhc_available():
                    src_pad = self._top2_local_pad[:rows_pad]
                    triton_bf16_top2_pack(
                        local_logits,
                        src_pad[:rows],
                        vocab_offset=vocab_offset,
                    )
                    use_ascendc_pack = True

        if use_ascendc_pack:
            src_pad = self._top2_local_pad[:rows_pad]
            if self._is_local_only():
                out_logprobs[:rows].copy_(src_pad[:rows, :2])
                out_tokens[:rows].copy_(src_pad[:rows, 2:])
                if out_packed is not None:
                    out_packed[:rows, :2].copy_(src_pad[:rows, 2:])
                    out_packed[:rows, 2:].copy_(src_pad[:rows, :2])
                return
            if self._p2p_enabled:
                pack_all_pad = self._top2_all_pad[: self.world_size * rows_pad * 4].view(
                    self.world_size, rows_pad, 4
                )
                self.all_gather_bytes(src_pad, output=pack_all_pad)
                pack_all = pack_all_pad[:, :rows, :]
                pack_rows_pad = rows_pad
                pack_raw = pack_all_pad
            else:
                pack_all = torch.empty(
                    (self.world_size, rows, 4), dtype=torch.int32, device=self.device
                )
                dist.all_gather_into_tensor(
                    pack_all, src_pad[:rows].contiguous(), group=self.hccl_group
                )
                pack_rows_pad = rows
                pack_raw = pack_all
        else:
            if local_logits.dtype == torch.bfloat16 and v_cols >= 2:
                lg_work = local_logits.clone()
                v1, i1 = lg_work.max(dim=-1, keepdim=True)
                neg_inf = torch.full(
                    (rows, 1), float("-inf"), dtype=torch.bfloat16, device=self.device
                )
                lg_work.scatter_(1, i1, neg_inf)
                v2, i2 = lg_work.max(dim=-1, keepdim=True)
                top_vals = torch.cat((v1, v2), dim=-1).float()
                top_global_idx = torch.cat((i1, i2), dim=-1).to(torch.int32) + vocab_offset
            else:
                logits_f32 = local_logits.float()
                top_vals, top_local_idx = torch.topk(
                    logits_f32, k=2, dim=-1, largest=True, sorted=True
                )
                top_global_idx = top_local_idx.to(torch.int32) + vocab_offset

            if self._is_local_only():
                out_tokens[:rows].copy_(top_global_idx)
                out_logprobs[:rows].copy_(top_vals.view(torch.int32))
                return

            local_pack = torch.cat(
                (top_vals.view(torch.int32), top_global_idx), dim=-1
            ).contiguous()
            if self._p2p_enabled and rows_pad <= self._top2_local_pad.shape[0]:
                src_pad = self._top2_local_pad[:rows_pad]
                src_pad[:rows].copy_(local_pack)
                pack_all_pad = self._top2_all_pad[: self.world_size * rows_pad * 4].view(
                    self.world_size, rows_pad, 4
                )
                self.all_gather_bytes(src_pad, output=pack_all_pad)
                pack_all = pack_all_pad[:, :rows, :]
                pack_rows_pad = rows_pad
                pack_raw = pack_all_pad
            else:
                pack_all = torch.empty(
                    (self.world_size, rows, 4), dtype=torch.int32, device=self.device
                )
                dist.all_gather_into_tensor(pack_all, local_pack, group=self.hccl_group)
                pack_rows_pad = rows
                pack_raw = pack_all

        if (
            self.device.type == "npu"
            and self.world_size <= 16
            and pack_raw.is_contiguous()
            and out_tokens.is_contiguous()
            and out_logprobs.is_contiguous()
            and (out_packed is None or out_packed.is_contiguous())
        ):
            from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

            ext_red = ascend_ops.get_ascend_ops_extension()
            if ext_red is not None and ext_red.has_tp_top2_reduce():
                ext_red.tp_top2_reduce(
                    pack_raw,
                    out_tokens,
                    out_logprobs,
                    out_packed,
                    world_size=self.world_size,
                    rows=rows,
                    rows_pad=pack_rows_pad,
                )
                return

        # Unpack [world_size, rows, 4] -> [rows, world_size * 2] and select global Top-2.
        cand_vals = (
            pack_all[:, :, :2].contiguous().view(torch.float32).permute(1, 0, 2).reshape(rows, -1)
        )
        cand_ids = pack_all[:, :, 2:].permute(1, 0, 2).reshape(rows, -1)
        best_vals, best_pos = torch.topk(cand_vals, k=2, dim=-1, largest=True, sorted=True)
        best_ids = torch.gather(cand_ids, 1, best_pos)

        out_ids_i32 = best_ids.to(torch.int32)
        out_lp_i32 = best_vals.view(torch.int32)
        if out_packed is not None:
            out_packed[:rows, :2].copy_(out_ids_i32)
            out_packed[:rows, 2:].copy_(out_lp_i32)
        out_tokens[:rows].copy_(out_ids_i32)
        out_logprobs[:rows].copy_(out_lp_i32)

    def top1_add_argmax(
        self,
        local_a: torch.Tensor,
        local_b: torch.Tensor,
        *,
        vocab_per_rank: int,
        b_row_stride: int,
        b_col_off: int,
        out_tokens: torch.Tensor,
    ) -> None:
        """Single-pass fused `argmax(a + b_slice)` across TP ranks (zero writeback of sum)."""
        rows = int(local_a.shape[0])
        v_cols = int(local_a.shape[1])
        rows_pad = (rows + 3) & ~3
        used_ascendc = False
        if (
            local_a.device.type == "npu"
            and local_a.dtype == torch.bfloat16
            and local_b.dtype == torch.bfloat16
            and local_a.is_contiguous()
            and local_b.is_contiguous()
            and v_cols >= 16
            and (v_cols & 15) == 0
            and rows_pad <= self._top1_local_pad.shape[0]
        ):
            from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

            ext = ascend_ops.get_ascend_ops_extension()
            if ext is not None and ext.has_bf16_add_top1_pack():
                src_pad = self._top1_local_pad[:rows_pad]
                ext.bf16_add_top1_pack(
                    local_a,
                    local_b,
                    src_pad,
                    b_row_stride=b_row_stride,
                    b_col_off=b_col_off,
                    vocab_offset=self.rank * vocab_per_rank,
                )
                used_ascendc = True
            elif rows > 0 and v_cols <= 65536:
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_bf16_add_top1_pack,
                )

                if is_triton_mhc_available():
                    src_pad = self._top1_local_pad[:rows_pad]
                    triton_bf16_add_top1_pack(
                        local_a,
                        local_b,
                        src_pad[:rows],
                        b_row_stride=b_row_stride,
                        b_col_off=b_col_off,
                        vocab_offset=self.rank * vocab_per_rank,
                    )
                    used_ascendc = True
        if not used_ascendc:
            b_flat = local_b.reshape(rows, b_row_stride)
            local_a.add_(b_flat[:, b_col_off : b_col_off + v_cols])
            self.top1_argmax(local_a, vocab_per_rank=vocab_per_rank, out_tokens=out_tokens)
            return
        src_pad = self._top1_local_pad[:rows_pad]
        if self._is_local_only():
            out_tokens[:rows].copy_(src_pad[:rows, 1])
            return
        if self._p2p_enabled:
            pack_all_pad = self._top1_all_pad[: self.world_size * rows_pad * 2].view(
                self.world_size, rows_pad, 2
            )
            self.all_gather_bytes(src_pad, output=pack_all_pad)
            pack_all = pack_all_pad[:, :rows, :]
            pack_rows_pad = rows_pad
            pack_raw = pack_all_pad
        else:
            pack_all = torch.empty(
                (self.world_size, rows, 2), dtype=torch.int32, device=self.device
            )
            dist.all_gather_into_tensor(
                pack_all, src_pad[:rows].contiguous(), group=self.hccl_group
            )
            pack_rows_pad = rows
            pack_raw = pack_all
        if (
            self.device.type == "npu"
            and self.world_size <= 16
            and pack_raw.is_contiguous()
            and out_tokens.is_contiguous()
        ):
            from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

            ext_red = ascend_ops.get_ascend_ops_extension()
            if ext_red is not None and ext_red.has_tp_top1_reduce():
                ext_red.tp_top1_reduce(
                    pack_raw,
                    out_tokens,
                    world_size=self.world_size,
                    rows=rows,
                    rows_pad=pack_rows_pad,
                )
                return
        cand_vals = pack_all[:, :, 0].contiguous().view(torch.float32).transpose(0, 1)
        cand_ids = pack_all[:, :, 1].transpose(0, 1)
        best_pos = cand_vals.argmax(dim=-1, keepdim=True)
        out_tokens[:rows].copy_(torch.gather(cand_ids, 1, best_pos).squeeze(-1))

    def top1_argmax(
        self,
        local_logits: torch.Tensor,
        *,
        vocab_per_rank: int,
        out_tokens: torch.Tensor,
    ) -> None:
        """Fast global Top-1 argmax across TP ranks (1 packed int32 AllGather, no FP32 full cast)."""
        rows = local_logits.shape[0]
        local_max, local_idx = local_logits.max(dim=-1)
        local_gid = local_idx.to(torch.int32) + (self.rank * vocab_per_rank)
        if self._is_local_only():
            out_tokens[:rows].copy_(local_gid)
            return
        local_pack = torch.stack(
            (local_max.float().view(torch.int32), local_gid), dim=-1
        ).contiguous()
        rows_pad = (rows + 3) & ~3
        if self._p2p_enabled and rows_pad <= self._top1_local_pad.shape[0]:
            src_pad = self._top1_local_pad[:rows_pad]
            src_pad[:rows].copy_(local_pack)
            pack_all_pad = self._top1_all_pad[: self.world_size * rows_pad * 2].view(
                self.world_size, rows_pad, 2
            )
            self.all_gather_bytes(src_pad, output=pack_all_pad)
            pack_all = pack_all_pad[:, :rows, :]
            pack_rows_pad = rows_pad
            pack_raw = pack_all_pad
        else:
            pack_all = torch.empty(
                (self.world_size, rows, 2), dtype=torch.int32, device=self.device
            )
            dist.all_gather_into_tensor(pack_all, local_pack, group=self.hccl_group)
            pack_rows_pad = rows
            pack_raw = pack_all
        if (
            self.device.type == "npu"
            and self.world_size <= 16
            and pack_raw.is_contiguous()
            and out_tokens.is_contiguous()
        ):
            from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

            ext_red = ascend_ops.get_ascend_ops_extension()
            if ext_red is not None and ext_red.has_tp_top1_reduce():
                ext_red.tp_top1_reduce(
                    pack_raw,
                    out_tokens,
                    world_size=self.world_size,
                    rows=rows,
                    rows_pad=pack_rows_pad,
                )
                return
        cand_vals = pack_all[:, :, 0].contiguous().view(torch.float32).transpose(0, 1)
        cand_ids = pack_all[:, :, 1].transpose(0, 1)
        best_pos = cand_vals.argmax(dim=-1, keepdim=True)
        out_tokens[:rows].copy_(torch.gather(cand_ids, 1, best_pos).squeeze(-1))

    def close(self, *, abort: bool = False) -> None:
        del abort
        if self._p2p_acl is not None:
            if self._p2p_mc_export_key is not None:
                with suppress(Exception):
                    self._p2p_acl.aclrtIpcMemClose(self._p2p_mc_export_key)
                self._p2p_mc_export_key = None
            if self._p2p_mc_local_ptr:
                with suppress(Exception):
                    self._p2p_acl.aclrtFree(ctypes.c_void_p(self._p2p_mc_local_ptr))
                self._p2p_mc_local_ptr = 0
            if self._p2p_export_key is not None:
                with suppress(Exception):
                    self._p2p_acl.aclrtIpcMemClose(self._p2p_export_key)
                self._p2p_export_key = None
            if self._p2p_local_ptr:
                with suppress(Exception):
                    self._p2p_acl.aclrtFree(ctypes.c_void_p(self._p2p_local_ptr))
                self._p2p_local_ptr = 0
        self._p2p_mc_enabled = False
        self._p2p_enabled = False
        self.hccl_group = None


def init_hccl_group(
    *,
    rank: int,
    world_size: int,
    dist_init_file: str,
    hccl_op_expansion_mode: str = "AIV",
) -> Any | None:
    """Initialize HCCL process group when `world_size > 1`."""
    if world_size <= 1:
        return None
    from datetime import timedelta

    apply_hccl_op_expansion_mode_env(hccl_op_expansion_mode)
    os.environ.setdefault("HCCL_BUFFSIZE", "128")
    if not dist.is_initialized():
        dist.init_process_group(
            backend="hccl",
            init_method=f"file://{dist_init_file}",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=300),
        )
    return dist.group.WORLD
