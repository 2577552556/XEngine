# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""8-card Hygon DCU BW1000 full-mesh HSW P2P & RCCL piecewise collectives.

Routes BF16 AllReduce across three measured silicon regimes on 8x BW1000_H:
1. `bytes <= 64 KiB` (`M <= 6`, H=5120): 1-shot vectorized `bf16x8` HSW P2P
   (22.8-32.1 us vs 86.7 us RCCL, up to 3.81x faster).
2. `64 KiB < bytes <= 8 MiB`: 2-shot HSW P2P ReduceScatter + AllGather
   (35.3-172.5 us vs 69.1-208.1 us RCCL).
3. `bytes > 8 MiB` or non-aligned/non-P2P: `torch.distributed.all_reduce` (RCCL).

Also exposes fused `allreduce_residual_rmsnorm` for `M >= ar_fuse_rmsnorm_min_rows`
inside the 1-shot regime to eliminate an extra HBM round-trip and kernel launch.
"""

from __future__ import annotations

import ctypes
from typing import Any

from xengine_worker.dcu_config import DcuRuntimeConfig, select_dcu_allreduce_route
from xengine_worker.kernels_dcu.hip_runtime import (
    DcuHipKernelLibrary,
    current_hip_stream_ptr,
    get_dcu_kernel_library,
)

_HIP_DEVICE_MALLOC_FINEGRAINED = 0x1
_HSW_DB_MIN_ARENA_BYTES = 16 * 1024 * 1024
# Fixed offset matching `kTwoShotDbBaseBf16` (14 MiB) in `hsw_allreduce_kernels.hip`.
# Legacy 1-shot/2-shot staging strictly stays inside [0, 14 MiB) for any arena >= 16 MiB.
_HSW_DB_RESERVED_OFFSET_BYTES = 14 * 1024 * 1024
_HSW_TWOSHOT_DB_MAX_BYTES = 384 * 1024


class HswP2pAllReduce:
    """Piecewise HSW P2P + RCCL collective manager for BW1000 TP groups."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        dcu_config: DcuRuntimeConfig,
        tp_group: Any | None = None,
        max_staging_bytes: int = 16 * 1024 * 1024,
        peer_data_ptrs: tuple[int, ...] = (),
        peer_flag_ptrs: tuple[int, ...] = (),
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.dcu_config = dcu_config
        self.tp_group = tp_group
        self.max_staging_bytes = int(max_staging_bytes)
        self._seq: int = 1
        self._lib: DcuHipKernelLibrary | None = (
            get_dcu_kernel_library(dcu_config.gfx_arch) if world_size > 1 else None
        )
        self._p2p_ready: bool = False
        self._peer_data_arr: Any = None
        self._peer_flag_arr: Any = None
        self._owned_local_ptrs: list[int] = []
        self._opened_ipc_ptrs: list[int] = []

        if (
            self.world_size > 1
            and self.world_size <= 8
            and self._lib is not None
            and len(peer_data_ptrs) == self.world_size
            and len(peer_flag_ptrs) == self.world_size
        ):
            self._bind_peer_pointers(peer_data_ptrs, peer_flag_ptrs)
        elif (
            self.world_size > 1
            and self.world_size <= 8
            and self._lib is not None
            and self.tp_group is not None
            and self.dcu_config.ar_algo != "rccl"
        ):
            self._init_hsw_ipc_arena()

    def _init_hsw_ipc_arena(self) -> None:
        """Allocate finegrained HSW buffers and exchange HIP IPC handles across TP ranks."""
        import torch.distributed as dist

        assert self._lib is not None
        flag_bytes = 65536
        local_data = ctypes.c_void_p(0)
        local_flag = ctypes.c_void_p(0)
        data_hdl = (ctypes.c_ubyte * 64)()
        flag_hdl = (ctypes.c_ubyte * 64)()
        err = int(
            self._lib.raw.xengine_dcu_hsw_alloc_ipc_arena(
                self.max_staging_bytes,
                flag_bytes,
                ctypes.byref(local_data),
                ctypes.byref(local_flag),
                ctypes.byref(data_hdl),
                ctypes.byref(flag_hdl),
            )
        )
        local_ok = err == 0 and bool(local_data.value) and bool(local_flag.value)
        payload = (bytes(data_hdl), bytes(flag_hdl), local_ok)
        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, payload, group=self.tp_group)
        if not all(item[2] for item in gathered):
            if local_data.value:
                self._lib.raw.xengine_dcu_hsw_free_arena(local_data)
            if local_flag.value:
                self._lib.raw.xengine_dcu_hsw_free_arena(local_flag)
            return

        self._owned_local_ptrs = [int(local_data.value), int(local_flag.value)]
        data_ptrs: list[int] = []
        flag_ptrs: list[int] = []
        open_ok = True
        for peer_rank, (dh_bytes, fh_bytes, _) in enumerate(gathered):
            if peer_rank == self.rank:
                data_ptrs.append(int(local_data.value))
                flag_ptrs.append(int(local_flag.value))
                continue
            pd = ctypes.c_void_p(0)
            pf = ctypes.c_void_p(0)
            dh_buf = (ctypes.c_ubyte * 64).from_buffer_copy(dh_bytes)
            fh_buf = (ctypes.c_ubyte * 64).from_buffer_copy(fh_bytes)
            e1 = int(self._lib.raw.xengine_dcu_hsw_open_ipc_handle(ctypes.byref(dh_buf), ctypes.byref(pd)))
            e2 = int(self._lib.raw.xengine_dcu_hsw_open_ipc_handle(ctypes.byref(fh_buf), ctypes.byref(pf)))
            if e1 != 0 or e2 != 0 or not pd.value or not pf.value:
                open_ok = False
                if pd.value:
                    self._opened_ipc_ptrs.append(int(pd.value))
                if pf.value:
                    self._opened_ipc_ptrs.append(int(pf.value))
                break
            self._opened_ipc_ptrs.extend([int(pd.value), int(pf.value)])
            data_ptrs.append(int(pd.value))
            flag_ptrs.append(int(pf.value))

        all_open: list[bool] = [False] * self.world_size
        dist.all_gather_object(all_open, open_ok, group=self.tp_group)
        if not all(all_open):
            self.close()
            return
        self._bind_peer_pointers(tuple(data_ptrs), tuple(flag_ptrs))

    def close(self) -> None:
        """Release opened peer IPC handles and finegrained staging buffers."""
        if self._lib is None:
            return
        for ptr in self._opened_ipc_ptrs:
            self._lib.raw.xengine_dcu_hsw_close_ipc_handle(ctypes.c_void_p(ptr))
        self._opened_ipc_ptrs.clear()
        for ptr in self._owned_local_ptrs:
            self._lib.raw.xengine_dcu_hsw_free_arena(ctypes.c_void_p(ptr))
        self._owned_local_ptrs.clear()
        self._p2p_ready = False

    def _bind_peer_pointers(
        self,
        peer_data_ptrs: tuple[int, ...],
        peer_flag_ptrs: tuple[int, ...],
    ) -> None:
        arr_data = (ctypes.c_void_p * self.world_size)(*(ctypes.c_void_p(p) for p in peer_data_ptrs))
        u32_ptr_t = ctypes.POINTER(ctypes.c_uint32)
        arr_flags = (u32_ptr_t * self.world_size)(
            *(ctypes.cast(ctypes.c_void_p(p), u32_ptr_t) for p in peer_flag_ptrs)
        )
        self._peer_data_arr = arr_data
        self._peer_flag_arr = arr_flags
        self._p2p_ready = True

    @property
    def p2p_available(self) -> bool:
        return self._p2p_ready and self._lib is not None

    def choose_route(self, num_bytes: int) -> str:
        """Select collective route (`hsw_1shot`, `hsw_2shot`, or `rccl`)."""
        if self.world_size <= 1:
            return "noop"
        legacy_bytes = (
            min(self.max_staging_bytes, _HSW_DB_RESERVED_OFFSET_BYTES)
            if self.max_staging_bytes >= _HSW_DB_MIN_ARENA_BYTES
            else self.max_staging_bytes
        )
        p2p_ok = self.p2p_available and num_bytes <= (legacy_bytes // 2)
        return select_dcu_allreduce_route(
            num_bytes,
            self.dcu_config,
            p2p_available=p2p_ok,
        )

    def seed_barrier_seq(self, seed_seq: int, device: Any) -> None:
        """Seed this rank's finegrained barrier flags & sequence counters (wraparound testing)."""
        if not self.p2p_available or self._lib is None:
            raise RuntimeError("HSW P2P arena is not initialized")
        stream_ptr = current_hip_stream_ptr(device)
        err = int(
            self._lib.raw.xengine_dcu_hsw_seed_barrier_seq(
                self._peer_flag_arr[self.rank],
                int(seed_seq) & 0xFFFFFFFF,
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"xengine_dcu_hsw_seed_barrier_seq failed with hipError={err}")

    def all_reduce(self, tensor: Any, *, out: Any | None = None) -> Any:
        """AllReduce `tensor` across TP ranks using piecewise HSW P2P or RCCL."""
        target = tensor if out is None else out
        if self.world_size <= 1:
            if out is not None and out is not tensor:
                out.copy_(tensor)
            return target

        import torch
        import torch.distributed as dist

        numel = int(tensor.numel())
        num_bytes = numel * int(tensor.element_size())
        route = self.choose_route(num_bytes)

        if (
            route in ("hsw_1shot", "hsw_2shot")
            and tensor.dtype == torch.bfloat16
            and tensor.is_contiguous()
            and target.is_contiguous()
            and (numel & 7) == 0
            and self._lib is not None
        ):
            stream_ptr = current_hip_stream_ptr(tensor.device)
            blocks = self.dcu_config.ar_blocks
            threads = self.dcu_config.ar_threads
            if route == "hsw_1shot":
                err = int(
                    self._lib.raw.xengine_dcu_hsw_allreduce_1shot_bf16(
                        ctypes.c_void_p(int(tensor.data_ptr())),
                        ctypes.c_void_p(int(target.data_ptr())),
                        self._peer_data_arr,
                        self._peer_flag_arr,
                        self.rank,
                        self.world_size,
                        numel,
                        blocks,
                        threads,
                        self._seq,
                        stream_ptr,
                    )
                )
                self._seq += 2
            else:
                use_db_2shot = (
                    self.max_staging_bytes >= _HSW_DB_MIN_ARENA_BYTES
                    and num_bytes <= _HSW_TWOSHOT_DB_MAX_BYTES
                )
                if use_db_2shot:
                    err = int(
                        self._lib.raw.xengine_dcu_hsw_allreduce_2shot_db_bf16(
                            ctypes.c_void_p(int(tensor.data_ptr())),
                            ctypes.c_void_p(int(target.data_ptr())),
                            self._peer_data_arr,
                            self._peer_flag_arr,
                            self.rank,
                            self.world_size,
                            numel,
                            threads,
                            stream_ptr,
                        )
                    )
                    self._seq += 2
                else:
                    err = int(
                        self._lib.raw.xengine_dcu_hsw_allreduce_2shot_bf16(
                            ctypes.c_void_p(int(tensor.data_ptr())),
                            ctypes.c_void_p(int(target.data_ptr())),
                            self._peer_data_arr,
                            self._peer_flag_arr,
                            self.rank,
                            self.world_size,
                            numel,
                            blocks,
                            threads,
                            self._seq,
                            stream_ptr,
                        )
                    )
                    self._seq += 3
            if err != 0:
                raise RuntimeError(f"HSW {route} allreduce failed with hipError_t={err}")
            return target

        if target is not tensor:
            target.copy_(tensor)
        dist.all_reduce(target, op=dist.ReduceOp.SUM, group=self.tp_group)
        return target

    def allreduce_residual_rmsnorm(
        self,
        partial_in: Any,
        residual_inout: Any,
        norm_weight: Any,
        norm_out: Any,
        *,
        eps: float = 1e-6,
        zero_centered: bool = False,
    ) -> Any:
        """AllReduce `partial_in`, add into `residual_inout`, and write RMSNorm to `norm_out`."""
        import torch

        rows = int(partial_in.shape[0])
        hidden_size = int(partial_in.shape[-1])
        num_bytes = int(partial_in.numel()) * int(partial_in.element_size())

        use_fused = (
            self.world_size > 1
            and self.p2p_available
            and partial_in.dtype == torch.bfloat16
            and residual_inout.dtype == torch.bfloat16
            and norm_weight.dtype == torch.bfloat16
            and norm_out.dtype == torch.bfloat16
            and partial_in.is_contiguous()
            and residual_inout.is_contiguous()
            and norm_out.is_contiguous()
            and (hidden_size & 7) == 0
            and rows >= self.dcu_config.ar_fuse_rmsnorm_min_rows
            and num_bytes <= self.dcu_config.ar_oneshot_max_bytes
            and self._lib is not None
        )
        if use_fused and self._lib is not None:
            stream_ptr = current_hip_stream_ptr(partial_in.device)
            err = int(
                self._lib.raw.xengine_dcu_hsw_allreduce_rmsnorm_bf16(
                    ctypes.c_void_p(int(partial_in.data_ptr())),
                    ctypes.c_void_p(int(residual_inout.data_ptr())),
                    ctypes.c_void_p(int(norm_weight.data_ptr())),
                    ctypes.c_void_p(int(norm_out.data_ptr())),
                    self._peer_data_arr,
                    self._peer_flag_arr,
                    self.rank,
                    self.world_size,
                    rows,
                    hidden_size,
                    float(eps),
                    1 if zero_centered else 0,
                    256,
                    self._seq,
                    stream_ptr,
                )
            )
            self._seq += 2
            if err != 0:
                raise RuntimeError(
                    f"HSW fused allreduce_rmsnorm failed with hipError_t={err}"
                )
            return norm_out

        reduced = self.all_reduce(partial_in)
        from xengine_worker.kernels_dcu.dcu_ops import dcu_rmsnorm

        return dcu_rmsnorm(
            reduced,
            norm_weight,
            eps=eps,
            residual=residual_inout,
            out=norm_out,
            zero_centered=zero_centered,
            dcu_config=self.dcu_config,
        )

    def top2_argmax_merge(
        self,
        local_stats_u32: Any,
        out_tokens_i32: Any,
        out_logprob_bits_i32: Any,
        num_rows: int,
    ) -> bool:
        """Merge `[num_rows, 6]` uint32 local top2+LSE stats across TP ranks via HSW P2P."""
        if (
            self.world_size <= 1
            or not self.p2p_available
            or self._lib is None
            or num_rows <= 0
            or (num_rows * 24) > self.max_staging_bytes
        ):
            return False
        u32p = ctypes.POINTER(ctypes.c_uint32)
        i32p = ctypes.POINTER(ctypes.c_int32)
        stream_ptr = current_hip_stream_ptr(local_stats_u32.device)
        err = int(
            self._lib.raw.xengine_dcu_hsw_top2_argmax_merge(
                ctypes.cast(ctypes.c_void_p(int(local_stats_u32.data_ptr())), u32p),
                ctypes.cast(ctypes.c_void_p(int(out_tokens_i32.data_ptr())), i32p),
                ctypes.cast(ctypes.c_void_p(int(out_logprob_bits_i32.data_ptr())), i32p),
                self._peer_data_arr,
                self._peer_flag_arr,
                self.rank,
                self.world_size,
                int(num_rows),
                stream_ptr,
            )
        )
        if err != 0:
            raise RuntimeError(f"HSW top2_argmax_merge failed with hipError_t={err}")
        return True

    def all_gather(self, tensor: Any, out_list: list[Any] | None = None) -> list[Any]:
        """AllGather tensor across TP ranks via RCCL."""
        if self.world_size <= 1:
            return [tensor]
        import torch
        import torch.distributed as dist

        if out_list is None:
            out_list = [torch.empty_like(tensor) for _ in range(self.world_size)]
        dist.all_gather(out_list, tensor, group=self.tp_group)
        return out_list
