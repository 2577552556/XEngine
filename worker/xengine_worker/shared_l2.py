# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Cross-node Shared Host DRAM L2 KV cache client (Mooncake RDMA + deterministic mock).

Executes `StepOpcode::KvTransfer` remote Shared L2 operations (`KV_TRANSFER_DIR_L2_PUT = 2`
and `KV_TRANSFER_DIR_L2_PULL = 3`) over SWA-skipped MLA + Indexer KV pages:
- Zero-copy RDMA via pre-registered pinned staging rings (`_put_ring` and `_pull_stage`).
- 8x cluster memory & RDMA bandwidth amplification on MLA models (`kv_replicated_across_tp=True`):
  only Rank 0 interacts with Mooncake; pulled pages are broadcast across local TP ranks via NCCL.
- Non-blocking background writer thread for `L2_PUT` so GPU forward never waits on network RTT.
- Zero `vllm` runtime dependency.
"""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import ctypes
from dataclasses import dataclass
import http.client
import json
import logging
import os
from pathlib import Path
import queue
import socket
import struct
import threading
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import quote, urlparse

import numpy as np

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist
else:
    try:
        import torch
        import torch.distributed as dist
    except ImportError:
        torch: Any = None
        dist: Any = None

_LOG = logging.getLogger(__name__)

KV_TRANSFER_DIR_L2_PUT: int = 2
KV_TRANSFER_DIR_L2_PULL: int = 3


def _detect_local_ip(master_addr: str) -> str:
    host = master_addr.split(":", 1)[0].strip()
    port = 50051
    if ":" in master_addr:
        try:
            port = int(master_addr.rsplit(":", 1)[1].strip())
        except ValueError:
            port = 50051
    if host:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect((host, port))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
        except OSError:
            _LOG.debug("UDP route probe to %s failed; falling back to hostname", master_addr)
        finally:
            sock.close()
    return socket.gethostbyname(socket.gethostname())


@dataclass(frozen=True)
class SharedL2Config:
    backend: str = ""
    master_addr: str = ""
    metadata_server: str = ""
    protocol: str = "rdma"
    rdma_devices: str = ""
    local_hostname: str = ""
    segment_mb: int = 4096
    local_buffer_mb: int = 512
    model_key: str = "default"
    min_pull_tokens: int = 512

    @property
    def is_enabled(self) -> bool:
        return bool(self.backend.strip())

    @classmethod
    def from_runtime_config(cls, runtime_config: Any) -> SharedL2Config:
        backend = str(getattr(runtime_config, "shared_l2_backend", "")).strip().lower()
        if not backend:
            return cls()
        return cls(
            backend=backend,
            master_addr=str(getattr(runtime_config, "shared_l2_master", "")).strip(),
            metadata_server=str(getattr(runtime_config, "shared_l2_metadata_server", "")).strip(),
            protocol=str(getattr(runtime_config, "shared_l2_protocol", "rdma")).strip().lower()
            or "rdma",
            rdma_devices=str(getattr(runtime_config, "shared_l2_rdma_devices", "")).strip(),
            local_hostname=str(getattr(runtime_config, "shared_l2_local_hostname", "")).strip(),
            segment_mb=int(getattr(runtime_config, "shared_l2_segment_mb", 4096)),
            local_buffer_mb=int(getattr(runtime_config, "shared_l2_local_buffer_mb", 512)),
            model_key=str(getattr(runtime_config, "shared_l2_model_key", "default")).strip()
            or "default",
            min_pull_tokens=int(getattr(runtime_config, "shared_l2_min_pull_tokens", 512)),
        )


class SharedL2Backend(Protocol):
    def register_buffer(self, ptr: int, size: int) -> None: ...

    def is_exist_batch(self, keys: list[str]) -> list[bool]: ...

    def put_batch_from_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]: ...

    def get_batch_into_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]: ...

    def close(self) -> None: ...


class MooncakeL2Backend:
    """Zero-copy RDMA/TCP backend over `mooncake.store.MooncakeDistributedStore`."""

    def __init__(self, config: SharedL2Config) -> None:
        from mooncake.store import MooncakeDistributedStore

        local_host = config.local_hostname or _detect_local_ip(config.master_addr)
        segment_bytes = max(0, int(config.segment_mb)) * 1024 * 1024
        local_buf_bytes = max(64, int(config.local_buffer_mb)) * 1024 * 1024
        self._store = MooncakeDistributedStore()
        rc = self._store.setup(
            local_host,
            config.metadata_server,
            segment_bytes,
            local_buf_bytes,
            config.protocol,
            config.rdma_devices,
            config.master_addr,
        )
        if rc != 0:
            raise RuntimeError(
                f"MooncakeDistributedStore.setup failed with rc={rc} "
                f"(local_host={local_host!r}, master={config.master_addr!r}, "
                f"metadata={config.metadata_server!r}, protocol={config.protocol!r})"
            )
        self._registered_ptrs: list[int] = []
        self._closed = False
        _LOG.info(
            "Connected MooncakeL2Backend: local=%s master=%s metadata=%s proto=%s "
            "segment_mb=%d local_buf_mb=%d rdma_devices=%r",
            local_host,
            config.master_addr,
            config.metadata_server,
            config.protocol,
            config.segment_mb,
            config.local_buffer_mb,
            config.rdma_devices,
        )

    def register_buffer(self, ptr: int, size: int) -> None:
        if size <= 0:
            return
        rc = self._store.register_buffer(int(ptr), int(size))
        if rc != 0:
            raise RuntimeError(f"MooncakeDistributedStore.register_buffer({ptr}, {size}) failed: rc={rc}")
        self._registered_ptrs.append(int(ptr))

    def is_exist_batch(self, keys: list[str]) -> list[bool]:
        if not keys:
            return []
        res = self._store.batch_is_exist(keys)
        return [int(v) == 1 for v in res]

    def put_batch_from_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        if not keys:
            return []
        res = self._store.batch_put_from(keys, ptrs, sizes)
        return [int(r) == 0 for r in res]

    def get_batch_into_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        if not keys:
            return []
        res = self._store.batch_get_into(keys, ptrs, sizes)
        return [int(r) > 0 for r in res]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for ptr in self._registered_ptrs:
            try:
                self._store.unregister_buffer(ptr)
            except Exception:
                _LOG.debug("Mooncake unregister_buffer(%s) failed during close", ptr, exc_info=True)
        self._registered_ptrs.clear()
        try:
            self._store.close()
        except Exception:
            _LOG.debug("Mooncake store.close() failed", exc_info=True)


class NebulaKvL2Backend:
    """Zero-dependency HTTP binary batch backend backed by Nebula's pure-Rust `crates/kv`.

    Speaks the compact little-endian batch wire protocol on `nebula serve kv`:
    - `POST /v1/kv/shared/{model_key}/exists`
    - `POST /v1/kv/shared/{model_key}/batch_put`
    - `POST /v1/kv/shared/{model_key}/batch_get`
    """

    def __init__(self, config: SharedL2Config, *, timeout_s: float = 10.0) -> None:
        raw_addr = config.master_addr.strip()
        if not raw_addr:
            raise ValueError(
                "XENGINE_SHARED_L2_MASTER must specify the Nebula KV server URL "
                "(e.g. 'http://10.0.0.1:9000' or '10.0.0.1:9000')"
            )
        if "://" not in raw_addr:
            raw_addr = f"http://{raw_addr}"
        parsed = urlparse(raw_addr)
        if not parsed.hostname:
            raise ValueError(f"Invalid Nebula KV master URL: {config.master_addr!r}")
        self._scheme = parsed.scheme.lower() or "http"
        self._host = parsed.hostname
        self._port = parsed.port or (443 if self._scheme == "https" else 80)
        self._base_path = parsed.path.rstrip("/")
        self._model_seg = quote(config.model_key or "default", safe="")
        self._instance_id = config.local_hostname or socket.gethostname()
        self._timeout_s = float(timeout_s)
        self._state_lock = threading.Lock()
        self._tls = threading.local()
        self._conns: set[http.client.HTTPConnection] = set()
        self._closed = False

    def _get_thread_conn(self) -> http.client.HTTPConnection:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            return conn
        if self._scheme == "https":
            conn = http.client.HTTPSConnection(
                self._host, self._port, timeout=self._timeout_s
            )
        else:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout_s)
        self._tls.conn = conn
        with self._state_lock:
            if self._closed:
                conn.close()
                raise OSError("NebulaKvL2Backend closed")
            self._conns.add(conn)
        return conn

    def _reset_thread_conn(self) -> None:
        conn: http.client.HTTPConnection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            self._tls.conn = None
            with self._state_lock:
                self._conns.discard(conn)
            with contextlib.suppress(Exception):
                conn.close()

    def _post(
        self, suffix: str, body: bytes | bytearray, content_type: str
    ) -> tuple[int, bytes]:
        if self._closed:
            return 503, b""
        path = f"{self._base_path}/v1/kv/shared/{self._model_seg}/{suffix}"
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
            "x-nebula-instance-id": self._instance_id,
        }
        for attempt in range(2):
            if self._closed:
                return 503, b""
            try:
                conn = self._get_thread_conn()
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                return int(resp.status), data
            except (http.client.HTTPException, OSError):
                self._reset_thread_conn()
                if attempt == 1:
                    _LOG.warning(
                        "NebulaKvL2Backend POST %s failed after reconnect",
                        path,
                        exc_info=True,
                    )
                    return 503, b""
        return 503, b""

    def register_buffer(self, ptr: int, size: int) -> None:
        _ = (ptr, size)

    def is_exist_batch(self, keys: list[str]) -> list[bool]:
        if not keys:
            return []
        payload = json.dumps({"keys": keys}).encode("utf-8")
        status, data = self._post("exists", payload, "application/json")
        if status != 200:
            return [False] * len(keys)
        try:
            parsed = json.loads(data.decode("utf-8"))
            exists = parsed.get("exists", [])
            if isinstance(exists, list) and len(exists) == len(keys):
                return [bool(x) for x in exists]
        except Exception:
            _LOG.debug("NebulaKvL2Backend failed to parse exists response", exc_info=True)
        return [False] * len(keys)

    def put_batch_from_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        if not keys:
            return []
        encoded_keys = [k.encode("utf-8") for k in keys]
        total_len = 4 + sum(2 + len(ek) + 4 + int(sz) for ek, sz in zip(encoded_keys, sizes, strict=True))
        buf = bytearray(total_len)
        struct.pack_into("<I", buf, 0, len(keys))
        cursor = 4
        for ek, ptr, sz in zip(encoded_keys, ptrs, sizes, strict=True):
            isz = int(sz)
            struct.pack_into("<H", buf, cursor, len(ek))
            cursor += 2
            buf[cursor : cursor + len(ek)] = ek
            cursor += len(ek)
            struct.pack_into("<I", buf, cursor, isz)
            cursor += 4
            if isz > 0:
                buf[cursor : cursor + isz] = (ctypes.c_char * isz).from_address(int(ptr))
                cursor += isz
        status, data = self._post("batch_put", buf, "application/octet-stream")
        if status != 200:
            return [False] * len(keys)
        try:
            parsed = json.loads(data.decode("utf-8"))
            stored = parsed.get("stored", [])
            if isinstance(stored, list) and len(stored) == len(keys):
                return [bool(x) for x in stored]
        except Exception:
            _LOG.debug("NebulaKvL2Backend failed to parse batch_put response", exc_info=True)
        return [False] * len(keys)

    def get_batch_into_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        if not keys:
            return []
        payload = json.dumps({"keys": keys}).encode("utf-8")
        status, data = self._post("batch_get", payload, "application/json")
        if status != 200 or len(data) < 4:
            return [False] * len(keys)
        (count,) = struct.unpack_from("<I", data, 0)
        if count != len(keys):
            return [False] * len(keys)
        cursor = 4
        out: list[bool] = []
        base_ptr = ctypes.cast(data, ctypes.c_void_p).value
        assert base_ptr is not None
        for ptr, sz in zip(ptrs, sizes, strict=True):
            if cursor + 5 > len(data):
                out.extend([False] * (len(keys) - len(out)))
                break
            found, dlen = struct.unpack_from("<BI", data, cursor)
            cursor += 5
            if cursor + dlen > len(data):
                out.extend([False] * (len(keys) - len(out)))
                break
            if found and dlen == int(sz):
                if dlen > 0:
                    ctypes.memmove(int(ptr), base_ptr + cursor, dlen)
                out.append(True)
            else:
                out.append(False)
            cursor += dlen
        return out

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            conns = list(self._conns)
            self._conns.clear()
        self._tls.conn = None
        for conn in conns:
            with contextlib.suppress(Exception):
                conn.close()


class FileMockL2Backend:
    """Deterministic directory-backed Shared L2 backend for CPU & multi-process tests."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._closed = False

    def _path_for(self, key: str) -> Path:
        safe = key.replace("/", "_").replace(":", "__")
        return self._root / f"{safe}.kvbin"

    def register_buffer(self, ptr: int, size: int) -> None:
        _ = (ptr, size)

    def is_exist_batch(self, keys: list[str]) -> list[bool]:
        return [self._path_for(k).is_file() for k in keys]

    def put_batch_from_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        out: list[bool] = []
        for k, ptr, sz in zip(keys, ptrs, sizes, strict=True):
            dst = self._path_for(k)
            tmp = dst.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
            data = ctypes.string_at(int(ptr), int(sz))
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            out.append(True)
        return out

    def get_batch_into_ptrs(self, keys: list[str], ptrs: list[int], sizes: list[int]) -> list[bool]:
        out: list[bool] = []
        for k, ptr, sz in zip(keys, ptrs, sizes, strict=True):
            src = self._path_for(k)
            if not src.is_file():
                out.append(False)
                continue
            data = src.read_bytes()
            if len(data) != int(sz):
                out.append(False)
                continue
            ctypes.memmove(int(ptr), data, int(sz))
            out.append(True)
        return out

    def close(self) -> None:
        self._closed = True


@dataclass(frozen=True)
class _SharedLayerSlice:
    gpu_flat: torch.Tensor  # [total_hbm_blocks, bytes_per_block], uint8
    offset: int
    bytes_per_block: int


class SharedL2KvClient:
    """Rank-0 deduplicated, zero-copy RDMA Shared L2 KV client with async write-through."""

    def __init__(
        self,
        kv_raw_buffers: Sequence[torch.Tensor],
        *,
        total_hbm_blocks: int,
        device: torch.device,
        rank: int,
        world_size: int,
        config: SharedL2Config,
        nccl_group: Any = None,
        kv_replicated_across_tp: bool = True,
        backend: SharedL2Backend | None = None,
    ) -> None:
        if total_hbm_blocks <= 0:
            raise ValueError(f"total_hbm_blocks must be > 0 (got {total_hbm_blocks})")
        self.total_hbm_blocks = int(total_hbm_blocks)
        self.device = device
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.nccl_group = nccl_group
        self.config = config
        self.kv_replicated_across_tp = bool(kv_replicated_across_tp)
        self.is_l2_owner: bool = (self.rank == 0) or (not self.kv_replicated_across_tp)

        self._layers: list[_SharedLayerSlice] = []
        offset = 0
        for idx, buf in enumerate(kv_raw_buffers):
            if buf.shape[0] % self.total_hbm_blocks != 0:
                raise ValueError(
                    f"SharedL2 KV buffer #{idx} dim0={buf.shape[0]} not divisible by "
                    f"total_hbm_blocks={self.total_hbm_blocks}"
                )
            if not buf.is_contiguous():
                raise ValueError(f"SharedL2 KV buffer #{idx} must be contiguous")
            flat = buf.view(torch.uint8).view(self.total_hbm_blocks, -1)
            bpb = int(flat.shape[1])
            self._layers.append(_SharedLayerSlice(gpu_flat=flat, offset=offset, bytes_per_block=bpb))
            offset += bpb

        self.bytes_per_block: int = offset
        self._is_cuda = device.type == "cuda" and torch.cuda.is_available()
        self._copy_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if self._is_cuda else None
        )
        self._backend: SharedL2Backend | None = None
        self._put_ring: torch.Tensor | None = None
        self._pull_stage: torch.Tensor | None = None
        self._free_put_slots: queue.SimpleQueue[int] = queue.SimpleQueue()
        self._put_queue: queue.Queue[tuple[list[str], list[int], Any] | None] = queue.Queue()
        self._writer_thread: threading.Thread | None = None
        self._closed = False

        self.put_blocks: int = 0
        self.dropped_put_blocks: int = 0
        self.pull_blocks: int = 0
        self.pull_probes: int = 0

        if self.is_l2_owner and self.bytes_per_block > 0:
            if backend is not None:
                self._backend = backend
            elif config.backend in ("nebula_kv", "nebula"):
                self._backend = NebulaKvL2Backend(config)
            elif config.backend == "mooncake":
                self._backend = MooncakeL2Backend(config)
            elif config.backend == "file_mock":
                self._backend = FileMockL2Backend(config.master_addr)
            else:
                raise ValueError(f"Unsupported shared_l2 backend={config.backend!r}")

            max_buf_bytes = max(64, int(config.local_buffer_mb)) * 1024 * 1024
            put_slots = min(128, max(16, (max_buf_bytes // 2) // max(1, self.bytes_per_block)))
            pull_slots = min(128, max(16, (max_buf_bytes // 2) // max(1, self.bytes_per_block)))
            self._put_ring = torch.empty(
                (put_slots, self.bytes_per_block),
                dtype=torch.uint8,
                pin_memory=self._is_cuda,
            )
            self._pull_stage = torch.empty(
                (pull_slots, self.bytes_per_block),
                dtype=torch.uint8,
                pin_memory=self._is_cuda,
            )
            self._backend.register_buffer(int(self._put_ring.data_ptr()), int(self._put_ring.numel()))
            self._backend.register_buffer(int(self._pull_stage.data_ptr()), int(self._pull_stage.numel()))
            for s in range(put_slots):
                self._free_put_slots.put(s)
            self._writer_thread = threading.Thread(
                target=self._put_worker_loop,
                name=f"xengine-shared-l2-put-r{self.rank}",
                daemon=True,
            )
            self._writer_thread.start()

        _LOG.info(
            "Initialized SharedL2KvClient: rank=%d/%d owner=%s backend=%s bytes_per_block=%d "
            "model_key=%r kv_replicated=%s",
            self.rank,
            self.world_size,
            self.is_l2_owner,
            config.backend,
            self.bytes_per_block,
            config.model_key,
            self.kv_replicated_across_tp,
        )

    def _full_key(self, hex_key: str) -> str:
        if self.kv_replicated_across_tp:
            return f"{self.config.model_key}:{hex_key}"
        return f"{self.config.model_key}:r{self.rank}:{hex_key}"

    def _put_worker_loop(self) -> None:
        assert self._backend is not None and self._put_ring is not None
        base_ptr = int(self._put_ring.data_ptr())
        bpb = self.bytes_per_block
        while True:
            item = self._put_queue.get()
            if item is None:
                self._put_queue.task_done()
                break
            keys, slots, ev = item
            try:
                if ev is not None:
                    ev.synchronize()
                ptrs = [base_ptr + s * bpb for s in slots]
                sizes = [bpb] * len(slots)
                ok_flags = self._backend.put_batch_from_ptrs(keys, ptrs, sizes)
                self.put_blocks += sum(1 for ok in ok_flags if ok)
            except Exception:
                _LOG.warning("SharedL2 async put batch failed (len=%d)", len(keys), exc_info=True)
            finally:
                for s in slots:
                    self._free_put_slots.put(s)
                self._put_queue.task_done()

    def enqueue_put(self, hbm_page_ids: Sequence[int], hex_keys: Sequence[str]) -> int:
        """Asynchronously copy committed HBM KV pages into pinned staging and push to Shared L2."""
        if not self.is_l2_owner or self._backend is None or self._put_ring is None:
            return 0
        if not hbm_page_ids or not hex_keys or not self._layers:
            return 0
        count = min(len(hbm_page_ids), len(hex_keys))
        slots: list[int] = []
        pages: list[int] = []
        keys: list[str] = []
        for i in range(count):
            pid = int(hbm_page_ids[i])
            if not (0 <= pid < self.total_hbm_blocks):
                raise ValueError(f"SharedL2 put hbm_page_id={pid} out of bounds [0, {self.total_hbm_blocks})")
            try:
                slot = self._free_put_slots.get_nowait()
            except queue.Empty:
                self.dropped_put_blocks += count - i
                break
            slots.append(slot)
            pages.append(pid)
            keys.append(self._full_key(hex_keys[i]))

        if not slots:
            return 0

        copy_done_ev: Any = None
        if self._copy_stream is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            self._copy_stream.wait_stream(compute_stream)
            with torch.cuda.stream(self._copy_stream):
                for pid, slot in zip(pages, slots, strict=True):
                    dst_row = self._put_ring[slot]
                    for layer in self._layers:
                        dst_row[layer.offset : layer.offset + layer.bytes_per_block].copy_(
                            layer.gpu_flat[pid], non_blocking=True
                        )
                copy_done_ev = torch.cuda.Event()
                copy_done_ev.record(self._copy_stream)
        else:
            for pid, slot in zip(pages, slots, strict=True):
                dst_row = self._put_ring[slot]
                for layer in self._layers:
                    dst_row[layer.offset : layer.offset + layer.bytes_per_block].copy_(
                        layer.gpu_flat[pid], non_blocking=False
                    )

        self._put_queue.put((keys, slots, copy_done_ev))
        return len(slots)

    def flush_puts(self) -> None:
        """Wait for all queued background puts to finish writing to the Shared L2 backend."""
        if self._writer_thread is not None:
            self._put_queue.join()

    def pull_prefix_into_hbm(
        self,
        hbm_page_ids: Sequence[int],
        hex_keys: Sequence[str],
        *,
        hbm_matched_blocks: int = 0,
        swa_skip_replay_blocks: int = 0,
    ) -> int:
        """Probe Shared L2 for longest contiguous prefix, pull over RDMA, and broadcast across TP."""
        count = min(len(hbm_page_ids), len(hex_keys))
        if count <= 0 or not self._layers:
            return 0
        self.pull_probes += 1
        pulled = 0

        if self.is_l2_owner and self._backend is not None and self._pull_stage is not None:
            full_keys = [self._full_key(hex_keys[i]) for i in range(count)]
            exists = self._backend.is_exist_batch(full_keys)
            avail = 0
            for flag in exists:
                if flag:
                    avail += 1
                else:
                    break
            if swa_skip_replay_blocks > 0 and (hbm_matched_blocks + avail) <= swa_skip_replay_blocks:
                avail = 0

            if avail > 0:
                stage = self._pull_stage
                stage_slots = int(stage.shape[0])
                base_ptr = int(stage.data_ptr())
                bpb = self.bytes_per_block
                pulled_ok = 0
                for start in range(0, avail, stage_slots):
                    chunk_len = min(stage_slots, avail - start)
                    chunk_keys = full_keys[start : start + chunk_len]
                    ptrs = [base_ptr + j * bpb for j in range(chunk_len)]
                    sizes = [bpb] * chunk_len
                    ok_flags = self._backend.get_batch_into_ptrs(chunk_keys, ptrs, sizes)
                    contig = 0
                    for ok in ok_flags:
                        if ok:
                            contig += 1
                        else:
                            break
                    if contig > 0:
                        if self._copy_stream is not None:
                            compute_stream = torch.cuda.current_stream(self.device)
                            self._copy_stream.wait_stream(compute_stream)
                            with torch.cuda.stream(self._copy_stream):
                                for j in range(contig):
                                    pid = int(hbm_page_ids[start + j])
                                    src_row = stage[j]
                                    for layer in self._layers:
                                        layer.gpu_flat[pid].copy_(
                                            src_row[layer.offset : layer.offset + layer.bytes_per_block],
                                            non_blocking=True,
                                        )
                            compute_stream.wait_stream(self._copy_stream)
                        else:
                            for j in range(contig):
                                pid = int(hbm_page_ids[start + j])
                                src_row = stage[j]
                                for layer in self._layers:
                                    layer.gpu_flat[pid].copy_(
                                        src_row[layer.offset : layer.offset + layer.bytes_per_block],
                                        non_blocking=False,
                                    )
                        pulled_ok += contig
                    if contig < chunk_len:
                        break
                pulled = pulled_ok

        if self.world_size > 1 and self.kv_replicated_across_tp and dist.is_initialized():
            pulled_t = torch.tensor([pulled], dtype=torch.int32, device=self.device)
            dist.broadcast(pulled_t, src=0, group=self.nccl_group)
            pulled = int(pulled_t.item())
            if pulled > 0:
                chunk_cap = min(32, pulled)
                bcast_buf = torch.empty(
                    (chunk_cap, self.bytes_per_block),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for start in range(0, pulled, chunk_cap):
                    n_c = min(chunk_cap, pulled - start)
                    view = bcast_buf[:n_c]
                    if self.rank == 0:
                        for j in range(n_c):
                            pid = int(hbm_page_ids[start + j])
                            dst_row = view[j]
                            for layer in self._layers:
                                dst_row[layer.offset : layer.offset + layer.bytes_per_block].copy_(
                                    layer.gpu_flat[pid]
                                )
                    dist.broadcast(view, src=0, group=self.nccl_group)
                    if self.rank != 0:
                        for j in range(n_c):
                            pid = int(hbm_page_ids[start + j])
                            src_row = view[j]
                            for layer in self._layers:
                                layer.gpu_flat[pid].copy_(
                                    src_row[layer.offset : layer.offset + layer.bytes_per_block]
                                )

        self.pull_blocks += pulled
        return pulled

    def execute_manifest_op(
        self,
        hbm_page_ids: np.ndarray,
        direction: int,
        count: int,
        manifest_path: str,
    ) -> int:
        """Dispatch one `L2_PUT` or `L2_PULL` transfer using the staged JSON manifest."""
        if count <= 0 or not manifest_path:
            return 0
        payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        keys = payload.get("keys", [])
        pages = [int(hbm_page_ids[i]) for i in range(count)]
        if direction == KV_TRANSFER_DIR_L2_PUT:
            return self.enqueue_put(pages, keys)
        if direction == KV_TRANSFER_DIR_L2_PULL:
            return self.pull_prefix_into_hbm(
                pages,
                keys,
                hbm_matched_blocks=int(payload.get("hbm_matched_blocks", 0)),
                swa_skip_replay_blocks=int(payload.get("swa_skip_replay_blocks", 0)),
            )
        raise ValueError(f"Unsupported SharedL2 direction={direction}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._writer_thread is not None:
            self._put_queue.put(None)
            self._writer_thread.join(timeout=5.0)
            self._writer_thread = None
        if self._backend is not None:
            self._backend.close()
            self._backend = None
