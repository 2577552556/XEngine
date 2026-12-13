# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic unit tests for cross-node Shared L2 KV (`shared_l2.py`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest


def test_shared_l2_module_has_zero_vllm_imports() -> None:
    path = Path(__file__).resolve().parents[1] / "xengine_worker" / "shared_l2.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vllm" or alias.name.startswith("vllm."):
                    offenders.append(f"{path.name}:L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "vllm" or mod.startswith("vllm."):
                offenders.append(f"{path.name}:L{node.lineno}: from {mod} import ...")
    assert not offenders, (
        "[SHARED-L2-NO-VLLM] shared_l2.py must never import vllm | "
        "why: Shared L2 client must stay standalone across all backends | "
        f"Fix: remove {offenders}"
    )


def test_shared_l2_put_and_remote_pull_exact_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import numpy as np

    from xengine_worker.shared_l2 import (
        KV_TRANSFER_DIR_L2_PULL,
        KV_TRANSFER_DIR_L2_PUT,
        SharedL2Config,
        SharedL2KvClient,
    )

    cfg = SharedL2Config(
        backend="file_mock",
        master_addr=str(tmp_path / "l2_pool"),
        model_key="dsv41:b128:mla_noswa",
        local_buffer_mb=64,
    )
    # Two simulated nodes with 2 KV buffers each (MLA latent + Indexer K), 8 HBM pages.
    torch.manual_seed(7)
    node_a_mla = torch.randn((8, 16, 32), dtype=torch.bfloat16)
    node_a_idx = torch.randn((8, 16, 8), dtype=torch.bfloat16)
    node_b_mla = torch.zeros_like(node_a_mla)
    node_b_idx = torch.zeros_like(node_a_idx)

    client_a = SharedL2KvClient(
        [node_a_mla, node_a_idx],
        total_hbm_blocks=8,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        config=cfg,
    )
    client_b = SharedL2KvClient(
        [node_b_mla, node_b_idx],
        total_hbm_blocks=8,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        config=cfg,
    )
    try:
        # Node A asynchronously publishes pages 1, 2, 3 via manifest op.
        put_manifest = tmp_path / "put.json"
        put_manifest.write_text(
            json.dumps({"op": "put", "keys": ["aaaa0001", "aaaa0002", "aaaa0003"]}),
            encoding="utf-8",
        )
        enqueued = client_a.execute_manifest_op(
            np.array([1, 2, 3], dtype=np.int32),
            KV_TRANSFER_DIR_L2_PUT,
            3,
            str(put_manifest),
        )
        assert enqueued == 3
        client_a.flush_puts()
        assert client_a.put_blocks == 3

        # Node B probes 4 keys where key #4 is missing -> pulls exact contiguous prefix of 3 pages.
        pull_manifest = tmp_path / "pull.json"
        pull_manifest.write_text(
            json.dumps(
                {
                    "op": "pull",
                    "hbm_matched_blocks": 0,
                    "swa_skip_replay_blocks": 1,
                    "keys": ["aaaa0001", "aaaa0002", "aaaa0003", "missing04"],
                }
            ),
            encoding="utf-8",
        )
        pulled = client_b.execute_manifest_op(
            np.array([4, 5, 6, 7], dtype=np.int32),
            KV_TRANSFER_DIR_L2_PULL,
            4,
            str(pull_manifest),
        )
        assert pulled == 3
        assert torch.equal(node_b_mla[4], node_a_mla[1])
        assert torch.equal(node_b_mla[5], node_a_mla[2])
        assert torch.equal(node_b_mla[6], node_a_mla[3])
        assert torch.equal(node_b_idx[4], node_a_idx[1])
        assert torch.equal(node_b_idx[5], node_a_idx[2])
        assert torch.equal(node_b_idx[6], node_a_idx[3])
        assert torch.equal(node_b_mla[7], torch.zeros_like(node_b_mla[7]))

        # SWA-skip guard: only 1 matching block with hbm_matched=0 and swa_skip_replay=1 -> 0 pull.
        short_manifest = tmp_path / "pull_short.json"
        short_manifest.write_text(
            json.dumps(
                {
                    "op": "pull",
                    "hbm_matched_blocks": 0,
                    "swa_skip_replay_blocks": 1,
                    "keys": ["aaaa0001", "missing02"],
                }
            ),
            encoding="utf-8",
        )
        assert (
            client_b.execute_manifest_op(
                np.array([0, 1], dtype=np.int32),
                KV_TRANSFER_DIR_L2_PULL,
                2,
                str(short_manifest),
            )
            == 0
        )
    finally:
        client_a.close()
        client_b.close()


def test_nebula_kv_l2_backend_http_batch_roundtrip(tmp_path: Path) -> None:
    """Verify zero-dependency NebulaKvL2Backend speaks the exact Nebula crates/kv wire protocol."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import struct
    import threading

    store: dict[str, bytes] = {}
    store_lock = threading.Lock()

    class _MockNebulaKvHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path.endswith("/batch_put"):
                (count,) = struct.unpack_from("<I", body, 0)
                cur = 4
                stored: list[bool] = []
                with store_lock:
                    for _ in range(count):
                        (klen,) = struct.unpack_from("<H", body, cur)
                        cur += 2
                        key = body[cur : cur + klen].decode("utf-8")
                        cur += klen
                        (dlen,) = struct.unpack_from("<I", body, cur)
                        cur += 4
                        store[key] = body[cur : cur + dlen]
                        cur += dlen
                        stored.append(True)
                resp = json.dumps({"stored": stored}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            elif self.path.endswith("/exists"):
                keys = json.loads(body.decode("utf-8"))["keys"]
                with store_lock:
                    exists = [k in store for k in keys]
                resp = json.dumps({"exists": exists}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            elif self.path.endswith("/batch_get"):
                keys = json.loads(body.decode("utf-8"))["keys"]
                out = bytearray(struct.pack("<I", len(keys)))
                with store_lock:
                    for k in keys:
                        blob = store.get(k)
                        if blob is not None:
                            out.extend(struct.pack("<BI", 1, len(blob)))
                            out.extend(blob)
                        else:
                            out.extend(struct.pack("<BI", 0, 0))
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)
            else:
                self.send_response(404)
                self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockNebulaKvHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    import ctypes

    from xengine_worker.shared_l2 import NebulaKvL2Backend, SharedL2Config

    cfg = SharedL2Config(
        backend="nebula_kv",
        master_addr=f"http://127.0.0.1:{port}",
        model_key="dsv41",
    )
    backend_a = NebulaKvL2Backend(cfg)
    backend_b = NebulaKvL2Backend(cfg)
    try:
        src1 = ctypes.create_string_buffer(b"kv-block-alpha-0123456789abcdef!", 32)
        src2 = ctypes.create_string_buffer(b"kv-block-beta--fedcba9876543210!", 32)
        stored = backend_a.put_batch_from_ptrs(
            ["k1", "k2"],
            [ctypes.addressof(src1), ctypes.addressof(src2)],
            [32, 32],
        )
        assert stored == [True, True]

        assert backend_b.is_exist_batch(["k1", "k_missing", "k2"]) == [True, False, True]

        dst1 = ctypes.create_string_buffer(32)
        dst_miss = ctypes.create_string_buffer(32)
        dst2 = ctypes.create_string_buffer(32)
        got = backend_b.get_batch_into_ptrs(
            ["k1", "k_missing", "k2"],
            [ctypes.addressof(dst1), ctypes.addressof(dst_miss), ctypes.addressof(dst2)],
            [32, 32, 32],
        )
        assert got == [True, False, True]
        assert dst1.raw == src1.raw
        assert dst2.raw == src2.raw
        assert dst_miss.raw == b"\x00" * 32

        # Concurrent writer + reader on the same NebulaKvL2Backend must use
        # independent thread-local connections without deadlocking or failing.
        errors: list[BaseException] = []

        def _bg_put() -> None:
            try:
                for i in range(4):
                    res = backend_a.put_batch_from_ptrs(
                        [f"bg_{i}"],
                        [ctypes.addressof(src1)],
                        [32],
                    )
                    assert res == [True]
            except BaseException as exc:
                errors.append(exc)

        wt = threading.Thread(target=_bg_put)
        wt.start()
        for _ in range(4):
            assert backend_a.is_exist_batch(["k1", "k2"]) == [True, True]
        wt.join(timeout=5.0)
        assert not wt.is_alive()
        assert not errors
    finally:
        backend_a.close()
        backend_b.close()
        srv.shutdown()
        srv.server_close()
