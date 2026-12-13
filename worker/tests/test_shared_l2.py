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
