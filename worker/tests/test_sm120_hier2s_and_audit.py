"""CPU-runnable regression guards for SM120 dual-socket hier2s AllReduce, audit, and ragged verify."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.spec_decode import VerifiedSequence

WORKER_ROOT = Path(__file__).resolve().parents[1] / "xengine_worker"


def test_hier2s_forbids_legacy_fused_add_rmsnorm_in_source() -> None:
    """Static guard: `can_fuse_add_rmsnorm` MUST reject `self._dual_socket_hier` so
    dual-bank 5-peer `hier2s` and flat 8-peer `shm_v5_pxb_allreduce_add_rmsnorm` never
    share `control[]` / `done_flags` on the same communicator."""
    src = (WORKER_ROOT / "kernels_sm120" / "shm_allreduce.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "can_fuse_add_rmsnorm":
            found = True
            body_src = ast.get_source_segment(src, node) or ""
            assert "self._dual_socket_hier" in body_src, (
                "can_fuse_add_rmsnorm must gate off self._dual_socket_hier to prevent "
                "mixed-protocol sync deadlock"
            )
    assert found, "can_fuse_add_rmsnorm definition not found"


def test_hier2s_runtime_protocol_isolation_and_audit_routes() -> None:
    """When PyTorch is available, verify `HostMappedShmAllReduce` methods directly without GPUs."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_sm120.shm_allreduce import HostMappedShmAllReduce

    comm = object.__new__(HostMappedShmAllReduce)
    comm._use_shm_v5 = True
    comm._dual_socket_hier = True
    comm._pxb_enabled = False
    comm.blocks = 8
    comm.threads = 256
    comm.world_size = 8
    comm.one_shot_max_vecs = 131072

    # P0-2: legacy fused add_rmsnorm MUST be disabled under dual_socket_hier for every shape.
    for rows in (1, 2, 4, 8, 16, 32, 64, 512):
        x = torch.empty((rows, 2560), dtype=torch.bfloat16)
        assert comm.can_fuse_add_rmsnorm(x) is False

    # P1-3: audit descriptor must distinguish 2stage vs 3stage and blocks=4 vs blocks=32.
    cfg_1, exe_1 = comm.describe_allreduce_audit(1 * 2560)
    assert cfg_1 == "shm_v5_hier2s(dual_socket_non_p2p)"
    assert exe_1 == "shm_v5_hier2s_2stage(blocks=4,threads=512)"

    cfg_4, exe_4 = comm.describe_allreduce_audit(4 * 2560)
    assert exe_4 == "shm_v5_hier2s_2stage(blocks=4,threads=512)"

    cfg_8, exe_8 = comm.describe_allreduce_audit(8 * 2560)
    assert exe_8 == "shm_v5_hier2s_3stage(blocks=4,threads=512)"

    cfg_128, exe_128 = comm.describe_allreduce_audit(128 * 2560)
    assert exe_128 == "shm_v5_hier2s_3stage(blocks=4,threads=512)"

    cfg_512, exe_512 = comm.describe_allreduce_audit(512 * 2560)
    assert exe_512 == "shm_v5_hier2s_3stage(blocks=32,threads=512)"

    cfg_4096, exe_4096 = comm.describe_allreduce_audit(4096 * 2560)
    assert exe_4096 == "shm_v5_hier2s_3stage(blocks=32,threads=512)"

    # Verify ExecutionPathAuditor records both 2stage and 3stage distinctly.
    auditor = ExecutionPathAuditor(out_path="/tmp/test_hier2s_audit.json", rank=0, world_size=8)
    auditor.record_collective(
        op_name="all_reduce_decode",
        algo_configured=cfg_1,
        algo_executed=exe_1,
        payload_bytes=1 * 2560 * 2,
        is_fallback=False,
    )
    auditor.record_collective(
        op_name="all_reduce_decode",
        algo_configured=cfg_8,
        algo_executed=exe_8,
        payload_bytes=8 * 2560 * 2,
        is_fallback=False,
    )
    auditor.record_collective(
        op_name="all_reduce_prefill",
        algo_configured=cfg_4096,
        algo_executed=exe_4096,
        payload_bytes=4096 * 2560 * 2,
        is_fallback=False,
    )
    summary = auditor.build_report()
    algos = {c["algo_executed"] for c in summary["collective_routes"]}
    assert "shm_v5_hier2s_2stage(blocks=4,threads=512)" in algos
    assert "shm_v5_hier2s_3stage(blocks=4,threads=512)" in algos
    assert "shm_v5_hier2s_3stage(blocks=32,threads=512)" in algos


@pytest.mark.parametrize(
    "q_lens",
    [
        [1, 4],
        [1, 2, 3, 4],
        [1, 1, 1],
        [4, 1, 4, 2],
    ],
)
def test_ragged_verify_packing_and_rollback_invariants(q_lens: list[int]) -> None:
    """Verify ragged verify packing (`pos=4`, `dummy_slot`, compaction indices) and
    `padded_width` recurrent-state rollback conditions across all ragged patterns."""
    width = 4
    dummy_slot = 64
    num_seqs = len(q_lens)
    v_bucket = 1
    while v_bucket < num_seqs:
        v_bucket *= 2
    rows = v_bucket * width

    q_start = np.zeros(num_seqs + 1, dtype=np.int32)
    q_start[1:] = np.cumsum(q_lens)
    total_tokens = int(q_start[-1])

    tok_np = np.arange(100, 100 + total_tokens, dtype=np.int32)
    pos_np = np.zeros(total_tokens, dtype=np.int32)
    slot_np = np.zeros(total_tokens, dtype=np.int32)
    for s_idx, ql in enumerate(q_lens):
        beg = int(q_start[s_idx])
        # Start near KV page boundary (pos=15 -> 16) for odd sequences to stress page crossing.
        base_pos = 15 if (s_idx % 2 == 1) else 527
        pos_np[beg : beg + ql] = np.arange(base_pos, base_pos + ql, dtype=np.int32)
        slot_np[beg : beg + ql] = s_idx + 1

    # Mirror qwen4_sm120.py ragged packing.
    pad_tok = np.zeros(rows, dtype=np.int32)
    pad_pos = np.full(rows, 4, dtype=np.int32)
    pad_slot = np.full(rows, dummy_slot, dtype=np.int32)
    compact_idx = np.zeros(total_tokens, dtype=np.int64)
    cursor = 0
    for s_idx, ql in enumerate(q_lens):
        src_beg = int(q_start[s_idx])
        dst_beg = s_idx * width
        pad_tok[dst_beg : dst_beg + ql] = tok_np[src_beg : src_beg + ql]
        pad_pos[dst_beg : dst_beg + ql] = pos_np[src_beg : src_beg + ql]
        pad_slot[dst_beg : dst_beg + ql] = slot_np[src_beg : src_beg + ql]
        for rel in range(ql):
            compact_idx[cursor] = dst_beg + rel
            cursor += 1

    assert cursor == total_tokens
    # Compaction recovers the exact unpadded real token stream.
    assert np.array_equal(pad_tok[compact_idx], tok_np)
    assert np.array_equal(pad_pos[compact_idx], pos_np)
    assert np.array_equal(pad_slot[compact_idx], slot_np)

    # Every padded slot uses dummy_slot and pos=4 (non-zero, %4==0, <16).
    real_mask = np.zeros(rows, dtype=bool)
    real_mask[compact_idx] = True
    assert np.all(pad_slot[~real_mask] == dummy_slot)
    assert np.all(pad_pos[~real_mask] == 4)
    assert np.all((pad_pos[~real_mask] % 4) == 0)

    # Check rollback predicate for every possible acceptance length (1..ql):
    # - Whenever ql < width, num_accepted <= ql < width so rollback MUST trigger to scratch_slot[num_accepted-1].
    # - When ql == width and num_accepted == width (all accepted), rollback is skipped.
    # - When ql == width and num_accepted < width (partial/all rejected), rollback MUST trigger.
    for s_idx, ql in enumerate(q_lens):
        beg = int(q_start[s_idx])
        for n_acc in range(1, ql + 1):
            seq = VerifiedSequence(
                batch_index=s_idx,
                req_slot=s_idx + 1,
                rows=list(range(beg, beg + ql)),
                accepted_tokens=[100] * n_acc,
                accepted_logprobs_bits=[0] * n_acc,
            )
            should_skip = len(seq.accepted_tokens) <= 0 or len(seq.accepted_tokens) >= width
            if ql < width:
                assert should_skip is False, f"ql={ql} n_acc={n_acc} must roll back padded tail"
            else:
                assert should_skip == (n_acc == width)
            if not should_skip:
                scratch_rel = len(seq.accepted_tokens) - 1
                assert 0 <= scratch_rel < width - 1


def test_dockerfile_sm120_supports_native_b12x_and_dynamic_purelib() -> None:
    """Dockerfile.sm120 must auto-detect native b12x bases (e.g. vllm-openai:v0.35.0
    on Python 3.14) without hardcoding Python 3.12 site-packages paths."""
    dockerfile = (
        Path(__file__).resolve().parents[2] / "deploy" / "docker" / "Dockerfile.sm120"
    ).read_text(encoding="utf-8")
    assert "ARG APPLY_SM120_OVERLAY=auto" in dockerfile
    assert 'sysconfig.get_path("purelib")' in dockerfile
    assert "/usr/local/lib/python3.12/dist-packages" not in dockerfile
    assert 'python3 -c "import b12x"' in dockerfile
    assert "xe-server --help" in dockerfile
    assert 'ENTRYPOINT ["xe-server"]' in dockerfile
    assert "XENGINE_WORKER_ROOT=/opt/xengine/worker" in dockerfile
