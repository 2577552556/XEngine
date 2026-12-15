"""8-GPU SM120 regression suite for PR #301:
1. P0-2: 1000-step alternating dual-socket `hier2s` (Bank-0/Bank-1, 2stage/3stage) +
   `all_reduce_add_rmsnorm` stress test on the same communicator (verifying zero deadlock).
2. P1-1: `hier2s` BF16 numerical accuracy on normal, high-cancellation, and mixed-scale inputs
   compared against FP32 reference and NCCL BF16 AllReduce.
3. P1-2: `Qwen4StepRunner` ragged `verify_graphs` vs eager parity on real prompts across
   `[1,4]`, `[1,2,3,4]`, `[1,1,1]`, `[4,1,4,2]`, all-accept & all-reject rollback, KV page
   boundary crossing (`15 -> 16`), and consecutive multi-batch + 4 follow-up decode steps.

Run on an 8x SM120 host inside the PyTorch/GPU container:
  torchrun --nproc_per_node=8 worker/tests/phase2/test_qwen4_sm120_pr301_regressions.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist


def _run_hier2s_alternating_stress_and_precision(
    rank: int, world_size: int, nccl_group: dist.ProcessGroup
) -> None:
    from xengine_worker.kernels_sm120.shm_allreduce import HostMappedShmAllReduce

    device = torch.device("cuda", rank)
    ar = HostMappedShmAllReduce(
        name=f"pr301_stress_{os.getppid()}",
        rank=rank,
        world_size=world_size,
        capacity_elements=4096 * 2560,
        blocks=8,
        threads=256,
        exchange_group=dist.group.WORLD,
        enable_pxb_p2p=False,
    )
    try:
        assert ar.dual_socket_hier is True, "expected dual-socket non-P2P 8-GPU topology"
        for r in (1, 2, 4, 8, 16, 32, 128, 512):
            assert (
                ar.can_fuse_add_rmsnorm(torch.empty((r, 2560), dtype=torch.bfloat16, device=device))
                is False
            )

        shapes = (1, 2, 4, 8, 16, 32, 64, 128, 170, 512, 2048, 4096)
        bufs = {r: torch.randn((r, 2560), dtype=torch.bfloat16, device=device) * 0.1 for r in shapes}
        outs = {r: torch.empty_like(bufs[r]) for r in shapes}
        weight = torch.zeros(2560, dtype=torch.bfloat16, device=device)

        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        for step in range(1000):
            r = shapes[step % len(shapes)]
            if step % 5 == 0 and r <= 128:
                res = torch.ones((r, 2560), dtype=torch.bfloat16, device=device) * 0.25
                normed = torch.empty_like(res)
                ar.all_reduce_add_rmsnorm(
                    bufs[r], res, weight, normed_out=normed, eps=1e-6, zero_centered=True
                )
            else:
                ar.all_reduce(bufs[r], output=outs[r])
        torch.cuda.synchronize()
        dist.barrier()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if rank == 0:
            print(
                f"[PASS P0-2] 1000-step alternating hier2s (Bank-0/Bank-1 + all_reduce_add_rmsnorm) "
                f"completed with 0 deadlocks in {elapsed_ms:.1f} ms",
                flush=True,
            )

        # Also create an isolated clean communicator configured exclusively for flat 8-way
        # FP32-accumulated `shm_v5` (the approved non-hierarchical incumbent) for direct
        # numerical comparison without ever mixing sync protocols on the same communicator.
        ar_flat = HostMappedShmAllReduce(
            name=f"pr301_flat_{os.getppid()}",
            rank=rank,
            world_size=world_size,
            capacity_elements=4096 * 2560,
            blocks=8,
            threads=256,
            exchange_group=dist.group.WORLD,
            enable_pxb_p2p=False,
            enable_dual_socket_hier=False,
        )
        assert ar_flat.dual_socket_hier is False
        try:
            torch.manual_seed(1234 + rank)
            cases = [
                ("normal_b1", torch.randn((1, 2560), dtype=torch.bfloat16, device=device)),
                ("normal_b32", torch.randn((32, 2560), dtype=torch.bfloat16, device=device)),
                ("normal_t512", torch.randn((512, 2560), dtype=torch.bfloat16, device=device)),
                (
                    "high_cancel_b8",
                    torch.full(
                        (8, 2560),
                        250.0 if rank < 4 else -250.0,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    + torch.randn((8, 2560), dtype=torch.bfloat16, device=device) * 0.5,
                ),
                (
                    "mixed_scale_b16",
                    torch.full(
                        (16, 2560),
                        128.0 if rank == 0 else (-128.0 if rank == 4 else 0.0625 * (rank + 1)),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                ),
            ]
            for label, x in cases:
                y_hier = torch.empty_like(x)
                ar.all_reduce(x, output=y_hier)

                y_flat = torch.empty_like(x)
                ar_flat.all_reduce(x, output=y_flat)

                y_nccl = x.clone()
                dist.all_reduce(y_nccl, group=nccl_group)

                y_fp32 = x.float()
                dist.all_reduce(y_fp32, group=nccl_group)
                ref_bf16 = y_fp32.to(torch.bfloat16)

                hier_abs = (y_hier.float() - y_fp32).abs()
                flat_abs = (y_flat.float() - y_fp32).abs()
                nccl_abs = (y_nccl.float() - y_fp32).abs()
                hier_max_abs = float(hier_abs.max().item())
                hier_mean_abs = float(hier_abs.mean().item())
                flat_max_abs = float(flat_abs.max().item())
                nccl_max_abs = float(nccl_abs.max().item())
                hier_cos = float(
                    torch.nn.functional.cosine_similarity(
                        y_hier.float().reshape(-1), y_fp32.reshape(-1), dim=0
                    ).item()
                )
                nccl_cos = float(
                    torch.nn.functional.cosine_similarity(
                        y_nccl.float().reshape(-1), y_fp32.reshape(-1), dim=0
                    ).item()
                )
                gathered_y = [torch.empty_like(y_hier) for _ in range(world_size)]
                dist.all_gather(gathered_y, y_hier, group=nccl_group)
                for r_i in range(1, world_size):
                    assert torch.equal(gathered_y[r_i], gathered_y[0]), (
                        f"{label}: TP rank divergence!"
                    )

                # Explicit numerical admission gates for every case (not only normal inputs):
                # 1. `hier2s` performs 1 intermediate BF16 rounding (4-way FP32 intra-socket ->
                #    BF16 -> partner sum), so it must always remain at least as accurate as the
                #    7-rounding NCCL RING BF16 incumbent AND within tight theoretical ULP bounds.
                # 2. `flat shm_v5` (8-way FP32) must stay within 1 final BF16 ULP of `y_fp32`.
                assert hier_max_abs <= nccl_max_abs + 1e-3, (
                    f"{label}: hier2s err {hier_max_abs} worse than NCCL BF16 {nccl_max_abs}"
                )
                if "normal" in label:
                    assert hier_cos > 0.9999, f"{label}: low cosine {hier_cos}"
                    assert hier_max_abs <= 0.1, f"{label}: excessive max abs err {hier_max_abs}"
                    assert flat_max_abs <= 0.0625, f"{label}: flat incumbent err {flat_max_abs}"
                elif label == "high_cancel_b8":
                    # Each socket sums near +/-1000.0 (BF16 ULP=8.0, max half-ULP rounding=4.0/half).
                    assert hier_max_abs <= 8.0, f"{label}: max abs err {hier_max_abs} > 8.0"
                    assert hier_mean_abs <= 3.0, f"{label}: mean abs err {hier_mean_abs} > 3.0"
                    assert flat_max_abs <= 0.0625, f"{label}: flat incumbent err {flat_max_abs}"
                elif label == "mixed_scale_b16":
                    # Half-0 rounds 128.5625 -> 129.0 (+0.4375), Half-1 rounds -126.6875 -> -126.5 (+0.1875);
                    # exact theoretical error is 0.625 vs FP32 1.875 (NCCL BF16 reaches 1.0625, cos=0.957).
                    assert hier_cos > 0.9999, f"{label}: low cosine {hier_cos}"
                    assert hier_cos >= nccl_cos, f"{label}: hier cos {hier_cos} < nccl {nccl_cos}"
                    assert hier_max_abs <= 0.75, f"{label}: max abs err {hier_max_abs} > 0.75"
                    assert flat_max_abs <= 0.03125, f"{label}: flat incumbent err {flat_max_abs}"
                else:
                    raise AssertionError(f"Unhandled precision test label: {label}")

                if rank == 0:
                    print(
                        f"[PASS P1-1] {label:16s} | hier_err={hier_max_abs:.4f} "
                        f"(mean={hier_mean_abs:.4f}, cos={hier_cos:.6f}) "
                        f"vs flat_err={flat_max_abs:.4f} vs nccl_err={nccl_max_abs:.4f} "
                        f"(cos={nccl_cos:.6f}) | "
                        f"exact_vs_ref={float((y_hier == ref_bf16).float().mean().item()) * 100:.1f}%",
                        flush=True,
                    )
        finally:
            ar_flat.close()
    finally:
        ar.close()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if float(af.norm().item()) == 0.0 and float(bf.norm().item()) == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _run_ragged_verify_parity_e2e(
    rank: int, world_size: int, model_dir: str, init_file: str
) -> None:
    """P1-2: Run real Qwen4StepRunner on Qwen3.8-Flash-Next-NVFP4 comparing ragged
    `verify_graphs` vs eager forward across all 7 reviewer scenarios + 4 follow-up decode steps."""
    from tokenizers import Tokenizer

    from xengine_worker.env_config import WorkerRuntimeConfig
    from xengine_worker.models.qwen4_sm120 import Qwen4StepRunner
    from xengine_worker.shm_bridge import STEP_FLAG_DECODE_ONLY, StepHeader

    class _FakeStepPlanView:
        def __init__(
            self,
            *,
            token_ids: np.ndarray,
            positions: np.ndarray,
            req_slot_ids: np.ndarray,
            seq_lens: np.ndarray,
            query_start_loc: np.ndarray,
            page_table: np.ndarray,
            sample_rows: np.ndarray,
        ) -> None:
            self._tok = token_ids.astype(np.int32)
            self._pos = positions.astype(np.int32)
            self._slot = req_slot_ids.astype(np.int32)
            self._seqlens = seq_lens.astype(np.int32)
            self._qsl = query_start_loc.astype(np.int32)
            self._pt = page_table.astype(np.int32)
            self._srows = sample_rows.astype(np.int32)

        def token_ids(self, n: int) -> np.ndarray:
            return self._tok[:n]

        def positions(self, n: int) -> np.ndarray:
            return self._pos[:n]

        def req_slot_ids(self, n: int) -> np.ndarray:
            return self._slot[:n]

        def seq_lens(self, n: int) -> np.ndarray:
            return self._seqlens[:n]

        def query_start_loc(self, n: int) -> np.ndarray:
            return self._qsl[:n]

        def global_kv_page_table(self, n: int) -> np.ndarray:
            return self._pt[:n]

        def sample_row_indices(self, n: int) -> np.ndarray:
            return self._srows[:n]

    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    # Deterministic high-confidence prompts truncated to exact length 15 so verify crosses
    # the 16-token KV page boundary (`pos=15 -> 16`)!
    raw_prompts = [
        "Count in order: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,",
        "The alphabet in order: A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R,",
        "Even numbers in order: 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,",
        "Months of the year: January, February, March, April, May, June, July, August, September, October,",
    ]
    prompt_ids = [np.array(tok.encode(p).ids[:15], dtype=np.int32) for p in raw_prompts]
    assert all(len(p) == 15 for p in prompt_ids)

    cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_BACKEND": "sm120",
            "XENGINE_SPEC_METHOD": "mtp",
            "XENGINE_NUM_SPEC_TOKENS": "3",
            "XENGINE_MAX_MODEL_LEN": "2048",
            "XENGINE_DISABLE_VISION": "1",
        }
    )
    fake_bridge = SimpleNamespace(
        superblock=SimpleNamespace(
            geometry=SimpleNamespace(
                world_size=world_size,
                page_block_tokens=16,
                max_seqs=16,
                max_step_tokens=2048,
                max_pages_per_seq=128,
            )
        )
    )
    runner = Qwen4StepRunner(
        model_dir=Path(model_dir),
        rank=rank,
        bridge=fake_bridge,
        dist_init_file=init_file,
        allreduce_name=f"pr301_ragged_{os.getppid()}",
        allreduce_blocks=8,
        allreduce_threads=256,
        num_kv_pages=512,
        runtime_config=cfg,
    )
    assert runner.spec_method == "mtp" and len(runner.verify_graphs) > 0
    if rank == 0:
        print(
            f"[INFO P1-2] Qwen4StepRunner READY (verify_graphs={sorted(runner.verify_graphs.keys())})",
            flush=True,
        )

    failures: list[str] = []
    try:
        max_pages = runner.max_pages_per_seq
        pt = np.zeros((16, max_pages), dtype=np.int32)
        for s in range(1, 9):
            pt[s, :16] = np.arange(s * 16, (s + 1) * 16, dtype=np.int32)

        def run_sequence_scenario(
            use_verify_graph: bool,
            q_lens_batches: list[list[int]],
            *,
            use_real_drafts: bool = False,
        ) -> tuple[list[list[tuple[int, list[int]]]], dict[str, torch.Tensor]]:
            runner._reset_runtime_states()
            saved_vg = runner.verify_graphs
            if not use_verify_graph:
                runner.verify_graphs = {}
            step_id = 1
            trace: list[list[tuple[int, list[int]]]] = []
            try:
                n_seqs = 4
                start_len = 15
                toks_list, pos_list, slot_list = [], [], []
                qsl = [0]
                srows = []
                for s_i in range(n_seqs):
                    slot = s_i + 1
                    toks_list.append(prompt_ids[s_i])
                    pos_list.append(np.arange(start_len, dtype=np.int32))
                    slot_list.append(np.full(start_len, slot, dtype=np.int32))
                    qsl.append(qsl[-1] + start_len)
                    srows.append(qsl[-1] - 1)
                plan = _FakeStepPlanView(
                    token_ids=np.concatenate(toks_list),
                    positions=np.concatenate(pos_list),
                    req_slot_ids=np.concatenate(slot_list),
                    seq_lens=np.full(n_seqs, start_len, dtype=np.int32),
                    query_start_loc=np.array(qsl, dtype=np.int32),
                    page_table=pt,
                    sample_rows=np.array(srows, dtype=np.int32),
                )
                # Use is_dspark_verify=1 on prefill just like xe-scheduler under spec=mtp so
                # MTP drafter also produces real drafts for all-accept testing!
                hdr = StepHeader(
                    step_id=step_id,
                    opcode=1,
                    num_seqs=n_seqs,
                    num_encoder_tokens=int(qsl[-1]),
                    encoder_graph_bucket=0,
                    num_decoder_rows=0,
                    decoder_graph_bucket=0,
                    num_sample_rows=n_seqs,
                    is_dspark_verify=1,
                    flags=0,
                )
                prefill_out, _ = runner.execute(plan, hdr)
                step_id += 1
                cur_pos = {s_i + 1: start_len for s_i in range(n_seqs)}
                last_tok = {s_i + 1: 0 for s_i in range(n_seqs)}
                last_drafts: dict[int, list[int]] = {s_i + 1: [0, 0, 0] for s_i in range(n_seqs)}
                bcast_buf = torch.zeros((n_seqs, 4), dtype=torch.int32)
                if rank == 0:
                    for s_i, sr in enumerate(prefill_out):
                        bcast_buf[s_i, 0] = sr.accepted_token
                        dr = list(sr.next_draft_tokens or [10, 11, 12])[:3]
                        while len(dr) < 3:
                            dr.append(10)
                        for d_i in range(3):
                            bcast_buf[s_i, 1 + d_i] = dr[d_i]
                dist.broadcast(bcast_buf, src=0)
                for s_i in range(n_seqs):
                    slot = s_i + 1
                    last_tok[slot] = int(bcast_buf[s_i, 0].item())
                    last_drafts[slot] = [int(bcast_buf[s_i, 1 + d].item()) for d in range(3)]

                for b_idx, q_lens in enumerate(q_lens_batches):
                    k_seqs = len(q_lens)
                    v_toks, v_pos, v_slots, v_seqlens = [], [], [], []
                    v_qsl = [0]
                    for s_i, ql in enumerate(q_lens):
                        slot = s_i + 1
                        p0 = cur_pos[slot]
                        if use_real_drafts:
                            seq_t = [last_tok[slot]] + last_drafts[slot][: ql - 1]
                        else:
                            # Intentionally mismatched drafts to guarantee rollback on every ql > 1.
                            seq_t = [last_tok[slot]] + [
                                (last_tok[slot] + 500 + d + b_idx) % 20000 for d in range(ql - 1)
                            ]
                        v_toks.extend(seq_t)
                        v_pos.extend(range(p0, p0 + ql))
                        v_slots.extend([slot] * ql)
                        v_seqlens.append(p0 + ql)
                        v_qsl.append(v_qsl[-1] + ql)
                    tot = int(v_qsl[-1])
                    v_plan = _FakeStepPlanView(
                        token_ids=np.array(v_toks, dtype=np.int32),
                        positions=np.array(v_pos, dtype=np.int32),
                        req_slot_ids=np.array(v_slots, dtype=np.int32),
                        seq_lens=np.array(v_seqlens, dtype=np.int32),
                        query_start_loc=np.array(v_qsl, dtype=np.int32),
                        page_table=pt,
                        sample_rows=np.arange(tot, dtype=np.int32),
                    )
                    v_hdr = StepHeader(
                        step_id=step_id,
                        opcode=1,
                        num_seqs=k_seqs,
                        num_encoder_tokens=tot,
                        encoder_graph_bucket=0,
                        num_decoder_rows=0,
                        decoder_graph_bucket=0,
                        num_sample_rows=tot,
                        is_dspark_verify=1,
                        flags=0,
                    )
                    res, _ = runner.execute(v_plan, v_hdr)
                    step_id += 1
                    sync_v = torch.zeros((k_seqs, 5), dtype=torch.int32)
                    if rank == 0:
                        batch_rec = []
                        for s_i, sr in enumerate(res):
                            acc = list(sr.accepted_tokens or [sr.accepted_token])
                            batch_rec.append((sr.req_slot, acc))
                            sync_v[s_i, 0] = len(acc)
                            sync_v[s_i, 1] = acc[-1]
                            dr = list(sr.next_draft_tokens or [10, 11, 12])[:3]
                            while len(dr) < 3:
                                dr.append(10)
                            for d_i in range(3):
                                sync_v[s_i, 2 + d_i] = dr[d_i]
                        trace.append(batch_rec)
                    dist.broadcast(sync_v, src=0)
                    for s_i in range(k_seqs):
                        slot = s_i + 1
                        cur_pos[slot] += int(sync_v[s_i, 0].item())
                        last_tok[slot] = int(sync_v[s_i, 1].item())
                        last_drafts[slot] = [int(sync_v[s_i, 2 + d].item()) for d in range(3)]

                # Snapshot all 5 recurrent states right after ragged verify before follow-up decode.
                states = {
                    "conv": runner.conv_states[:, :, 1:5].clone(),
                    "ssm": runner.ssm_states[:, :, 1:5].clone(),
                    "ple_hist": runner.ple_tok_hist[1:5].clone(),
                    "ple_conv": runner.ple_conv_state[1:5].clone(),
                    "idxk": runner.idx_k_tails[:, 1:5].clone(),
                }

                # Follow up with 4 consecutive standard decode steps on ALL 4 slots.
                for _ in range(4):
                    d_toks = np.array([last_tok[s] for s in range(1, n_seqs + 1)], dtype=np.int32)
                    d_pos = np.array([cur_pos[s] for s in range(1, n_seqs + 1)], dtype=np.int32)
                    d_slots = np.arange(1, n_seqs + 1, dtype=np.int32)
                    d_seqlens = d_pos + 1
                    d_plan = _FakeStepPlanView(
                        token_ids=d_toks,
                        positions=d_pos,
                        req_slot_ids=d_slots,
                        seq_lens=d_seqlens,
                        query_start_loc=np.arange(n_seqs + 1, dtype=np.int32),
                        page_table=pt,
                        sample_rows=np.arange(n_seqs, dtype=np.int32),
                    )
                    d_hdr = StepHeader(
                        step_id=step_id,
                        opcode=1,
                        num_seqs=n_seqs,
                        num_encoder_tokens=n_seqs,
                        encoder_graph_bucket=0,
                        num_decoder_rows=0,
                        decoder_graph_bucket=0,
                        num_sample_rows=n_seqs,
                        is_dspark_verify=0,
                        flags=STEP_FLAG_DECODE_ONLY,
                    )
                    d_res, _ = runner.execute(d_plan, d_hdr)
                    step_id += 1
                    next_t = torch.zeros(n_seqs, dtype=torch.int32)
                    if rank == 0:
                        step_rec = []
                        for s_i, sr in enumerate(d_res):
                            step_rec.append((sr.req_slot, [sr.accepted_token]))
                            next_t[s_i] = sr.accepted_token
                        trace.append(step_rec)
                    dist.broadcast(next_t, src=0)
                    for s_i in range(n_seqs):
                        slot = s_i + 1
                        cur_pos[slot] += 1
                        last_tok[slot] = int(next_t[s_i].item())
                return trace, states
            finally:
                runner.verify_graphs = saved_vg

        scenarios = [
            ("mix_1_4_reject", [[1, 4]], False),
            ("mix_1_4_real_accept", [[1, 4]], True),
            ("all_lengths_1_2_3_4", [[1, 2, 3, 4]], False),
            ("all_lengths_real_acc", [[1, 2, 3, 4]], True),
            ("all_ones_1_1_1", [[1, 1, 1]], False),
            ("non_contig_4_1_4_2", [[4, 1, 4, 2]], False),
            ("multi_batch_4steps", [[1, 4], [4, 1, 4, 2], [1, 2, 3, 4], [1, 1, 1]], True),
        ]
        for name, batches, real_drafts in scenarios:
            e_trace, e_st = run_sequence_scenario(False, batches, use_real_drafts=real_drafts)
            g_trace, g_st = run_sequence_scenario(True, batches, use_real_drafts=real_drafts)
            if rank == 0:
                ple_exact = bool(torch.equal(e_st["ple_hist"], g_st["ple_hist"]))
                c_conv = _cos(e_st["conv"], g_st["conv"])
                c_ssm = _cos(e_st["ssm"], g_st["ssm"])
                c_ple = _cos(e_st["ple_conv"], g_st["ple_conv"])
                c_idxk = _cos(e_st["idxk"], g_st["idxk"])
                tok_exact = g_trace == e_trace
                # Layer-1 `ple_conv` is before 47 MoE layers (cos > 0.9999); deep `conv`/`ssm`/`idxk`
                # reflect 1-ULP `b12x` MoE atomicAdd scatter variance (cos > 0.96, vs < 0.7 on bug).
                ok = (
                    ple_exact
                    and c_ple > 0.999
                    and c_ssm > 0.99
                    and c_conv > 0.96
                    and c_idxk > 0.95
                    and tok_exact
                )
                status = "PASS" if ok else "FAIL"
                print(
                    f"[{status} P1-2] {name:21s} | tok_exact={tok_exact} ple_hist_exact={ple_exact} "
                    f"cos(conv={c_conv:.6f}, ssm={c_ssm:.6f}, ple={c_ple:.6f}, idxk={c_idxk:.6f})",
                    flush=True,
                )
                if not ok:
                    failures.append(
                        f"{name}: tok_exact={tok_exact} eager={e_trace} graph={g_trace}"
                    )
        # Synchronize failure status across all ranks before closing cleanly.
        fail_flag = torch.tensor([len(failures) if rank == 0 else 0], dtype=torch.int32)
        dist.broadcast(fail_flag, src=0)
    finally:
        runner.close()

    if int(fail_flag.item()) > 0:
        if rank == 0:
            raise AssertionError("P1-2 ragged verify failures:\n" + "\n".join(failures))
        sys.exit(1)


def main() -> None:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    init_file = f"/tmp/pr301_ragged_init_{os.getppid()}"
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    nccl_group = dist.new_group(backend="nccl")
    try:
        _run_hier2s_alternating_stress_and_precision(rank, world_size, nccl_group)
        if rank == 0 and os.path.exists(init_file):
            os.unlink(init_file)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

    model_dir = os.environ.get("XENGINE_QWEN38_MODEL_DIR", "")
    if model_dir and Path(model_dir).exists():
        _run_ragged_verify_parity_e2e(rank, world_size, model_dir, init_file)
    elif rank == 0:
        print("[SKIP P1-2 E2E] Set XENGINE_QWEN38_MODEL_DIR to run real-weight ragged verify test")


if __name__ == "__main__":
    sys.exit(main())
