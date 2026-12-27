# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Qwen4 graph workspace lifetime across unrelated CUDA captures."""

import pytest


def test_qwen4_capture_survives_stream_pool_reuse():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("requires NVIDIA CUDA")
    from xengine_worker.graph_lifecycle import PrivateCudaCaptureStream
    from xengine_worker.models.qwen4_sm120 import Qwen4StepRunner

    runner = Qwen4StepRunner.__new__(Qwen4StepRunner)
    runner.device = torch.device("cuda", torch.cuda.current_device())
    runner._capture_stream = PrivateCudaCaptureStream()
    assert not runner._capture_stream.is_open
    stream = runner._graph_capture_stream()
    assert runner._capture_stream.is_open
    assert runner._graph_capture_stream().cuda_stream == stream.cuda_stream

    x = torch.ones((2, 2048), device=runner.device, dtype=torch.bfloat16)
    weight = x.new_ones((1288, 2048))
    out = x.new_empty((2, 1288))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.mm(x, weight.t(), out=out)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        torch.mm(x, weight.t(), out=out)

    seen = set()
    for _ in range(64):
        trial = torch.cuda.Stream(device=runner.device)
        assert trial.cuda_stream != stream.cuda_stream
        transient = torch.cuda.CUDAGraph()
        with torch.cuda.graph(transient, stream=trial):
            out.zero_()
        del transient
        if trial.cuda_stream in seen:
            break
        seen.add(trial.cuda_stream)
    else:
        pytest.fail("CUDA stream pool did not wrap")
    torch.cuda.empty_cache()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(out == 2048)


def test_qwen4_warmup_waits_for_delayed_producer_stream():
    """P1-01 regression: decode, verify, and MTP graph warmups must wait for
    input initialization on the current stream before executing on capture_stream."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        pytest.skip("requires NVIDIA CUDA")
    from types import SimpleNamespace
    from xengine_worker.graph_lifecycle import PrivateCudaCaptureStream
    from xengine_worker.models.qwen4_mtp import Qwen4MtpDrafter
    from xengine_worker.models.qwen4_sm120 import Qwen4StepRunner

    dev = torch.device("cuda", torch.cuda.current_device())

    def _enqueue_delay() -> None:
        # A 1-thread sleep kernel occupies only 1 SM on the producer stream (~20 ms)
        # while leaving all remaining SMs idle, so an unsynchronized capture_stream
        # deterministically outruns subsequent staging fills instead of waiting for SMs.
        torch.cuda._sleep(50_000_000)

    # --- 1. Decode & Verify warmup/capture via Qwen4StepRunner ---
    runner = Qwen4StepRunner.__new__(Qwen4StepRunner)
    runner.device = dev
    runner._capture_stream = PrivateCudaCaptureStream()
    runner.decode_graphs = {}
    runner.verify_graphs = {}
    runner.page_table_gpu = torch.zeros((4, 2), dtype=torch.int32, device=dev)
    runner.dummy_page = 0
    runner.max_pages_per_seq = 4
    runner.spec_method = "mtp"
    runner.nccl_group = None
    runner.expert_offload_layers = 0
    runner.max_graph_bucket = 2
    runner.max_step_tokens = 16
    runner.dummy_slot = 42
    runner.num_spec_tokens = 2
    runner.verify_buckets = [1]
    runner.mtp_drafter = None
    runner.restore_slot_ids_gpu = None
    runner.save_slot_ids_gpu = None
    runner.runtime_config = SimpleNamespace(
        disable_cuda_graphs=False,
        disable_verify_graphs=False,
        disable_draft_graphs=False,
    )
    runner._barrier = lambda: None
    runner._reset_runtime_states = lambda: None

    runner.dec_token_ids_gpu = torch.zeros(4, dtype=torch.int32, device=dev)
    runner.dec_positions_gpu = torch.zeros(4, dtype=torch.int32, device=dev)
    runner.dec_rope_positions_gpu = torch.zeros(4, dtype=torch.int32, device=dev)
    runner.dec_req_slot_ids_gpu = torch.full((4,), 7, dtype=torch.int32, device=dev)
    runner.dec_seq_lens_gpu = torch.zeros(4, dtype=torch.int32, device=dev)

    runner.token_ids_gpu = torch.zeros(8, dtype=torch.int32, device=dev)
    runner.positions_gpu = torch.zeros(8, dtype=torch.int32, device=dev)
    runner.rope_positions_gpu = torch.zeros(8, dtype=torch.int32, device=dev)
    runner.req_slot_ids_gpu = torch.full((8,), 7, dtype=torch.int32, device=dev)
    runner.seq_lens_gpu = torch.zeros(4, dtype=torch.int32, device=dev)
    runner.verify_qsl_gpu = torch.tensor([0, 3], dtype=torch.int32, device=dev)

    dec_obs = torch.zeros(16, dtype=torch.int32, device=dev)
    dec_idx = [0]
    ver_obs = torch.zeros(16, dtype=torch.int32, device=dev)
    ver_idx = [0]

    def _mock_decode_fwd(b: int) -> None:
        i = dec_idx[0]
        dec_idx[0] += 1
        dec_obs[i].copy_(runner.dec_req_slot_ids_gpu[0])

    def _mock_verify_fwd(**_kwargs) -> None:
        i = ver_idx[0]
        ver_idx[0] += 1
        ver_obs[i].copy_(runner.req_slot_ids_gpu[0])

    runner._run_decode_bucket_forward = _mock_decode_fwd
    runner._run_prefill_varlen_forward = _mock_verify_fwd

    # Run twice with per-stage delayed producer streams and distinct stale/expected sentinels
    # so every warmup stage (Decode b=1, Decode b=2, Verify b=1) independently reproduces the race.
    stage_barriers = [0]

    def _dec_ver_barrier() -> None:
        stage_barriers[0] += 1
        if stage_barriers[0] == 2:
            # Immediately before Decode bucket 2 staging.
            runner.dec_req_slot_ids_gpu.fill_(9)
            runner.dummy_slot = 43
            torch.cuda.synchronize(dev)
            _enqueue_delay()
        elif stage_barriers[0] == 4:
            # Immediately before Verify bucket 1 staging (qwen4_sm120.py verify warmup).
            runner.req_slot_ids_gpu.fill_(11)
            runner.dummy_slot = 53
            torch.cuda.synchronize(dev)
            _enqueue_delay()

    for _ in range(2):
        runner.decode_graphs.clear()
        runner.verify_graphs.clear()
        dec_obs.zero_()
        dec_idx[0] = 0
        ver_obs.zero_()
        ver_idx[0] = 0
        stage_barriers[0] = 0
        runner._barrier = _dec_ver_barrier
        runner.dec_req_slot_ids_gpu.fill_(7)
        runner.req_slot_ids_gpu.fill_(11)
        runner.dummy_slot = 42
        torch.cuda.synchronize(dev)

        _enqueue_delay()
        runner._warmup_and_capture_decode_graphs(skip_prefill_warmup=True)

        assert stage_barriers[0] == 7
        assert dec_idx[0] == 6
        # Warmup iterations execute immediately and must see each stage's fresh dummy_slot
        # (42 for b=1, 43 for b=2, 53 for Verify b=1) rather than stale 7/9/11.
        assert dec_obs[[0, 1]].tolist() == [42, 42], dec_obs[:6].tolist()
        assert dec_obs[[3, 4]].tolist() == [43, 43], dec_obs[:6].tolist()
        assert ver_idx[0] == 3
        assert ver_obs[[0, 1]].tolist() == [53, 53], ver_obs[:3].tolist()

        # Verify graph replay populates the captured slots (2, 5 for decode; 2 for verify).
        runner.dec_req_slot_ids_gpu.fill_(42)
        runner.decode_graphs[1].replay()
        runner.dec_req_slot_ids_gpu.fill_(43)
        runner.decode_graphs[2].replay()
        runner.req_slot_ids_gpu.fill_(53)
        runner.verify_graphs[1].replay()
        torch.cuda.synchronize(dev)
        assert dec_obs[:6].tolist() == [42, 42, 42, 43, 43, 43]
        assert ver_obs[:3].tolist() == [53, 53, 53]

    # --- 2. MTP warmup/capture via Qwen4MtpDrafter ---
    mtp = Qwen4MtpDrafter.__new__(Qwen4MtpDrafter)
    mtp.runner = runner
    mtp.device = dev
    mtp.num_draft_tokens = 2
    mtp.mtp_graphs = {}
    mtp.mtp_tail_graph = None
    mtp.mtp_batch_tail_graphs = {}
    mtp._pending_chunk_tail = {}
    mtp.tokens_gpu = torch.zeros(16, dtype=torch.int32, device=dev)
    mtp.positions_gpu = torch.zeros(16, dtype=torch.int32, device=dev)
    mtp.slots_gpu = torch.full((16,), 13, dtype=torch.int32, device=dev)
    mtp.target_hidden_in_buf = torch.zeros((16, 4), dtype=torch.bfloat16, device=dev)
    mtp.qsl_gpu = torch.zeros(4, dtype=torch.int32, device=dev)
    mtp.seq_lens_gpu = torch.zeros(4, dtype=torch.int32, device=dev)
    mtp.step_positions_gpu = torch.zeros(2, dtype=torch.int32, device=dev)
    class _DelayedCopyProxy:
        """Delays the final async D2D copy on current_stream after any H2D `.to(device)` sync."""

        def __init__(self, tensor: torch.Tensor) -> None:
            self.tensor = tensor
            self.stale_val = -13

        def copy_(self, src: torch.Tensor) -> torch.Tensor:
            self.tensor.fill_(self.stale_val)
            torch.cuda.synchronize(dev)
            _enqueue_delay()
            return self.tensor.copy_(src)

    step_seq_lens_proxy = _DelayedCopyProxy(torch.zeros(2, dtype=torch.int32, device=dev))
    mtp.step_seq_lens_gpu = step_seq_lens_proxy
    mtp.tail_hidden_buf = torch.zeros((1, 4), dtype=torch.bfloat16, device=dev)
    mtp.draft_out_tokens_gpu = torch.zeros((2, 1, 2), dtype=torch.int32, device=dev)
    mtp.batch_slots_gpu = torch.full((4,), 19, dtype=torch.int32, device=dev)
    mtp.batch_tail_hidden_buf = torch.zeros((4, 4), dtype=torch.bfloat16, device=dev)
    mtp.batch_draft_tokens_gpu = torch.zeros((2, 4, 2), dtype=torch.int32, device=dev)
    mtp.batch_step_positions_gpu = torch.zeros((2, 4), dtype=torch.int32, device=dev)
    # Preload non-contiguous int32 fill/zero CUDA modules so first-time module loading
    # does not implicitly synchronize the device during the batched-tail race window.
    mtp.batch_draft_tokens_gpu[:, :2, :].zero_()
    mtp.batch_step_positions_gpu[0, :2].fill_(1)
    torch.cuda.synchronize(dev)
    runner.hyper_buf = torch.zeros((16, 4), dtype=torch.bfloat16, device=dev)
    mtp.reset_caches = lambda: None
    mtp._forward_gpu = lambda **_kwargs: (None, None)

    mtp_obs = torch.zeros(32, dtype=torch.int32, device=dev)
    mtp_idx = [0]

    def _record_slot(t: torch.Tensor) -> None:
        i = mtp_idx[0]
        mtp_idx[0] += 1
        mtp_obs[i].copy_(t[0])

    mtp._run_verify_draft_chain = lambda _m: _record_slot(step_seq_lens_proxy.tensor)
    mtp._run_autoregressive_tail = lambda _h: _record_slot(step_seq_lens_proxy.tensor)
    mtp._run_batched_autoregressive_tail = lambda _b: _record_slot(mtp.batch_slots_gpu)

    # Inject distinct stale->expected sentinels immediately before each MTP capture stage.
    mtp_barriers = [0]

    def _mtp_barrier() -> None:
        mtp_barriers[0] += 1
        b_idx = mtp_barriers[0]
        if b_idx == 3:
            step_seq_lens_proxy.stale_val = -13
        elif b_idx == 5:
            step_seq_lens_proxy.stale_val = -14
        elif b_idx == 7:
            step_seq_lens_proxy.stale_val = -15
        elif b_idx == 9:
            step_seq_lens_proxy.stale_val = -17
        elif b_idx == 11:
            # Right before MTP batched tail (b=2) staging.
            mtp.batch_slots_gpu.fill_(19)
            runner.dummy_slot = 86
            torch.cuda.synchronize(dev)
            _enqueue_delay()

    runner._barrier = _mtp_barrier
    mtp.capture_graphs(torch.cuda.graph_pool_handle(), runner._graph_capture_stream())
    assert mtp_barriers[0] == 13
    assert mtp_idx[0] == 15
    # Verify draft chain m=1,2,3 writes base_pos+1 = 1,2,3 (not stale -13/-14/-15);
    # single tail writes 1+1 = 2 (not stale -17); batched tail writes dummy_slot = 86 (not stale 19).
    assert mtp_obs[[0, 1]].tolist() == [1, 1], mtp_obs[:15].tolist()
    assert mtp_obs[[3, 4]].tolist() == [2, 2], mtp_obs[:15].tolist()
    assert mtp_obs[[6, 7]].tolist() == [3, 3], mtp_obs[:15].tolist()
    assert mtp_obs[[9, 10]].tolist() == [2, 2], mtp_obs[:15].tolist()
    assert mtp_obs[[12, 13]].tolist() == [86, 86], mtp_obs[:15].tolist()
    assert 2 in mtp.mtp_batch_tail_graphs

    step_seq_lens_proxy.tensor.fill_(1)
    mtp.mtp_graphs[1].replay()
    step_seq_lens_proxy.tensor.fill_(2)
    mtp.mtp_graphs[2].replay()
    step_seq_lens_proxy.tensor.fill_(3)
    mtp.mtp_graphs[3].replay()
    assert mtp.mtp_tail_graph is not None
    step_seq_lens_proxy.tensor.fill_(2)
    mtp.mtp_tail_graph.replay()
    mtp.batch_slots_gpu.fill_(86)
    mtp.mtp_batch_tail_graphs[2].replay()
    torch.cuda.synchronize(dev)
    assert mtp_obs[:15].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3, 2, 2, 2, 86, 86, 86]


def test_qwen4_mtp_batch_tail_graphs_lifecycle_cleanup():
    """P1-02 regression: clear_all, failed recapture, and close must clear
    mtp_batch_tail_graphs alongside mtp_graphs and mtp_tail_graph."""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from xengine_worker.graph_lifecycle import PrivateCudaCaptureStream
    from xengine_worker.models.qwen4_mtp import Qwen4MtpDrafter
    from xengine_worker.models.qwen4_sm120 import Qwen4StepRunner

    runner = Qwen4StepRunner.__new__(Qwen4StepRunner)
    runner.decode_graphs = {1: object()}
    runner.verify_graphs = {1: object()}
    runner._capture_stream = PrivateCudaCaptureStream()
    runner._capture_stream._owner = object()
    runner.exec_auditor = SimpleNamespace(enabled=False)
    runner.argmax_channel = SimpleNamespace(close=lambda abort=False: None)
    runner.communicator = None
    runner.nccl_group = None
    runner.rank = 0
    runner.runtime_config = None
    runner._barrier = lambda: None

    mtp = Qwen4MtpDrafter.__new__(Qwen4MtpDrafter)
    mtp.mtp_graphs = {}
    mtp.mtp_tail_graph = None
    mtp.mtp_batch_tail_graphs = {2: object()}
    mtp._pending_chunk_tail = {0: (1, None)}
    runner.mtp_drafter = mtp

    reg = runner._build_graph_registry()
    # 1. Registry must recognize mtp stage as active when only mtp_batch_tail_graphs is populated.
    assert "mtp" in reg.active_stages()

    # 2. clear_all must wipe mtp_batch_tail_graphs.
    reg.clear_all()
    assert mtp.mtp_graphs == {}
    assert mtp.mtp_tail_graph is None
    assert mtp.mtp_batch_tail_graphs == {}
    assert reg.active_stages() == []

    # 3. Failed recapture must roll back partially populated mtp_batch_tail_graphs.
    def _failing_capture() -> None:
        runner.decode_graphs[1] = object()
        mtp.mtp_graphs[1] = object()
        mtp.mtp_tail_graph = object()
        mtp.mtp_batch_tail_graphs[2] = object()
        mtp.mtp_batch_tail_graphs[4] = object()
        raise RuntimeError("injected recapture failure")

    with pytest.raises(RuntimeError, match="injected recapture failure"):
        reg.recapture(
            sync_fn=lambda: None,
            empty_cache_fn=lambda: None,
            capture_fn=_failing_capture,
        )
    assert runner.decode_graphs == {}
    assert mtp.mtp_graphs == {}
    assert mtp.mtp_tail_graph is None
    assert mtp.mtp_batch_tail_graphs == {}
    assert reg.active_stages() == []

    # 4. close() must clear mtp_batch_tail_graphs as well.
    mtp.mtp_graphs[1] = object()
    mtp.mtp_tail_graph = object()
    mtp.mtp_batch_tail_graphs[2] = object()
    mtp.mtp_batch_tail_graphs[4] = object()
    runner.close()
    assert mtp.mtp_graphs == {}
    assert mtp.mtp_tail_graph is None
    assert mtp.mtp_batch_tail_graphs == {}
    assert runner.mtp_drafter is None
    assert not runner._capture_stream.is_open
