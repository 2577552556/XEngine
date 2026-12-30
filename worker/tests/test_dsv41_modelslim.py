# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import pytest


def test_modelslim_signed_channels_and_bias() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.models._deepseek_v41_modelslim import unpack_expert

    packed = torch.tensor([[-8, 7, 16, -1]], dtype=torch.int8)
    expected = torch.tensor([[-8, 7, 0, -1], [-1, 0, 1, -1]], dtype=torch.int8)
    channels = torch.tensor([[0.25], [0.5]])
    tensors = {
        "w.weight": packed,
        "w.weight_scale": channels,
        "w.weight_offset": torch.zeros_like(channels),
        "w.scale_bias": torch.tensor([[-2.0, -2.0], [-1.0, -3.0]]),
    }

    def read(key, *, row_slice=None):
        assert row_slice is None
        return tensors[key]

    weight, scale = unpack_expert(read, "w")
    torch.testing.assert_close(weight, expected)
    torch.testing.assert_close(scale[0], channels.flatten())
    torch.testing.assert_close(scale[1], tensors["w.scale_bias"].sum(1))
    tensors["w.scale_bias"][0, 0] += 1
    with pytest.raises(ValueError, match="compensation"):
        unpack_expert(read, "w")
    tensors["w.weight_offset"][0] = 1
    with pytest.raises(ValueError, match="symmetric"):
        unpack_expert(read, "w")


def test_modelslim_cube_repack() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import pack_cube_w4a8_nz
    from xengine_worker.models._deepseek_v41_modelslim import load_experts

    gen = torch.Generator().manual_seed(42)
    tensors = {}
    source = []
    for name in ("w1", "w3", "w2"):
        w = torch.randint(-8, 8, (256, 512), dtype=torch.int8, generator=gen)
        source.append(w)
        key = f"layers.0.ffn.experts.3.{name}"
        tensors[key + ".weight"] = (w[::2] & 15) | (w[1::2] << 4)
        tensors[key + ".weight_scale"] = torch.ones(256, 1)
        tensors[key + ".weight_offset"] = torch.zeros(256, 1)
        tensors[key + ".scale_bias"] = w.float().sum(dim=1, keepdim=True) * 8

    def read(key, *, row_slice=None):
        assert row_slice is None
        return tensors[key]

    gu, gu_sc, down, down_sc = load_experts(read, "layers.0", 3, 1, torch.device("cpu"))
    for planes, weight in ((gu_sc, torch.cat(source[:2])), (down_sc, source[2])):
        torch.testing.assert_close(planes[0, 0], torch.ones(weight.shape[0]))
        torch.testing.assert_close(planes[0, 1], weight.float().sum(1) * 8)
    torch.testing.assert_close(gu, pack_cube_w4a8_nz(torch.cat(source[:2])[None]))
    torch.testing.assert_close(down, pack_cube_w4a8_nz(source[2][None]))


def test_draft_vocab_uses_mtp_weights_and_shards_head() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.models._deepseek_v41_modelslim import draft_vocab

    weights = {
        "mtp.0.embed.weight": torch.ones((8, 4), dtype=torch.bfloat16),
        "mtp.2.head.weight": torch.arange(32, dtype=torch.float32).view(8, 4),
    }

    def read(key, *, row_slice=None):
        return weights[key] if row_slice is None else weights[key][slice(*row_slice)]

    embed, head = draft_vocab(read, 3, 1, 4, 4, 8)
    assert embed is weights["mtp.0.embed.weight"]
    torch.testing.assert_close(head, weights["mtp.2.head.weight"][4:].bfloat16())
    with pytest.raises(ValueError, match="shape"):
        draft_vocab(read, 3, 2, 4, 4, 8)
    del weights["mtp.2.head.weight"]
    with pytest.raises(KeyError):
        draft_vocab(read, 3, 1, 4, 4, 8)


def test_cube_w4a8_rounds_before_signed_nibble_split() -> None:
    from pathlib import Path

    src = Path(__file__).parents[1] / "xengine_worker/kernels_ascend/csrc/dsv41_mix_kernels.cpp"
    kernel = src.read_text().split("void dsv41_mix_w4a8_moe(", 1)[1]
    for value, count in (("xFp32", "H"), ("gF", "I")):
        rounded = f"Cast(hiI32, {value}, AscendC::RoundMode::CAST_RINT, {count})"
        restored = f"Cast({value}, hiI32, AscendC::RoundMode::CAST_NONE, {count})"
        split = f", {value}, 8.0f, {count})"
        assert 0 <= kernel.find(rounded) < kernel.find(restored) < kernel.find(split), (
            "[W4A8-Split] Round before carry | FP16 leaves 7.75 between integer codes "
            "| Fix: round to INT32 before computing both signed INT4 nibbles"
        )


@pytest.fixture
def modelslim_loader(tmp_path):
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from xengine_worker.models._deepseek_v41_ascend_weights import (
        load_deepseek_v41_ascend_safetensors_weights,
    )

    idx = tmp_path / "quant_model_weights.safetensors.index.json"
    idx.write_text('{"weight_map": {}}')
    comm = SimpleNamespace(_p2p_enabled=True, _p2p_peer_ptrs=object(), _p2p_epoch=object())
    runner = SimpleNamespace(
        _cube_w4a8_enabled=True,
        _cube_ep_comm=comm,
        tp_size=8,
        dp_size=1,
        n_routed_experts=384,
        local_num_experts=48,
        num_experts_per_tok=6,
        hidden_size=5120,
        moe_inter_size=2304,
        moe_ep_size=8,
        world_size=8,
        ascend_cfg=SimpleNamespace(enable_engram_cpu_offload=True),
        _mega_moe_enabled=False,
    )
    return runner, idx, load_deepseek_v41_ascend_safetensors_weights


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("_cube_ep_comm", None, "requires P2P"),
        ("_p2p_enabled", False, "requires P2P"),
        ("_p2p_peer_ptrs", None, "requires P2P"),
        ("_p2p_epoch", None, "requires P2P"),
        ("tp_size", 4, "TP8/EP8/DP1"),
        ("dp_size", 2, "TP8/EP8/DP1"),
        ("moe_ep_size", 4, "TP8/EP8/DP1"),
        ("n_routed_experts", 385, "384 experts"),
        ("local_num_experts", 32, "TP8/EP8/DP1"),
        ("num_experts_per_tok", 8, "top-6"),
        ("hidden_size", 4096, "hidden size"),
        ("moe_inter_size", 2560, "intermediate size"),
    ],
)
def test_modelslim_rejects_unsupported_config(modelslim_loader, field, value, error) -> None:
    runner, idx, load = modelslim_loader
    setattr(runner._cube_ep_comm if field.startswith("_p2p_") else runner, field, value)
    with pytest.raises(ValueError, match=error):
        load(runner, idx)


@pytest.mark.parametrize("offload", [True, False])
def test_modelslim_dp2_requires_hbm_engram(modelslim_loader, offload):
    runner, idx, load = modelslim_loader
    runner.world_size = runner.moe_ep_size = 16
    runner.dp_size = 2
    runner.local_num_experts = 24
    runner.ascend_cfg.enable_engram_cpu_offload = offload
    runner._cube_ep_comm = None
    with pytest.raises(ValueError, match="HBM Engram" if offload else "requires P2P"):
        load(runner, idx)


@pytest.mark.parametrize("device", ["cpu", "npu"])
def test_mhc_comb_routes_source_streams_to_destination_columns(device) -> None:
    torch = pytest.importorskip("torch")
    if device == "npu" and not (hasattr(torch, "npu") and torch.npu.is_available()):
        pytest.skip("requires Ascend NPU")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    # Each stream sends its residual to the next stream. Transposition reverses the cycle.
    comb = torch.eye(4).roll(1, dims=1)[None].to(device)
    h = torch.arange(4).view(1, 4, 1).expand(1, 4, 5120).contiguous().bfloat16().to(device)
    sub = torch.ones((1, 5120), dtype=torch.bfloat16, device=device)
    post = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=device)
    expected = (h.roll(1, dims=1).float() + post.unsqueeze(-1)).bfloat16()
    for native in (False, True):
        out = torch.empty_like(h)
        ops.mhc_post(sub, h, post, comb, out=out, use_ascendc=native)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        out.zero_()
        ops.mhc_post_pre_rmsnorm(
            sub,
            h,
            post,
            comb,
            post,
            sub[0],
            h_out=out,
            normed_out=torch.empty_like(sub),
            use_ascendc=native,
        )
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize("planes", [1, 2])
def test_cube_w4a8_stage3_ub_budget(planes) -> None:
    import re
    from pathlib import Path

    src = Path(__file__).parents[1] / "xengine_worker/kernels_ascend/csrc/dsv41_mix_kernels.cpp"
    kernel = src.read_text().split("void dsv41_mix_w4a8_moe(", 1)[1]
    budget = int(kernel.split("pipe.InitBuffer(ub, ", 1)[1].split(" * 1024);", 1)[0]) * 1024
    stage = kernel.split("// Stage 3: swiglu_quant_a2_zz", 1)[1].split("// Stage 5a", 1)[0]
    tile = int(stage.split("TILE_N = ", 1)[1].split(";", 1)[0])
    widths = {"int32_t": 4, "uint32_t": 4, "float": 4, "half": 2, "int8_t": 1}
    dims = {"I": 2304, "TILE_N": tile, "scale_planes": planes}
    allocs = re.findall(r"MixUbAlloc<(\w+)>\(ub, ([^,]+), off\)", stage)
    assert len(allocs) == stage.count("MixUbAlloc") > 0
    used = 0
    for dtype, expr in allocs:
        factors, _, divisor = expr.partition(" / ")
        size = widths[dtype]
        for term in factors.split(" * "):
            size *= int(term) if term.isdecimal() else dims[term]
        used += (size // int(divisor or 1) + 31) & ~31
    assert used <= budget, (
        f"[W4A8-UB] Stage 3 needs {used} bytes but reserves {budget} "
        "| Out-of-bounds UB writes can corrupt results | Fix: shorten scratch lifetimes"
    )


def test_cpu_engram_pre_staging_uniform_and_ragged_graph_safe() -> None:
    """Ratchet: CPU Engram pre-staging matches inline lookup bit-for-bit and avoids in-graph CPU ops."""
    from types import SimpleNamespace

    import numpy as np

    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops
    from xengine_worker.models.deepseek_v41_ascend import DeepSeekV41AscendStepRunner

    vocab_n = 64
    eng = SimpleNamespace(
        layer_hash_idx=0,
        embed_weight_u8=torch.randint(-120, 120, (vocab_n, 24), dtype=torch.int8, device="cpu"),
        embed_scale_u8=torch.ones((vocab_n, 1), dtype=torch.float32, device="cpu"),
        vocab_start_idx=0,
        vocab_end_idx=vocab_n,
        code_is_int8=True,
        wkv_bf16=torch.zeros((5120, 6144), dtype=torch.bfloat16, device="cpu"),
        qk_prod_f32=torch.zeros((5120,), dtype=torch.float32, device="cpu"),
        rotation=None,
    )

    calls: list[tuple[int, int]] = []
    orig_lookup = ops.engram_lookup_dequant_npu

    def fake_lookup(tok, lb, seq_ids, rel_pos, *args, out, pad_map=None, **kwargs):
        calls.append((int(tok.shape[0]), int(lb.shape[0])))
        vals = (
            (
                tok.to(torch.float32).unsqueeze(1) * 16.0
                + seq_ids.to(torch.float32).unsqueeze(1) * 4.0
                + rel_pos.to(torch.float32).unsqueeze(1)
            )
            .expand(-1, out.shape[1])
            .to(torch.bfloat16)
        )
        out.zero_()
        if pad_map is not None:
            out.index_copy_(0, pad_map, vals)
        else:
            out[: int(tok.shape[0])].copy_(vals)
        return out

    runner = object.__new__(DeepSeekV41AscendStepRunner)
    runner.use_dp_attn = False
    runner._cpu_engram_layers = (eng,)
    runner._cpu_engram_staged_npu = {0: torch.zeros((16, 6144), dtype=torch.bfloat16)}
    runner._cpu_engram_h2d_cpu = [
        {0: torch.zeros((16, 6144), dtype=torch.bfloat16)} for _ in range(2)
    ]
    runner.engram_token_map_cpu = torch.arange(128, dtype=torch.int32)
    runner.engram_mult_cpu = torch.ones((2, 4), dtype=torch.int64)
    runner.engram_primes_cpu = torch.full((2, 8), 31, dtype=torch.int64)
    runner.engram_offsets_cpu = torch.zeros((2, 8), dtype=torch.int64)
    runner.engram_pad_comp_id = 0
    runner._last_tok_cpu = torch.tensor([5, 7, 9], dtype=torch.int32)
    runner._last_lb_cpu = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    runner._last_seq_ids_cpu = torch.tensor([0, 0, 1], dtype=torch.int64)
    runner._last_rel_pos_cpu = torch.tensor([0, 1, 0], dtype=torch.int64)

    ops.engram_lookup_dequant_npu = fake_lookup
    try:
        # 1. Contiguous decode/verify with padded bucket > total_tokens
        runner._stage_cpu_engram_step(
            parity=0, total_tokens=3, num_seqs=2, pad_rows=6, pad_map_np=None
        )
        assert calls == [(3, 2)]
        staged = runner._cpu_engram_staged_npu[0]
        assert float(staged[0, 0]) == 80.0
        assert float(staged[1, 0]) == 113.0
        assert float(staged[2, 0]) == 148.0
        assert torch.all(staged[3:6] == 0)

        # 2. Ragged verify scatter (width=3, seq 0 has 2 rows at [0, 1], seq 1 has 1 row at [3])
        pad_map = np.array([0, 1, 3], dtype=np.int64)
        runner._stage_cpu_engram_step(
            parity=1, total_tokens=3, num_seqs=2, pad_rows=6, pad_map_np=pad_map
        )
        assert calls == [(3, 2), (3, 2)]
        assert float(staged[0, 0]) == 80.0
        assert float(staged[1, 0]) == 113.0
        assert torch.all(staged[2] == 0)
        assert float(staged[3, 0]) == 148.0
        assert torch.all(staged[4:6] == 0)

        # 3. _apply_engram_layer reads pre-staged NPU tensor without calling CPU lookup
        runner.engram_token_map_npu = runner.engram_token_map_cpu
        runner.engram_mult_npu = runner.engram_mult_cpu
        runner.engram_primes_npu = runner.engram_primes_cpu
        runner.engram_offsets_npu = runner.engram_offsets_cpu
        runner.engram_local_buf = torch.zeros((16, 6144), dtype=torch.bfloat16)
        runner.engram_red_buf = torch.zeros((16, 6144), dtype=torch.bfloat16)
        runner.engram_kv_buf = torch.zeros((16, 5120), dtype=torch.bfloat16)
        runner.norm_eps = 1e-6
        seen_in: list[torch.Tensor] = []

        class _FakeComm:
            def all_reduce_bf16(self, inp, output):
                seen_in.append(inp)
                output.copy_(inp)

        runner.comm = _FakeComm()
        orig_gemm = ops.dense_bf16_gemm
        orig_gate = ops.engram_gated_residual_npu
        ops.dense_bf16_gemm = lambda a, b, out: out.zero_()
        ops.engram_gated_residual_npu = lambda *a, **k: None
        try:
            runner._run_engram_layer(
                torch.zeros((6, 4, 5120), dtype=torch.bfloat16), eng, rows=6, num_seqs=2
            )
        finally:
            ops.dense_bf16_gemm = orig_gemm
            ops.engram_gated_residual_npu = orig_gate

        assert len(calls) == 2, "in-graph _apply_engram_layer must not call CPU engram_lookup"
        assert len(seen_in) == 1
        assert seen_in[0].data_ptr() == staged.data_ptr()
    finally:
        ops.engram_lookup_dequant_npu = orig_lookup


def test_cpu_engram_fast_path_exact_parity_c_and_numpy() -> None:
    """Ratchet: C + NumPy shard-pruned CPU Engram paths match PyTorch reference exactly."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ops

    gen = torch.Generator().manual_seed(20261230)
    local_vocab = 300
    vocab_start = 100
    vocab_end = vocab_start + local_vocab
    tmap = torch.randint(-1, 64, (256,), dtype=torch.int64, generator=gen)
    mult = torch.tensor([1315423911, 2654435761, 2246822519, 3266489917], dtype=torch.int64)
    primes = torch.full((24,), 89, dtype=torch.int64)
    offsets = torch.arange(24, dtype=torch.int64) * 100
    weight_u8 = torch.randint(0, 256, (local_vocab, 256), dtype=torch.uint8, generator=gen)
    scale_u8 = torch.randint(0, 256, (local_vocab, 8), dtype=torch.uint8, generator=gen)
    tok = torch.tensor([12, 34, 255, 7, 19, 41], dtype=torch.int32)
    lb = torch.tensor([[1, -1, 5], [9, 10, 11]], dtype=torch.int32)
    sids = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    rpos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64)
    pad_map = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int64)

    for code_is_int8 in (True, False):
        # Reference via PyTorch path (forced by using float32 non-fast out tensor)
        ref_f32 = torch.empty((6, 6144), dtype=torch.float32)
        ops.engram_lookup_dequant_npu(
            tok,
            lb,
            sids,
            rpos,
            tmap,
            mult,
            primes,
            offsets,
            weight_u8,
            scale_u8,
            vocab_start_idx=vocab_start,
            vocab_end_idx=vocab_end,
            pad_compressed_id=3,
            out=ref_f32,
            code_is_int8=code_is_int8,
        )
        ref_bf16 = ref_f32.to(torch.bfloat16)

        for mapping in (None, pad_map):
            storage = torch.full((8, 6144, 2), 7.0, dtype=torch.float32)
            view = storage[:, :, 0]
            ops.engram_lookup_dequant_npu(
                tok,
                lb,
                sids,
                rpos,
                tmap,
                mult,
                primes,
                offsets,
                weight_u8,
                scale_u8,
                vocab_start_idx=vocab_start,
                vocab_end_idx=vocab_end,
                pad_compressed_id=3,
                out=view,
                code_is_int8=code_is_int8,
                pad_map=mapping,
            )
            expected = torch.zeros_like(view)
            expected[torch.arange(6) if mapping is None else mapping] = ref_f32
            assert torch.equal(view, expected)
            assert torch.all(storage[:, :, 1] == 7)

        # 1. C fast path (contiguous padded out_rows=8 and ragged pad_map)
        out_c = torch.full((8, 6144), 7.0, dtype=torch.bfloat16)
        ops.engram_lookup_dequant_npu(
            tok,
            lb,
            sids,
            rpos,
            tmap,
            mult,
            primes,
            offsets,
            weight_u8,
            scale_u8,
            vocab_start_idx=vocab_start,
            vocab_end_idx=vocab_end,
            pad_compressed_id=3,
            out=out_c,
            code_is_int8=code_is_int8,
        )
        assert torch.equal(out_c[:6], ref_bf16)
        assert torch.all(out_c[6:] == 0)

        out_c_rag = torch.full((8, 6144), 7.0, dtype=torch.bfloat16)
        ops.engram_lookup_dequant_npu(
            tok,
            lb,
            sids,
            rpos,
            tmap,
            mult,
            primes,
            offsets,
            weight_u8,
            scale_u8,
            vocab_start_idx=vocab_start,
            vocab_end_idx=vocab_end,
            pad_compressed_id=3,
            out=out_c_rag,
            code_is_int8=code_is_int8,
            pad_map=pad_map,
        )
        assert torch.equal(out_c_rag.index_select(0, pad_map), ref_bf16)
        assert torch.all(out_c_rag[3] == 0)
        assert torch.all(out_c_rag[7] == 0)

        # 2. NumPy shard-pruned fallback (when C helper unavailable)
        orig_get_c = ops._get_cpu_engram_c_fn
        ops._get_cpu_engram_c_fn = lambda: None
        try:
            out_np_rag = torch.full((8, 6144), 7.0, dtype=torch.bfloat16)
            ops.engram_lookup_dequant_npu(
                tok,
                lb,
                sids,
                rpos,
                tmap,
                mult,
                primes,
                offsets,
                weight_u8,
                scale_u8,
                vocab_start_idx=vocab_start,
                vocab_end_idx=vocab_end,
                pad_compressed_id=3,
                out=out_np_rag,
                code_is_int8=code_is_int8,
                pad_map=pad_map,
            )
            assert torch.equal(out_np_rag.index_select(0, pad_map), ref_bf16)
            assert torch.all(out_np_rag[3] == 0)
            assert torch.all(out_np_rag[7] == 0)
        finally:
            ops._get_cpu_engram_c_fn = orig_get_c


def test_cube_w4a8_single_pass_e48_route_invariants() -> None:
    """Ratchet: single-pass 48-expert W4A8 MoE preserves MAX_E_LOC>=48, hazards, and <=128 slots."""
    from pathlib import Path

    src = Path(__file__).parents[1] / "xengine_worker/kernels_ascend/csrc/dsv41_mix_kernels.cpp"
    kernel = src.read_text().split("void dsv41_mix_w4a8_moe(", 1)[1]
    assert "constexpr int32_t MAX_E_LOC = 64;" in kernel
    assert "for (int32_t le = v_id; le < E_loc; le += v_num)" in kernel
    stage1e = kernel.split("// Stage 1e: route_scatter", 1)[1].split("// Stage 1f:", 1)[0]
    assert "AscendC::HardEvent::MTE3_MTE2" in stage1e
    assert "AscendC::HardEvent::S_MTE2" in stage1e


@pytest.mark.parametrize(
    "world,experts,capability,expected",
    [(8, 48, 64, 12), (8, 48, 32, 16), (16, 24, 64, 8), (16, 24, 32, 8)],
)
def test_w4a8_route_capacity(world, experts, capability, expected):
    from xengine_worker.ascend_config import w4a8_route_chunk_limit

    limit = w4a8_route_chunk_limit(
        world_size=world, local_experts=experts, max_e_loc=capability, top_k=6, max_slots=128
    )
    assert limit == expected
    per_pass = experts if experts <= capability else experts // 2
    assert limit * world * 6 + per_pass * 7 <= 128 * 8
    if world == 16:
        assert 6 * ((16 * world + 7) // 8) > 128
        for start in range(0, 51, limit):
            tokens = min(limit, 51 - start) * world
            assert 6 * ((tokens + 7) // 8) <= 128
