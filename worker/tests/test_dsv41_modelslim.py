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


@pytest.mark.parametrize("missing", ["comm", "_p2p_enabled", "_p2p_peer_ptrs", "_p2p_epoch"])
def test_modelslim_rejects_w8a8_fallback(tmp_path, missing) -> None:
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from xengine_worker.models._deepseek_v41_ascend_weights import (
        load_deepseek_v41_ascend_safetensors_weights,
    )

    idx = tmp_path / "quant_model_weights.safetensors.index.json"
    idx.write_text('{"weight_map": {}}')
    comm = SimpleNamespace(_p2p_enabled=True, _p2p_peer_ptrs=object(), _p2p_epoch=object())
    if missing != "comm":
        setattr(comm, missing, None)
    runner = SimpleNamespace(
        _cube_w4a8_enabled=True,
        _cube_ep_comm=None if missing == "comm" else comm,
        moe_ep_size=8,
        world_size=8,
        ascend_cfg=SimpleNamespace(enable_engram_cpu_offload=True),
        _mega_moe_enabled=False,
    )
    with pytest.raises(ValueError, match="requires P2P"):
        load_deepseek_v41_ascend_safetensors_weights(runner, idx)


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
