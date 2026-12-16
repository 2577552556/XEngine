# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT
from xengine_worker.models._qwen4_common import has_nvfp4_experts


def test_mixed_precision_expert_probe_is_layer_specific():
    prefix = "model.language_model.layers.1.mlp."
    index = {
        "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_2": "mtp",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "fp8",
        prefix + "experts.0.gate_proj.weight_scale_2": "nvfp4",
    }
    assert has_nvfp4_experts(index, prefix)
    assert not has_nvfp4_experts(index, "model.language_model.layers.0.mlp.")
    assert not has_nvfp4_experts({}, prefix)


def test_mxfp8_tp_partition_crossing_scale_blocks():
    import pytest

    torch = pytest.importorskip("torch")
    from xengine_worker.models._qwen4_mxfp8 import decode_mxfp8

    w = torch.ones((2, 160)).to(torch.float8_e4m3fn)
    scales = torch.tensor([[126, 127, 128, 129, 130], [127] * 5], dtype=torch.uint8)
    result = decode_mxfp8(w, scales)
    assert result.dtype == torch.bfloat16
    assert result[0, 80:].tolist() == [2] * 16 + [4] * 32 + [8] * 32
    assert result[1].tolist() == [1] * 160
    with pytest.raises(ValueError, match="scale"):
        decode_mxfp8(w, scales[:, :-1])
    scales[0, 0] = 255
    with pytest.raises(ValueError, match="NaN"):
        decode_mxfp8(w, scales)


def test_nvfp4_ple_nibbles_sign_and_group_scales():
    import pytest

    torch = pytest.importorskip("torch")
    from xengine_worker.models._qwen4_mxfp8 import unpack_nvfp4_embedding

    packed = torch.tensor([[0xF1, 0x76, 0x32, 0x54] * 4], dtype=torch.uint8)
    scales = torch.tensor([[2.0, 1.0]]).to(torch.float8_e4m3fn)
    decoded = unpack_nvfp4_embedding(packed, scales, 0.5)
    assert decoded[0, :8].tolist() == [0.5, -6, 4, 6, 1, 1.5, 2, 3]
    assert decoded[0, 16:].tolist() == (decoded[0, :16] / 2).tolist()
    with pytest.raises(ValueError, match="scale"):
        unpack_nvfp4_embedding(packed, scales[:, :1], 0.5)
