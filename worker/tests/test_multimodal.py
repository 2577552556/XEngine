# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""CPU-only unit tests for multimodal manifest decoding, mRoPE planning, and config parsing."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from xengine_worker.multimodal import (
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    IMAGE_TOKEN_ROLE,
    MM_BINARY_MAGIC,
    DeepSeekV41VisionConfig,
    MultimodalManifestItem,
    Qwen4VisionConfig,
    build_deepseek_v41_token_types,
    compute_qwen4_mrope_positions,
    load_staged_manifest,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _write_test_manifest(path: Path, header: dict, raw_frames: list[bytes]) -> None:
    json_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(MM_BINARY_MAGIC)
        fh.write(struct.pack("<I", len(json_bytes)))
        fh.write(json_bytes)
        for frame in raw_frames:
            fh.write(frame)


def test_zsmm0001_manifest_roundtrip_and_invalid_magic(tmp_path: Path) -> None:
    manifest_path = tmp_path / "mm_test.bin"
    frame_a = b"\x89PNG\r\n\x1a\nframeA"
    frame_b = b"\xff\xd8\xffframeB"
    _write_test_manifest(
        manifest_path,
        {
            "architecture": "qwen4_vl",
            "prompt_len": 120,
            "mrope_position_delta": -10,
            "items": [
                {
                    "modality": "image",
                    "token_offset": 12,
                    "num_vision_tokens": 16,
                    "span_start": 11,
                    "span_end": 29,
                    "grid_thw": [1, 8, 8],
                    "llm_grid_hw": [4, 4],
                    "timestamps": [],
                    "frame_token_offsets": [],
                    "frame_byte_lengths": [len(frame_a)],
                },
                {
                    "modality": "video",
                    "token_offset": 40,
                    "num_vision_tokens": 8,
                    "span_start": 35,
                    "span_end": 62,
                    "grid_thw": [2, 4, 4],
                    "llm_grid_hw": [2, 2],
                    "timestamps": [0.5, 1.5],
                    "frame_token_offsets": [40, 54],
                    "frame_byte_lengths": [len(frame_a), len(frame_b)],
                },
            ],
        },
        [frame_a, frame_a, frame_b],
    )

    loaded = load_staged_manifest(str(manifest_path))
    assert loaded.architecture == "qwen4_vl"
    assert loaded.prompt_len == 120
    assert loaded.mrope_position_delta == -10
    assert len(loaded.items) == 2
    assert loaded.items[0].frames == (frame_a,)
    assert loaded.items[1].frame_token_offsets == (40, 54)
    assert loaded.items[1].frames == (frame_a, frame_b)

    bad_path = tmp_path / "bad.bin"
    bad_path.write_bytes(b"BADMAGIC1234")
    with pytest.raises(ValueError, match="magic"):
        load_staged_manifest(str(bad_path))


def test_qwen4_mrope_positions_image_and_video_exact_offsets() -> None:
    # Prompt: 5 text + <|vision_start|> + 6 image pads (2x3) + <|vision_end|> + 4 text = 17 tokens
    img = MultimodalManifestItem(
        modality="image",
        token_offset=6,
        num_vision_tokens=6,
        span_start=5,
        span_end=13,
        grid_thw=(1, 4, 6),
        llm_grid_hw=(2, 3),
        timestamps=(),
        frames=(b"x",),
        frame_token_offsets=(),
    )
    pos, delta, flat_idx = compute_qwen4_mrope_positions(17, [img])
    assert pos.shape == (3, 17)
    # Leading text [0..5] + <|vision_start|> at index 5 -> 6 text positions: 0..5
    assert np.array_equal(pos[:, :6], np.broadcast_to(np.arange(6, dtype=np.int32), (3, 6)))
    # Image grid (1, 2, 3) shifted by st_idx = 6:
    assert np.array_equal(pos[0, 6:12], np.full(6, 6, dtype=np.int32))
    assert np.array_equal(pos[1, 6:12], np.array([6, 6, 6, 7, 7, 7], dtype=np.int32))
    assert np.array_equal(pos[2, 6:12], np.array([6, 7, 8, 6, 7, 8], dtype=np.int32))
    # Trailing <|vision_end|> + 4 text = 5 tokens starting at st_idx = 6 + max(2, 3) = 9 -> 9..13
    assert np.array_equal(
        pos[:, 12:17], np.broadcast_to(np.arange(9, 14, dtype=np.int32), (3, 5))
    )
    # max_pos = 13 -> delta = 13 + 1 - 17 = -3 = max(2, 3) - 6
    assert delta == -3
    assert np.array_equal(flat_idx, np.arange(6, 12, dtype=np.int64))

    # Multi-frame video with unequal timestamp lengths using exact `frame_token_offsets`:
    # 2 frames of 2x2=4 pads at offsets 8 and 20 inside prompt_len = 28.
    vid = MultimodalManifestItem(
        modality="video",
        token_offset=8,
        num_vision_tokens=8,
        span_start=3,
        span_end=25,
        grid_thw=(2, 4, 4),
        llm_grid_hw=(2, 2),
        timestamps=(0.5, 12.5),
        frames=(b"a", b"b"),
        frame_token_offsets=(8, 20),
    )
    vpos, vdelta, vflat = compute_qwen4_mrope_positions(28, [vid])
    assert vpos.shape == (3, 28)
    assert np.array_equal(vflat, np.array([8, 9, 10, 11, 20, 21, 22, 23], dtype=np.int64))
    # Each 2x2 frame compresses 4 tokens into extent 2 -> delta = 2 * (2 - 4) = -4
    assert vdelta == -4


def test_deepseek_v41_token_types_and_vision_configs(tmp_path: Path) -> None:
    roles = build_deepseek_v41_token_types(2, 3)
    expected = np.array(
        [
            IMAGE_START,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_NEW_LINE,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_TOKEN_ROLE,
            IMAGE_NEW_LINE,
            IMAGE_END,
        ],
        dtype=np.int64,
    )
    assert np.array_equal(roles, expected)

    # Qwen4 vision config probe
    q4_dir = tmp_path / "qwen4"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_moe",
                "language_model_only": False,
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "text_config": {
                    "hidden_size": 2560,
                    "head_dim": 256,
                    "rope_parameters": {
                        "partial_rotary_factor": 0.25,
                        "mrope_section": [11, 11, 10],
                        "mrope_interleaved": True,
                    },
                },
                "vision_config": {
                    "model_type": "qwen4_moe_vision",
                    "depth": 27,
                    "hidden_size": 1152,
                    "out_hidden_size": 2560,
                    "num_heads": 16,
                    "intermediate_size": 4304,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 2304,
                    "deepstack_visual_indexes": [8, 16, 24],
                },
            }
        ),
        encoding="utf-8",
    )
    qcfg = Qwen4VisionConfig.from_model_dir(q4_dir)
    assert qcfg is not None
    assert qcfg.depth == 27
    assert qcfg.mrope_section == (11, 11, 10)
    assert qcfg.deepstack_visual_indexes == (8, 16, 24)

    # language_model_only=True must disable vision tower cleanly
    q4_text_dir = tmp_path / "qwen4_text"
    q4_text_dir.mkdir()
    (q4_text_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "language_model_only": True, "vision_config": {}}),
        encoding="utf-8",
    )
    assert Qwen4VisionConfig.from_model_dir(q4_text_dir) is None

    # DeepSeek-V4.1 vision config probe
    ds_dir = tmp_path / "deepseek_v41"
    ds_dir.mkdir()
    (ds_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v41",
                "image_token_id": 129264,
                "text_config": {"hidden_size": 5120},
                "vision_config": {
                    "model_type": "deepseek_v41_vision",
                    "num_hidden_layers": 32,
                    "hidden_size": 1024,
                    "num_attention_heads": 16,
                    "intermediate_size": 2816,
                    "patch_size": 14,
                    "rope_theta": 10000.0,
                    "downsample_ratio": 3,
                },
            }
        ),
        encoding="utf-8",
    )
    dcfg = DeepSeekV41VisionConfig.from_model_dir(ds_dir)
    assert dcfg is not None
    assert dcfg.vision_n_layers == 32
    assert dcfg.vision_downsample_ratio == 3
    assert dcfg.image_token_id == 129264


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in CPU CI venv")
def test_qwen4_mrope_cos_sin_interleaved_equivalence() -> None:
    import torch

    from xengine_worker.multimodal import build_qwen4_mrope_cos_sin_for_rows

    half_cos = torch.arange(32, dtype=torch.float32).repeat(32, 1) + torch.arange(
        32, dtype=torch.float32
    ).unsqueeze(1) * 100.0
    cos_table = torch.cat([half_cos, half_cos], dim=-1)
    sin_table = -cos_table
    # For a text token with identical (t, h, w) = (7, 7, 7), mRoPE must equal 1D RoPE at pos 7.
    mrope_pos = torch.tensor([[7, 2], [7, 5], [7, 9]], dtype=torch.int32)
    cos_row, sin_row = build_qwen4_mrope_cos_sin_for_rows(
        cos_table, sin_table, mrope_pos, (11, 11, 10), True
    )
    assert cos_row.shape == (2, 64)
    assert torch.equal(cos_row[0], cos_table[7])
    assert torch.equal(sin_row[0], sin_table[7])
    # Interleaved dim 0 -> t (pos 2), dim 1 -> h (pos 5), dim 2 -> w (pos 9), dim 31 -> h (pos 5).
    assert cos_row[1, 0].item() == cos_table[2, 0].item()
    assert cos_row[1, 1].item() == cos_table[5, 1].item()
    assert cos_row[1, 2].item() == cos_table[9, 2].item()
    assert cos_row[1, 31].item() == cos_table[5, 31].item()
    assert torch.equal(cos_row[:, :32], cos_row[:, 32:])

    # `half_dim_table=True` (used by SM120 `[max_pos, 32]` and Ascend `[max_pos, 64]` split
    # cos/sin tables) must match the first 32 columns of the full-width mRoPE output bit-for-bit.
    cos_half, sin_half = build_qwen4_mrope_cos_sin_for_rows(
        cos_table[:, :32].contiguous(),
        sin_table[:, :32].contiguous(),
        mrope_pos,
        (11, 11, 10),
        True,
        half_dim_table=True,
    )
    assert cos_half.shape == (2, 32)
    assert torch.equal(cos_half, cos_row[:, :32])
    assert torch.equal(sin_half, sin_row[:, :32])


def test_all_multimodal_capable_runners_define_encode_multimodal() -> None:
    """AST guard: every runner advertising `supports_multimodal` in `CAPABILITY_MATRIX` must
    define `encode_multimodal` and wire `STEP_FLAG_MULTIMODAL` (zero runtime/GPU dependency)."""
    import ast

    from xengine_worker.capabilities import CAPABILITY_MATRIX

    models_dir = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    runner_files = {
        "DeepSeekV41SailStepRunner": models_dir / "deepseek_v41_sail.py",
        "Qwen35DenseSailStepRunner": models_dir / "qwen35_dense_sail.py",
        "Qwen4ExpSailStepRunner": models_dir / "qwen4_exp_sail.py",
        "DeepSeekV41Sm120StepRunner": models_dir / "deepseek_v41_sm120.py",
        "Qwen35DenseSm120StepRunner": models_dir / "qwen35_dense_sm120.py",
        "Qwen4StepRunner": models_dir / "qwen4_sm120.py",
        "DeepSeekV41AscendStepRunner": models_dir / "deepseek_v41_ascend.py",
        "Qwen4AscendStepRunner": models_dir / "qwen4_ascend.py",
    }

    multimodal_runners = {
        cap.runner_class for cap in CAPABILITY_MATRIX if cap.supports_multimodal
    }
    assert multimodal_runners == set(runner_files.keys())

    for runner_cls, path in runner_files.items():
        source = path.read_text(encoding="utf-8")
        assert "STEP_FLAG_MULTIMODAL" in source, f"{runner_cls} missing STEP_FLAG_MULTIMODAL"
        tree = ast.parse(source, filename=str(path))
        cls_node = next(
            (
                node
                for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == runner_cls
            ),
            None,
        )
        assert cls_node is not None, f"{runner_cls} not found in {path.name}"
        method_names = {
            item.name for item in cls_node.body if isinstance(item, ast.FunctionDef)
        }
        assert "encode_multimodal" in method_names, (
            f"{runner_cls} in {path.name} advertises supports_multimodal "
            "but does not define encode_multimodal"
        )


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in CPU CI venv")
def test_ascend_qsa_prologue_multimodal_and_dsv41_vl_routing_cpu() -> None:
    import torch

    from xengine_worker.kernels_ascend.dsv41_ascend_ops import dsv41_router_topk
    from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
        build_qwen4_neox_cos_sin_table,
        qwen4_qsa_prologue_multimodal,
    )

    # 1. Pure-PyTorch Ascend QSA multimodal prologue: Q/K/V scatter + Block-4 idx_k compression.
    rows, n_q, n_kv = 4, 2, 1
    qkv_dim = n_q * 512 + n_kv * 512 + 640
    torch.manual_seed(0)
    qkv_idx = torch.randn((rows, qkv_dim), dtype=torch.bfloat16)
    q_norm_w = torch.zeros(256, dtype=torch.bfloat16)
    k_norm_w = torch.zeros(256, dtype=torch.bfloat16)
    iq_norm_w = torch.zeros(128, dtype=torch.bfloat16)
    ik_norm_w = torch.zeros(128, dtype=torch.bfloat16)
    cos_sin = build_qwen4_neox_cos_sin_table(32, device=torch.device("cpu"))
    positions = torch.arange(rows, dtype=torch.int32)
    slot_mapping = torch.arange(rows, dtype=torch.int64)
    qsl = torch.tensor([0, rows], dtype=torch.int32)
    req_slots = torch.tensor([0], dtype=torch.int32)
    q_out = torch.zeros((rows, n_q, 256), dtype=torch.bfloat16)
    gate_out = torch.zeros((rows, n_q, 256), dtype=torch.bfloat16)
    iq_out = torch.zeros((rows, 4, 128), dtype=torch.bfloat16)
    k_cache = torch.zeros((2, 16, 256), dtype=torch.bfloat16)
    v_cache = torch.zeros((2, 16, 256), dtype=torch.bfloat16)
    idx_k_tails = torch.zeros((2, 3, 128), dtype=torch.bfloat16)
    save_tails = torch.zeros((4, 3, 128), dtype=torch.bfloat16)
    idx_k_comp = torch.zeros((2, 4, 128), dtype=torch.bfloat16)

    qwen4_qsa_prologue_multimodal(
        qkv_idx,
        q_norm_w,
        k_norm_w,
        iq_norm_w,
        ik_norm_w,
        cos_sin,
        positions,
        slot_mapping,
        qsl,
        req_slots,
        q_out,
        gate_out,
        iq_out,
        k_cache,
        v_cache,
        idx_k_tails,
        idx_k_comp,
        num_seqs=1,
        n_q=n_q,
        n_kv=n_kv,
        save_idx_k_tails=save_tails,
        mm_cos_row=cos_sin[:rows, :32],
        mm_sin_row=cos_sin[:rows, 32:64],
    )
    assert torch.isfinite(q_out).all()
    assert torch.isfinite(k_cache[0, :rows]).all()
    assert torch.equal(v_cache[0, :rows], qkv_idx[:, n_q * 512 + 256 : n_q * 512 + 512])
    assert idx_k_comp[0, 0].abs().sum().item() > 0.0
    assert torch.equal(save_tails[0, 0], qkv_idx[0, -128:])

    # 2. Ascend DeepSeek-V4.1 MoE router must route image rows using `gate_bias_vl`.
    x_norm = torch.zeros((2, 4), dtype=torch.bfloat16)
    gate_w = torch.zeros((4, 4), dtype=torch.float32)
    bias_txt = torch.tensor([10.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    bias_vl = torch.tensor([0.0, 0.0, 0.0, 10.0], dtype=torch.float32)
    img_mask = torch.tensor([False, True], dtype=torch.bool)
    _, topk_ids = dsv41_router_topk(
        x_norm,
        gate_w,
        bias_txt,
        top_k=1,
        route_scale=1.0,
        gate_bias_vl=bias_vl,
        is_image_mask=img_mask,
    )
    assert topk_ids.tolist() == [[0], [3]]


def _make_solid_png_bytes(width: int, height: int) -> bytes:
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\x40\x80\xc0" * width) for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_rows))
        + _chunk(b"IEND", b"")
    )


def test_vision_feature_cache_lru_eviction_and_cross_request_reuse() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.multimodal.cache import VisionFeatureCache, make_vision_cache_key
    from xengine_worker.multimodal.deepseek_v41_vision import DeepSeekV41VisionConfig, DeepSeekV41VisionTower
    from xengine_worker.multimodal.payload import MultimodalManifest, MultimodalManifestItem
    from xengine_worker.multimodal.qwen4_vision import Qwen4VisionConfig, Qwen4VisionTower

    # 1. Pure LRU cache byte-budget eviction + disabled mode.
    disabled = VisionFeatureCache(max_bytes=0)
    k0 = ("qwen4_vl", "image", 111, (1, 2, 2), (1, 1))
    assert not disabled.put(k0, torch.zeros((2, 4), dtype=torch.bfloat16))
    assert disabled.get(k0, device=torch.device("cpu")) is None

    # Each (4, 8) bf16 tensor is 64 bytes -> cap 128 bytes fits 2 entries, 3rd evicts LRU.
    cache = VisionFeatureCache(max_bytes=128)
    k1 = ("qwen4_vl", "image", 1, (1, 2, 2), (1, 1))
    k2 = ("qwen4_vl", "image", 2, (1, 2, 2), (1, 1))
    k3 = ("qwen4_vl", "image", 3, (1, 2, 2), (1, 1))
    t1 = torch.full((4, 8), 1.0, dtype=torch.bfloat16)
    t2 = torch.full((4, 8), 2.0, dtype=torch.bfloat16)
    t3 = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    assert cache.put(k1, t1)
    assert cache.put(k2, t2)
    # Touch k1 so k2 becomes LRU.
    hit1 = cache.get(k1, device=torch.device("cpu"))
    assert hit1 is not None and torch.equal(hit1[0], t1)
    assert cache.put(k3, t3)
    assert cache.evictions == 1
    assert cache.get(k2, device=torch.device("cpu")) is None
    assert cache.get(k1, device=torch.device("cpu")) is not None
    assert cache.get(k3, device=torch.device("cpu")) is not None

    # 2. Cross-request reuse on DeepSeekV41VisionTower (same image, different prompt offset).
    pytest.importorskip("PIL")
    png_bytes = _make_solid_png_bytes(28, 28)
    item_a = MultimodalManifestItem(
        modality="image",
        token_offset=4,
        num_vision_tokens=4,
        span_start=4,
        span_end=8,
        grid_thw=(1, 2, 2),
        llm_grid_hw=(1, 1),
        timestamps=(),
        frames=(png_bytes,),
        content_hash=0xABCD1234,
    )
    item_b = MultimodalManifestItem(
        modality="image",
        token_offset=12,
        num_vision_tokens=4,
        span_start=12,
        span_end=16,
        grid_thw=(1, 2, 2),
        llm_grid_hw=(1, 1),
        timestamps=(),
        frames=(png_bytes,),
        content_hash=0xABCD1234,
    )
    assert make_vision_cache_key("deepseek_v41", item_a) == make_vision_cache_key("deepseek_v41", item_b)

    ds_tower = DeepSeekV41VisionTower.__new__(DeepSeekV41VisionTower)
    ds_tower.cfg = DeepSeekV41VisionConfig(
        vision_dim=16,
        vision_n_layers=1,
        vision_n_heads=2,
        vision_inter_dim=32,
        vision_patch_size=14,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=2,
        hidden_size=16,
        image_token_id=129264,
        max_wh_ratio=None,
    )
    ds_tower.device = torch.device("cpu")
    ds_tower._feature_cache = VisionFeatureCache(max_bytes=1024 * 1024)
    ds_calls = 0

    def _fake_ds_forward(patches: object, vit_h: int, vit_w: int, token_types: object) -> object:
        nonlocal ds_calls
        del patches, vit_h, vit_w, token_types
        ds_calls += 1
        return torch.arange(4 * 16, dtype=torch.bfloat16).view(4, 16)

    ds_tower.forward_single_image = _fake_ds_forward
    st_a = ds_tower.encode_manifest(
        MultimodalManifest("deepseek_v41", prompt_len=10, mrope_position_delta=0, items=(item_a,)),
        cached_prefix_tokens=0,
    )
    st_b = ds_tower.encode_manifest(
        MultimodalManifest("deepseek_v41", prompt_len=20, mrope_position_delta=0, items=(item_b,)),
        cached_prefix_tokens=0,
    )
    assert ds_calls == 1
    assert ds_tower._feature_cache.hits == 1
    assert st_a.vision_embeds_gpu is not None and st_b.vision_embeds_gpu is not None
    assert torch.equal(st_a.vision_embeds_gpu, st_b.vision_embeds_gpu)
    assert st_b.token_positions_gpu is not None
    assert st_b.token_positions_gpu.tolist() == [12, 13, 14, 15]

    # 3. Cross-request reuse on Qwen4VisionTower (with deepstack features preserved bit-exact).
    q4_tower = Qwen4VisionTower.__new__(Qwen4VisionTower)
    q4_tower.cfg = Qwen4VisionConfig(
        hidden_size=16,
        out_hidden_size=16,
        depth=1,
        num_heads=2,
        intermediate_size=32,
        patch_size=14,
        spatial_merge_size=2,
        temporal_patch_size=2,
        in_channels=3,
        num_position_embeddings=16,
        hidden_act="gelu_pytorch_tanh",
        norm_eps=1e-6,
        deepstack_visual_indexes=(0,),
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
        image_token_id=3,
        video_token_id=4,
        vision_start_token_id=1,
        vision_end_token_id=2,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    )
    q4_tower.device = torch.device("cpu")
    q4_tower._feature_cache = VisionFeatureCache(max_bytes=1024 * 1024)
    q4_calls = 0

    def _fake_q4_forward(patches_cpu: object, grid_list: list[tuple[int, int, int]]) -> tuple[object, list[object]]:
        nonlocal q4_calls
        del patches_cpu, grid_list
        q4_calls += 1
        emb = torch.arange(4 * 16, dtype=torch.bfloat16).view(4, 16)
        ds = [torch.full((4, 16), 7.0, dtype=torch.bfloat16)]
        return emb, ds

    q4_tower.forward = _fake_q4_forward
    q4_item_a = MultimodalManifestItem(
        modality="image",
        token_offset=2,
        num_vision_tokens=4,
        span_start=1,
        span_end=7,
        grid_thw=(1, 4, 4),
        llm_grid_hw=(2, 2),
        timestamps=(),
        frames=(png_bytes,),
        content_hash=0x99887766,
    )
    q4_item_b = MultimodalManifestItem(
        modality="image",
        token_offset=6,
        num_vision_tokens=4,
        span_start=5,
        span_end=11,
        grid_thw=(1, 4, 4),
        llm_grid_hw=(2, 2),
        timestamps=(),
        frames=(png_bytes,),
        content_hash=0x99887766,
    )
    q4_a = q4_tower.encode_manifest(
        MultimodalManifest("qwen4_vl", prompt_len=9, mrope_position_delta=-2, items=(q4_item_a,)),
        cached_prefix_tokens=0,
    )
    q4_b = q4_tower.encode_manifest(
        MultimodalManifest("qwen4_vl", prompt_len=13, mrope_position_delta=-2, items=(q4_item_b,)),
        cached_prefix_tokens=0,
    )
    assert q4_calls == 1
    assert q4_tower._feature_cache.hits == 1
    assert q4_a.vision_embeds_gpu is not None and q4_b.vision_embeds_gpu is not None
    assert torch.equal(q4_a.vision_embeds_gpu, q4_b.vision_embeds_gpu)
    assert q4_a.deepstack_embeds_gpu is not None and q4_b.deepstack_embeds_gpu is not None
    assert torch.equal(q4_a.deepstack_embeds_gpu, q4_b.deepstack_embeds_gpu)
    assert q4_b.token_positions_gpu is not None
    assert q4_b.token_positions_gpu.tolist() == [6, 7, 8, 9]
    assert q4_b.token_positions_cpu is not None
    assert q4_b.token_positions_cpu.tolist() == [6, 7, 8, 9]


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in CPU CI venv")
def test_zero_sync_multimodal_prefill_merge_chunked_boundary_parity() -> None:
    """Verify `merge_deepseek_multimodal_prefill` and `merge_qwen4_multimodal_prefill`
    produce identical results with `token_positions_cpu` and with the `None` fallback,
    including chunk boundaries where masked-out and valid tokens both border row 0."""
    import numpy as np
    import torch

    from xengine_worker.multimodal import (
        SlotMultimodalState,
        merge_deepseek_multimodal_prefill,
        merge_qwen4_multimodal_prefill,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden = 8
    tok_pos_cpu = np.array([1, 2, 3, 4, 8, 9], dtype=np.int64)
    tok_pos_gpu = torch.from_numpy(tok_pos_cpu).to(device=device)
    vis_emb = (
        torch.arange(1, 1 + len(tok_pos_cpu) * hidden, dtype=torch.float32, device=device)
        .view(len(tok_pos_cpu), hidden)
        .to(torch.bfloat16)
    )
    ds_emb = (vis_emb.float() * 2.0).to(torch.bfloat16).unsqueeze(0).repeat(2, 1, 1)

    # Chunk covers positions [3, 4, 5, 6, 7, 8] -> overlaps tok_pos 3 (at row 0!), 4 (row 1), 8 (row 5),
    # while tok_pos 1, 2 (< p_beg) and 9 (>= p_end) must NOT overwrite row 0 or row 5!
    pos_np = np.array([3, 4, 5, 6, 7, 8], dtype=np.int32)
    q_start_np = np.array([0, len(pos_np)], dtype=np.int32)
    slot_np = np.zeros(len(pos_np), dtype=np.int32)

    base_emb = torch.full((len(pos_np), hidden), -1.0, dtype=torch.bfloat16, device=device)

    st_fast = SlotMultimodalState(
        prompt_len=12,
        mrope_position_delta=0,
        token_positions_gpu=tok_pos_gpu,
        vision_embeds_gpu=vis_emb,
        token_positions_cpu=tok_pos_cpu,
        deepstack_embeds_gpu=ds_emb,
    )
    st_fallback = SlotMultimodalState(
        prompt_len=12,
        mrope_position_delta=0,
        token_positions_gpu=tok_pos_gpu,
        vision_embeds_gpu=vis_emb,
        token_positions_cpu=None,
        deepstack_embeds_gpu=ds_emb,
    )

    # 1. DeepSeek-V4.1 prefill merge
    ds_emb_fast = base_emb.clone()
    ds_emb_fb = base_emb.clone()
    merge_deepseek_multimodal_prefill(
        slot_states={0: st_fast}, emb=ds_emb_fast, q_start_np=q_start_np, slot_np=slot_np, pos_np=pos_np
    )
    merge_deepseek_multimodal_prefill(
        slot_states={0: st_fallback}, emb=ds_emb_fb, q_start_np=q_start_np, slot_np=slot_np, pos_np=pos_np
    )
    assert torch.equal(ds_emb_fast, ds_emb_fb)
    assert torch.equal(ds_emb_fast[0], vis_emb[2])  # pos 3
    assert torch.equal(ds_emb_fast[1], vis_emb[3])  # pos 4
    assert torch.equal(ds_emb_fast[2], base_emb[2])  # pos 5 (text)
    assert torch.equal(ds_emb_fast[5], vis_emb[4])  # pos 8

    # 2. Qwen4 prefill merge (embeddings + deepstack buffers)
    q4_emb_fast = base_emb.clone()
    q4_emb_fb = base_emb.clone()
    pos_gpu = torch.from_numpy(pos_np).to(device=device)
    cos_t = torch.ones((32, 64), dtype=torch.float32, device=device)
    sin_t = torch.zeros((32, 64), dtype=torch.float32, device=device)
    _, _, ds_out_fast = merge_qwen4_multimodal_prefill(
        slot_states={0: st_fast},
        emb=q4_emb_fast,
        positions_gpu=pos_gpu,
        q_start_np=q_start_np,
        slot_np=slot_np,
        pos_np=pos_np,
        cos_table=cos_t,
        sin_table=sin_t,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    _, _, ds_out_fb = merge_qwen4_multimodal_prefill(
        slot_states={0: st_fallback},
        emb=q4_emb_fb,
        positions_gpu=pos_gpu,
        q_start_np=q_start_np,
        slot_np=slot_np,
        pos_np=pos_np,
        cos_table=cos_t,
        sin_table=sin_t,
        mrope_section=(11, 11, 10),
        mrope_interleaved=True,
    )
    assert torch.equal(q4_emb_fast, ds_emb_fast)
    assert torch.equal(q4_emb_fast, q4_emb_fb)
    assert ds_out_fast is not None and ds_out_fb is not None
    for lvl in range(2):
        assert torch.equal(ds_out_fast[lvl], ds_out_fb[lvl])
        assert torch.equal(ds_out_fast[lvl][0], ds_emb[lvl, 2])
        assert torch.equal(ds_out_fast[lvl][5], ds_emb[lvl, 4])
        assert torch.equal(ds_out_fast[lvl][2], torch.zeros(hidden, dtype=torch.bfloat16, device=device))
