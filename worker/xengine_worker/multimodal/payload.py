# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Binary `ZSMM0001` manifest decoder, image/video preprocessors, and Qwen4 3D mRoPE planner."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import struct
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

MM_BINARY_MAGIC: bytes = b"ZSMM0001"
IMAGE_START: int = 0
IMAGE_TOKEN_ROLE: int = 1
IMAGE_NEW_LINE: int = 2
IMAGE_END: int = 3


@dataclass(frozen=True)
class MultimodalManifestItem:
    modality: str
    token_offset: int
    num_vision_tokens: int
    span_start: int
    span_end: int
    grid_thw: tuple[int, int, int]
    llm_grid_hw: tuple[int, int]
    timestamps: tuple[float, ...]
    frames: tuple[bytes, ...]
    frame_token_offsets: tuple[int, ...] = ()
    content_hash: int = 0


@dataclass(frozen=True)
class MultimodalManifest:
    architecture: str
    prompt_len: int
    mrope_position_delta: int
    items: tuple[MultimodalManifestItem, ...]


@dataclass
class SlotMultimodalState:
    """Per-request-slot GPU multimodal tensors staged by `StepOpcode::EncodeMultimodal`."""

    prompt_len: int
    mrope_position_delta: int
    # Sorted 1D prompt token indices (`[N_mm]` int64) and corresponding embeddings (`[N_mm, H]` bf16).
    token_positions_gpu: torch.Tensor | None
    vision_embeds_gpu: torch.Tensor | None
    # Host-side sorted copy of `token_positions_gpu` (`[N_mm]` int64) enabling O(log N) CPU
    # `np.searchsorted` chunk slicing with zero GPU->CPU `torch.nonzero` synchronization.
    token_positions_cpu: np.ndarray | None = None
    # Optional Qwen4/Qwen3-VL DeepStack features (`[L_ds, N_mm, H]` bf16) for early LLM layers.
    deepstack_embeds_gpu: torch.Tensor | None = None
    # Optional Qwen4/Qwen3-VL 3D mRoPE positions (`[3, prompt_len]` int32) on GPU.
    mrope_positions_gpu: torch.Tensor | None = None


def load_staged_manifest(path: str) -> MultimodalManifest:
    """Decode a `ZSMM0001` staged binary manifest file written by `xe-scheduler`."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if len(raw) < 12 or raw[:8] != MM_BINARY_MAGIC:
        raise ValueError(f"invalid multimodal manifest magic in {path!r}")
    (json_len,) = struct.unpack_from("<I", raw, 8)
    header_end = 12 + json_len
    if header_end > len(raw):
        raise ValueError(f"truncated multimodal manifest JSON header in {path!r}")
    meta: dict[str, Any] = json.loads(raw[12:header_end].decode("utf-8"))

    cursor = header_end
    items: list[MultimodalManifestItem] = []
    for entry in meta.get("items", []):
        frame_lens = [int(n) for n in entry.get("frame_byte_lengths", [])]
        frames: list[bytes] = []
        for flen in frame_lens:
            if cursor + flen > len(raw):
                raise ValueError(f"truncated multimodal frame payload in {path!r}")
            frames.append(raw[cursor : cursor + flen])
            cursor += flen
        g = entry["grid_thw"]
        lhw = entry["llm_grid_hw"]
        items.append(
            MultimodalManifestItem(
                modality=str(entry["modality"]),
                token_offset=int(entry["token_offset"]),
                num_vision_tokens=int(entry["num_vision_tokens"]),
                span_start=int(entry["span_start"]),
                span_end=int(entry["span_end"]),
                grid_thw=(int(g[0]), int(g[1]), int(g[2])),
                llm_grid_hw=(int(lhw[0]), int(lhw[1])),
                timestamps=tuple(float(t) for t in entry.get("timestamps", [])),
                frames=tuple(frames),
                frame_token_offsets=tuple(int(o) for o in entry.get("frame_token_offsets", [])),
                content_hash=int(entry.get("content_hash", 0)),
            )
        )
    return MultimodalManifest(
        architecture=str(meta["architecture"]),
        prompt_len=int(meta["prompt_len"]),
        mrope_position_delta=int(meta.get("mrope_position_delta", 0)),
        items=tuple(items),
    )


def _decode_rgb_resized(raw_bytes: bytes, target_w: int, target_h: int) -> np.ndarray:
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != (target_w, target_h):
            rgb = rgb.resize((target_w, target_h), Image.Resampling.BICUBIC)
        return np.asarray(rgb, dtype=np.float32)


def _pack_qwen4_patches(
    frames_hwc: np.ndarray,
    *,
    patch_size: int,
    spatial_merge_size: int,
    temporal_patch_size: int,
    grid_thw: tuple[int, int, int],
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
) -> np.ndarray:
    """Pack `[T_frames, H, W, 3]` float32 RGB frames into Qwen3-VL / Qwen4 spatial-merge patches."""
    grid_t, grid_h, grid_w = grid_thw
    target_frames = grid_t * temporal_patch_size
    if frames_hwc.shape[0] < target_frames:
        pad_n = target_frames - frames_hwc.shape[0]
        tail = np.repeat(frames_hwc[-1:], pad_n, axis=0)
        frames_hwc = np.concatenate([frames_hwc, tail], axis=0)
    elif frames_hwc.shape[0] > target_frames:
        frames_hwc = frames_hwc[:target_frames]

    mean = np.asarray(image_mean, dtype=np.float32).reshape(1, 1, 1, 3)
    std = np.asarray(image_std, dtype=np.float32).reshape(1, 1, 1, 3)
    normed = (frames_hwc * (1.0 / 255.0) - mean) / std
    # [T_frames, 3, H, W]
    patches = np.transpose(normed, (0, 3, 1, 2))
    m = spatial_merge_size
    p = patch_size
    tp = temporal_patch_size
    # (grid_t, tp, C, grid_h // m, m, p, grid_w // m, m, p)
    patches = patches.reshape(grid_t, tp, 3, grid_h // m, m, p, grid_w // m, m, p)
    # -> (grid_t, grid_h // m, grid_w // m, m, m, C, tp, p, p)
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(
        patches.reshape(grid_t * grid_h * grid_w, 3 * tp * p * p), dtype=np.float32
    )


def preprocess_qwen4_image(
    raw_bytes: bytes,
    *,
    patch_size: int,
    spatial_merge_size: int,
    temporal_patch_size: int,
    grid_thw: tuple[int, int, int],
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """Decode and patchify one image into `[grid_h * grid_w, 3 * tp * p * p]` float32 patches."""
    _, grid_h, grid_w = grid_thw
    arr = _decode_rgb_resized(raw_bytes, grid_w * patch_size, grid_h * patch_size)
    frames = np.repeat(arr[None, ...], temporal_patch_size, axis=0)
    return _pack_qwen4_patches(
        frames,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
        temporal_patch_size=temporal_patch_size,
        grid_thw=grid_thw,
        image_mean=image_mean,
        image_std=image_std,
    )


def preprocess_qwen4_video(
    frame_bytes_list: tuple[bytes, ...] | list[bytes],
    *,
    patch_size: int,
    spatial_merge_size: int,
    temporal_patch_size: int,
    grid_thw: tuple[int, int, int],
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """Decode and patchify multi-frame video into `[grid_t * grid_h * grid_w, 3 * tp * p * p]`."""
    _, grid_h, grid_w = grid_thw
    target_w = grid_w * patch_size
    target_h = grid_h * patch_size
    decoded = [_decode_rgb_resized(fb, target_w, target_h) for fb in frame_bytes_list]
    frames = np.stack(decoded, axis=0)
    return _pack_qwen4_patches(
        frames,
        patch_size=patch_size,
        spatial_merge_size=spatial_merge_size,
        temporal_patch_size=temporal_patch_size,
        grid_thw=grid_thw,
        image_mean=image_mean,
        image_std=image_std,
    )


def compute_qwen4_mrope_positions(
    prompt_len: int,
    items: tuple[MultimodalManifestItem, ...] | list[MultimodalManifestItem],
    *,
    prompt_token_ids: np.ndarray | None = None,
    vision_start_token_id: int | None = None,
    vision_end_token_id: int | None = None,
    video_token_id: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute exact Qwen3-VL / Qwen4 3D mRoPE positions `[3, prompt_len]` (`int32`),
    decode `mrope_position_delta`, and the flat 1D prompt token index array of all
    vision embedding positions `[total_vision_tokens]` (`int64`)."""
    llm_pos_parts: list[np.ndarray] = []
    vision_token_indices: list[np.ndarray] = []
    st = 0
    st_idx = 0

    for item in sorted(items, key=lambda it: it.span_start):
        llm_h, llm_w = item.llm_grid_hw
        grid_t = item.grid_thw[0]
        tokens_per_grid = llm_h * llm_w
        grid_extent = max(llm_h, llm_w)

        if item.modality == "image":
            offset = item.token_offset
            text_len = offset - st
            if text_len > 0:
                llm_pos_parts.append(
                    np.broadcast_to(np.arange(text_len, dtype=np.int32), (3, text_len)) + st_idx
                )
                st_idx += text_len
            grid_indices = np.indices((1, llm_h, llm_w), dtype=np.int32).reshape(3, -1)
            llm_pos_parts.append(grid_indices + st_idx)
            vision_token_indices.append(np.arange(offset, offset + tokens_per_grid, dtype=np.int64))
            st_idx += grid_extent
            st = offset + tokens_per_grid
        elif item.modality == "video":
            # Locate each temporal frame's `<|video_pad|>` run inside `[span_start, span_end)`.
            frame_offsets: list[int] = []
            if len(item.frame_token_offsets) == grid_t:
                frame_offsets = list(item.frame_token_offsets)
            elif (
                prompt_token_ids is not None
                and vision_start_token_id is not None
                and vision_end_token_id is not None
                and video_token_id is not None
            ):
                cursor = item.span_start
                for _ in range(grid_t):
                    while cursor < item.span_end and int(prompt_token_ids[cursor]) != video_token_id:
                        cursor += 1
                    frame_offsets.append(cursor)
                    cursor += tokens_per_grid
            else:
                # Fallback deterministic offset spacing when token array is omitted in unit tests.
                span_total = item.span_end - item.span_start
                per_frame_stride = max(tokens_per_grid + 2, span_total // max(grid_t, 1))
                for t_idx in range(grid_t):
                    frame_offsets.append(item.span_start + t_idx * per_frame_stride + 1)

            for f_off in frame_offsets:
                text_len = f_off - st
                if text_len > 0:
                    llm_pos_parts.append(
                        np.broadcast_to(np.arange(text_len, dtype=np.int32), (3, text_len))
                        + st_idx
                    )
                    st_idx += text_len
                grid_indices = np.indices((1, llm_h, llm_w), dtype=np.int32).reshape(3, -1)
                llm_pos_parts.append(grid_indices + st_idx)
                vision_token_indices.append(
                    np.arange(f_off, f_off + tokens_per_grid, dtype=np.int64)
                )
                st_idx += grid_extent
                st = f_off + tokens_per_grid
        else:
            raise ValueError(f"unsupported multimodal modality: {item.modality!r}")

    tail_len = prompt_len - st
    if tail_len > 0:
        llm_pos_parts.append(
            np.broadcast_to(np.arange(tail_len, dtype=np.int32), (3, tail_len)) + st_idx
        )
        st_idx += tail_len

    if llm_pos_parts:
        mrope_pos = np.concatenate(llm_pos_parts, axis=1).astype(np.int32, copy=False)
    else:
        mrope_pos = np.broadcast_to(np.arange(prompt_len, dtype=np.int32), (3, prompt_len)).copy()
    delta = int(mrope_pos.max()) + 1 - prompt_len if prompt_len > 0 else 0
    flat_indices = (
        np.concatenate(vision_token_indices, axis=0)
        if vision_token_indices
        else np.empty((0,), dtype=np.int64)
    )
    return mrope_pos, delta, flat_indices


def build_deepseek_v41_token_types(n_llm_h: int, n_llm_w: int) -> np.ndarray:
    """Exact DeepSeek-V4.1 reading-order image span role tensor (`[n_llm_h * (n_llm_w + 1) + 2]`)."""
    roles = [IMAGE_START]
    row = [IMAGE_TOKEN_ROLE] * n_llm_w + [IMAGE_NEW_LINE]
    for _ in range(n_llm_h):
        roles.extend(row)
    roles.append(IMAGE_END)
    return np.asarray(roles, dtype=np.int64)


def preprocess_deepseek_v41_image(
    raw_bytes: bytes,
    *,
    patch_size: int,
    grid_thw: tuple[int, int, int],
    llm_grid_hw: tuple[int, int],
    max_wh_ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode and patchify one image matching `vllm/models/deepseek_v41/common/mm_preprocess.py`.

    Returns:
        - `patches`: `(n_vit_h * n_vit_w, 3, patch_size, patch_size)` float32 normalized to `[-1, 1]`
        - `token_types`: `(n_llm_h * (n_llm_w + 1) + 2,)` int64 delimiter/image role indices
    """
    from PIL import Image, ImageOps

    _, n_vit_h, n_vit_w = grid_thw
    n_llm_h, n_llm_w = llm_grid_hw
    best_h = n_vit_h * patch_size
    best_w = n_vit_w * patch_size

    with Image.open(io.BytesIO(raw_bytes)) as raw_img:
        image = raw_img.convert("RGB")
        if max_wh_ratio is not None and image.width >= max_wh_ratio * image.height:
            image = image.resize((best_w, best_h))
        else:
            image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))
        pixels = np.asarray(image, dtype=np.uint8)

    p = patch_size
    patches_u8 = np.ascontiguousarray(
        pixels.reshape(n_vit_h, p, n_vit_w, p, 3)
        .transpose(0, 2, 4, 1, 3)
        .reshape(n_vit_h * n_vit_w, 3, p, p)
    )
    patches_f32 = (patches_u8.astype(np.float32) * (1.0 / 255.0) - 0.5) * 2.0
    token_types = build_deepseek_v41_token_types(n_llm_h, n_llm_w)
    return patches_f32, token_types
