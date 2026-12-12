# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Standalone multimodal vision encoding, preprocessing, and mRoPE helpers for `xengine_worker`."""

from xengine_worker.multimodal.cache import (
    VisionFeatureCache,
    compute_item_content_hash,
    make_vision_cache_key,
)
from xengine_worker.multimodal.deepseek_v41_vision import (
    DeepSeekV41VisionConfig,
    DeepSeekV41VisionTower,
    merge_deepseek_multimodal_prefill,
)
from xengine_worker.multimodal.payload import (
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    IMAGE_TOKEN_ROLE,
    MM_BINARY_MAGIC,
    MultimodalManifest,
    MultimodalManifestItem,
    SlotMultimodalState,
    build_deepseek_v41_token_types,
    compute_qwen4_mrope_positions,
    load_staged_manifest,
    preprocess_deepseek_v41_image,
    preprocess_qwen4_image,
    preprocess_qwen4_video,
)
from xengine_worker.multimodal.qwen4_vision import (
    Qwen4VisionConfig,
    Qwen4VisionTower,
    build_qwen4_mrope_cos_sin_for_rows,
    merge_qwen4_multimodal_prefill,
)

__all__ = [
    "DeepSeekV41VisionConfig",
    "DeepSeekV41VisionTower",
    "IMAGE_END",
    "IMAGE_NEW_LINE",
    "IMAGE_START",
    "IMAGE_TOKEN_ROLE",
    "MM_BINARY_MAGIC",
    "MultimodalManifest",
    "MultimodalManifestItem",
    "Qwen4VisionConfig",
    "Qwen4VisionTower",
    "SlotMultimodalState",
    "VisionFeatureCache",
    "build_deepseek_v41_token_types",
    "build_qwen4_mrope_cos_sin_for_rows",
    "compute_item_content_hash",
    "compute_qwen4_mrope_positions",
    "load_staged_manifest",
    "make_vision_cache_key",
    "merge_deepseek_multimodal_prefill",
    "merge_qwen4_multimodal_prefill",
    "preprocess_deepseek_v41_image",
    "preprocess_qwen4_image",
    "preprocess_qwen4_video",
]
