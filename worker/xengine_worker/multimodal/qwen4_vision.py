# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Standalone PyTorch vision tower and 3D mRoPE helpers for Qwen3-VL / Qwen4-MoE / Qwen4-Exp."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from xengine_worker.multimodal.cache import VisionFeatureCache, make_vision_cache_key
from xengine_worker.multimodal.payload import (
    MultimodalManifest,
    MultimodalManifestItem,
    SlotMultimodalState,
    compute_qwen4_mrope_positions,
    preprocess_qwen4_image,
    preprocess_qwen4_video,
)

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Qwen4VisionConfig:
    """Vision tower + 3D mRoPE configuration parsed from `<model_dir>/config.json`."""

    hidden_size: int
    out_hidden_size: int
    depth: int
    num_heads: int
    intermediate_size: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    in_channels: int
    num_position_embeddings: int
    hidden_act: str
    norm_eps: float
    deepstack_visual_indexes: tuple[int, ...]
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool
    image_token_id: int
    video_token_id: int | None
    vision_start_token_id: int
    vision_end_token_id: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> Qwen4VisionConfig | None:
        cfg_path = model_dir / "config.json"
        if not cfg_path.is_file():
            return None
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if bool(raw.get("language_model_only", False)):
            return None
        vc = raw.get("vision_config")
        if not isinstance(vc, dict):
            return None
        tc = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw
        rope_cfg = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
        if not isinstance(rope_cfg, dict):
            rope_cfg = {}

        mrope_raw = rope_cfg.get("mrope_section")
        if isinstance(mrope_raw, list) and len(mrope_raw) == 3:
            mrope_section = (int(mrope_raw[0]), int(mrope_raw[1]), int(mrope_raw[2]))
        else:
            head_dim = int(tc.get("head_dim", 256))
            partial = float(
                rope_cfg.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            )
            half = max(3, int(round(head_dim * partial)) // 2)
            base = half // 3
            rem = half - 3 * base
            mrope_section = (base + (1 if rem > 0 else 0), base + (1 if rem > 1 else 0), base)
        mrope_interleaved = bool(rope_cfg.get("mrope_interleaved", True))

        image_mean = (0.5, 0.5, 0.5)
        image_std = (0.5, 0.5, 0.5)
        prep_path = model_dir / "preprocessor_config.json"
        if prep_path.is_file():
            prep = json.loads(prep_path.read_text(encoding="utf-8"))
            if isinstance(prep, dict):
                mean_raw = prep.get("image_mean")
                std_raw = prep.get("image_std")
                if isinstance(mean_raw, list) and len(mean_raw) == 3:
                    image_mean = (float(mean_raw[0]), float(mean_raw[1]), float(mean_raw[2]))
                if isinstance(std_raw, list) and len(std_raw) == 3:
                    image_std = (float(std_raw[0]), float(std_raw[1]), float(std_raw[2]))

        deepstack_raw = vc.get("deepstack_visual_indexes") or []
        deepstack_indexes = tuple(int(x) for x in deepstack_raw)

        video_tok_raw = raw.get("video_token_id")
        video_tok_id = int(video_tok_raw) if video_tok_raw is not None else None

        return cls(
            hidden_size=int(vc.get("hidden_size", 1152)),
            out_hidden_size=int(vc.get("out_hidden_size", tc.get("hidden_size", 2560))),
            depth=int(vc.get("depth", vc.get("num_hidden_layers", 27))),
            num_heads=int(vc.get("num_heads", vc.get("num_attention_heads", 16))),
            intermediate_size=int(vc.get("intermediate_size", 4304)),
            patch_size=int(vc.get("patch_size", 16)),
            spatial_merge_size=int(vc.get("spatial_merge_size", 2)),
            temporal_patch_size=int(vc.get("temporal_patch_size", 2)),
            in_channels=int(vc.get("in_channels", vc.get("in_chans", 3))),
            num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
            hidden_act=str(vc.get("hidden_act", "gelu_pytorch_tanh")),
            norm_eps=float(vc.get("layer_norm_eps", tc.get("rms_norm_eps", 1e-6))),
            deepstack_visual_indexes=deepstack_indexes,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
            image_token_id=int(raw.get("image_token_id", 248056)),
            video_token_id=video_tok_id,
            vision_start_token_id=int(raw.get("vision_start_token_id", 248053)),
            vision_end_token_id=int(raw.get("vision_end_token_id", 248054)),
            image_mean=image_mean,
            image_std=image_std,
        )


def _apply_act(x: torch.Tensor, name: str) -> torch.Tensor:
    import torch.nn.functional as F

    norm_name = name.strip().lower()
    if norm_name in ("gelu_pytorch_tanh", "gelu_new", "quick_gelu"):
        return F.gelu(x, approximate="tanh")
    if norm_name == "gelu":
        return F.gelu(x)
    if norm_name in ("silu", "swish"):
        return F.silu(x)
    raise ValueError(f"unsupported Qwen4 vision activation: {name!r}")


def _dequantize_if_fp8(
    tensor: torch.Tensor,
    scale: torch.Tensor | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    import torch

    if scale is None:
        return tensor.to(device=device, dtype=dtype, non_blocking=True).contiguous()
    t_f32 = tensor.to(device=device, dtype=torch.float32)
    s_f32 = scale.to(device=device, dtype=torch.float32)
    if s_f32.ndim == 0 or s_f32.numel() == 1:
        return (t_f32 * s_f32).to(dtype=dtype).contiguous()
    if t_f32.ndim == 2 and s_f32.ndim == 2:
        rows, cols = t_f32.shape
        sr, sc = s_f32.shape
        br = (rows + sr - 1) // sr
        bc = (cols + sc - 1) // sc
        s_exp = s_f32.repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[:rows, :cols]
        return (t_f32 * s_exp).to(dtype=dtype).contiguous()
    return (t_f32 * s_f32).to(dtype=dtype).contiguous()


def _collect_safetensor_keys(
    model_dir: Path, prefixes: tuple[str, ...]
) -> dict[str, tuple[Path, str]]:
    """Map normalized relative key -> `(safetensors_path, full_ckpt_key)`."""
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        quant_index = model_dir / "quant_model_weights.safetensors.index.json"
        if quant_index.is_file():
            index_path = quant_index
    out: dict[str, tuple[Path, str]] = {}
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map", {})
        for full_key, rel_file in wmap.items():
            for pref in prefixes:
                if full_key.startswith(pref):
                    out[full_key[len(pref) :]] = (model_dir / rel_file, full_key)
                    break
        return out

    from safetensors import safe_open

    for sf_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as fh:
            for full_key in fh.keys():
                for pref in prefixes:
                    if full_key.startswith(pref):
                        out[full_key[len(pref) :]] = (sf_path, full_key)
                        break
    return out


def _pos_embed_interpolate_native(
    embed_weight: torch.Tensor,
    t: int,
    h: int,
    w: int,
    num_grid_per_side: int,
    m_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Bilinear position-embedding interpolation in Qwen3-VL spatial-merge order."""
    import torch

    if h % m_size != 0 or w % m_size != 0:
        raise ValueError(f"grid ({h}, {w}) must be divisible by spatial_merge_size={m_size}")
    hidden_dim = embed_weight.shape[1]
    device = embed_weight.device

    h_idxs = torch.linspace(0, num_grid_per_side - 1, h, dtype=torch.float32, device=device)
    w_idxs = torch.linspace(0, num_grid_per_side - 1, w, dtype=torch.float32, device=device)

    h_floor = h_idxs.to(torch.long)
    w_floor = w_idxs.to(torch.long)
    h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
    w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

    dh = h_idxs - h_floor
    dw = w_idxs - w_floor

    dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
    h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
    h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

    w11 = dh_grid * dw_grid
    w10 = dh_grid - w11
    w01 = dw_grid - w11
    w00 = 1.0 - dh_grid - w01

    h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
    w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
    indices = (h_grid * num_grid_per_side + w_grid).reshape(4, -1)
    weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1).to(dtype=dtype)

    embeds = embed_weight[indices] * weights
    combined = embeds.sum(dim=0)
    combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
    combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
    return combined.expand(t, -1, -1).reshape(-1, hidden_dim).to(dtype=dtype)


def _apply_neox_rotary_vision(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply NeoX rotate_half rotary embedding to `[seq_len, num_heads, head_dim]`."""
    import torch

    orig_dtype = x.dtype
    xf = x.float()
    c = cos.unsqueeze(1).float()
    s = sin.unsqueeze(1).float()
    x1, x2 = xf.chunk(2, dim=-1)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return torch.cat([o1, o2], dim=-1).to(orig_dtype)


@dataclass
class _Qwen4VisionBlockWeights:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    qkv_w: torch.Tensor
    qkv_b: torch.Tensor
    proj_w: torch.Tensor
    proj_b: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor


@dataclass
class _Qwen4MergerWeights:
    norm_w: torch.Tensor
    norm_b: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor
    use_postshuffle_norm: bool


class Qwen4VisionTower:
    """Standalone PyTorch implementation of `Qwen3_VisionTransformer` for Qwen4-MoE & Qwen4-Exp."""

    def __init__(
        self,
        cfg: Qwen4VisionConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        patch_proj_w: torch.Tensor,
        patch_proj_b: torch.Tensor,
        pos_embed_w: torch.Tensor,
        blocks: list[_Qwen4VisionBlockWeights],
        merger: _Qwen4MergerWeights,
        deepstack_mergers: list[_Qwen4MergerWeights],
    ) -> None:
        import torch

        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.num_grid_per_side = int(round(math.isqrt(cfg.num_position_embeddings)))
        self.patch_proj_w = patch_proj_w
        self.patch_proj_b = patch_proj_b
        self.pos_embed_w = pos_embed_w
        self.blocks = blocks
        self.merger = merger
        self.deepstack_mergers = deepstack_mergers
        self._deepstack_index_map: dict[int, int] = {
            layer_idx: ds_i for ds_i, layer_idx in enumerate(cfg.deepstack_visual_indexes)
        }

        # Precompute 1D vision rotary frequency table (`partial_rotary_factor=0.5`, base=10000).
        rotary_dim = self.head_dim // 2
        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim))
        )
        max_grid = 2048
        t = torch.arange(max_grid, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self._rot_cos_table = freqs.cos().to(device=device, dtype=torch.float32).contiguous()
        self._rot_sin_table = freqs.sin().to(device=device, dtype=torch.float32).contiguous()
        self._rot_pos_cache: dict[tuple[int, int], torch.Tensor] = {}
        self._feature_cache: VisionFeatureCache = VisionFeatureCache.from_env()

    @classmethod
    def load_from_model_dir(
        cls,
        model_dir: Path,
        cfg: Qwen4VisionConfig,
        *,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> Qwen4VisionTower:
        import torch
        from safetensors import safe_open

        target_dtype = torch.bfloat16 if dtype is None else dtype
        key_map = _collect_safetensor_keys(model_dir, prefixes=("model.visual.", "visual."))
        if not key_map:
            raise FileNotFoundError(
                f"no vision weights found under `model.visual.*` or `visual.*` in {model_dir}"
            )

        by_file: dict[Path, list[tuple[str, str]]] = {}
        for rel_key, (sf_path, full_key) in key_map.items():
            by_file.setdefault(sf_path, []).append((rel_key, full_key))

        raw_cpu: dict[str, torch.Tensor] = {}
        for sf_path, entries in by_file.items():
            with safe_open(str(sf_path), framework="pt", device="cpu") as fh:
                for rel_key, full_key in entries:
                    raw_cpu[rel_key] = fh.get_tensor(full_key)

        def _take(name: str) -> torch.Tensor:
            if name not in raw_cpu:
                raise KeyError(f"missing Qwen4 vision weight {name!r} in {model_dir}")
            w = raw_cpu.pop(name)
            scale = raw_cpu.pop(f"{name}_scale_inv", None)
            if scale is None and name.endswith(".weight"):
                scale = raw_cpu.pop(f"{name[:-7]}.scale", None)
            return _dequantize_if_fp8(w, scale, dtype=target_dtype, device=device)

        def _take_opt_bias(name: str, dim: int) -> torch.Tensor:
            if name in raw_cpu:
                return raw_cpu.pop(name).to(device=device, dtype=target_dtype).contiguous()
            return torch.zeros((dim,), dtype=target_dtype, device=device)

        proj_raw = _take("patch_embed.proj.weight")
        patch_proj_w = proj_raw.reshape(cfg.hidden_size, -1).contiguous()
        patch_proj_b = _take_opt_bias("patch_embed.proj.bias", cfg.hidden_size)
        pos_embed_w = _take("pos_embed.weight")

        blocks: list[_Qwen4VisionBlockWeights] = []
        for idx in range(cfg.depth):
            p = f"blocks.{idx}"
            if f"{p}.attn.qkv.weight" in raw_cpu:
                qkv_w = _take(f"{p}.attn.qkv.weight")
                qkv_b = _take_opt_bias(f"{p}.attn.qkv.bias", 3 * cfg.hidden_size)
            else:
                q_w = _take(f"{p}.attn.q.weight")
                k_w = _take(f"{p}.attn.k.weight")
                v_w = _take(f"{p}.attn.v.weight")
                qkv_w = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
                q_b = _take_opt_bias(f"{p}.attn.q.bias", cfg.hidden_size)
                k_b = _take_opt_bias(f"{p}.attn.k.bias", cfg.hidden_size)
                v_b = _take_opt_bias(f"{p}.attn.v.bias", cfg.hidden_size)
                qkv_b = torch.cat([q_b, k_b, v_b], dim=0).contiguous()
            blocks.append(
                _Qwen4VisionBlockWeights(
                    norm1_w=_take(f"{p}.norm1.weight"),
                    norm1_b=_take_opt_bias(f"{p}.norm1.bias", cfg.hidden_size),
                    norm2_w=_take(f"{p}.norm2.weight"),
                    norm2_b=_take_opt_bias(f"{p}.norm2.bias", cfg.hidden_size),
                    qkv_w=qkv_w,
                    qkv_b=qkv_b,
                    proj_w=_take(f"{p}.attn.proj.weight"),
                    proj_b=_take_opt_bias(f"{p}.attn.proj.bias", cfg.hidden_size),
                    fc1_w=_take(f"{p}.mlp.linear_fc1.weight"),
                    fc1_b=_take_opt_bias(f"{p}.mlp.linear_fc1.bias", cfg.intermediate_size),
                    fc2_w=_take(f"{p}.mlp.linear_fc2.weight"),
                    fc2_b=_take_opt_bias(f"{p}.mlp.linear_fc2.bias", cfg.hidden_size),
                )
            )

        merged_dim = cfg.hidden_size * (cfg.spatial_merge_size**2)

        def _load_merger(prefix: str, *, postshuffle: bool) -> _Qwen4MergerWeights:
            norm_dim = merged_dim if postshuffle else cfg.hidden_size
            return _Qwen4MergerWeights(
                norm_w=_take(f"{prefix}.norm.weight"),
                norm_b=_take_opt_bias(f"{prefix}.norm.bias", norm_dim),
                fc1_w=_take(f"{prefix}.linear_fc1.weight"),
                fc1_b=_take_opt_bias(f"{prefix}.linear_fc1.bias", merged_dim),
                fc2_w=_take(f"{prefix}.linear_fc2.weight"),
                fc2_b=_take_opt_bias(f"{prefix}.linear_fc2.bias", cfg.out_hidden_size),
                use_postshuffle_norm=postshuffle,
            )

        merger = _load_merger("merger", postshuffle=False)
        deepstack_mergers = [
            _load_merger(f"deepstack_merger_list.{ds_i}", postshuffle=True)
            for ds_i in range(len(cfg.deepstack_visual_indexes))
        ]
        return cls(
            cfg,
            device=device,
            dtype=target_dtype,
            patch_proj_w=patch_proj_w,
            patch_proj_b=patch_proj_b,
            pos_embed_w=pos_embed_w,
            blocks=blocks,
            merger=merger,
            deepstack_mergers=deepstack_mergers,
        )

    def _rot_pos_ids(self, h: int, w: int) -> torch.Tensor:
        import torch

        key = (h, w)
        cached = self._rot_pos_cache.get(key)
        if cached is not None:
            return cached
        m = self.cfg.spatial_merge_size
        h_div = h // m
        w_div = w // m
        hpos = np.broadcast_to(np.arange(h, dtype=np.int64).reshape(h, 1), (h, w))
        hpos = hpos.reshape(h_div, m, w_div, m).transpose(0, 2, 1, 3).reshape(-1)
        wpos = np.broadcast_to(np.arange(w, dtype=np.int64).reshape(1, w), (h, w))
        wpos = wpos.reshape(h_div, m, w_div, m).transpose(0, 2, 1, 3).reshape(-1)
        out = torch.from_numpy(np.stack([hpos, wpos], axis=-1)).to(
            device=self.device, dtype=torch.int64
        )
        self._rot_pos_cache[key] = out
        return out

    def _rot_cos_sin(self, grid_thw: list[tuple[int, int, int]]) -> tuple[torch.Tensor, torch.Tensor]:
        import torch

        pos_parts = [
            self._rot_pos_ids(h, w) if t == 1 else self._rot_pos_ids(h, w).repeat(t, 1)
            for t, h, w in grid_thw
        ]
        pos_ids = torch.cat(pos_parts, dim=0)
        cos = self._rot_cos_table[pos_ids].flatten(1)
        sin = self._rot_sin_table[pos_ids].flatten(1)
        return cos, sin

    def _run_merger(self, x: torch.Tensor, m: _Qwen4MergerWeights) -> torch.Tensor:
        import torch.nn.functional as F

        merged_dim = self.cfg.hidden_size * (self.cfg.spatial_merge_size**2)
        if m.use_postshuffle_norm:
            h = F.layer_norm(
                x.reshape(-1, merged_dim), (merged_dim,), m.norm_w, m.norm_b, self.cfg.norm_eps
            )
        else:
            h = F.layer_norm(
                x, (self.cfg.hidden_size,), m.norm_w, m.norm_b, self.cfg.norm_eps
            ).reshape(-1, merged_dim)
        h = F.gelu(F.linear(h, m.fc1_w, m.fc1_b))
        return F.linear(h, m.fc2_w, m.fc2_b)

    def forward(
        self,
        pixel_patches: torch.Tensor,
        grid_thw: list[tuple[int, int, int]],
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode flattened patches `[N_patches, C*tp*p*p]` -> `(vision_embeds, deepstack_list)`."""
        import torch
        import torch.nn.functional as F

        x = F.linear(pixel_patches.to(device=self.device, dtype=self.dtype), self.patch_proj_w, self.patch_proj_b)
        pos_parts = [
            _pos_embed_interpolate_native(
                self.pos_embed_w,
                t,
                h,
                w,
                self.num_grid_per_side,
                self.cfg.spatial_merge_size,
                self.dtype,
            )
            for t, h, w in grid_thw
        ]
        x = x + torch.cat(pos_parts, dim=0)
        rot_cos, rot_sin = self._rot_cos_sin(grid_thw)

        # Bidirectional attention spans (one span per temporal patch frame)
        spans: list[tuple[int, int]] = []
        cursor = 0
        for t, h, w in grid_thw:
            frame_len = h * w
            for _ in range(t):
                spans.append((cursor, cursor + frame_len))
                cursor += frame_len

        num_heads = self.cfg.num_heads
        head_dim = self.head_dim
        hidden_size = self.cfg.hidden_size
        deepstack_outputs: list[torch.Tensor] = []

        for layer_idx, blk in enumerate(self.blocks):
            normed1 = F.layer_norm(x, (hidden_size,), blk.norm1_w, blk.norm1_b, self.cfg.norm_eps)
            qkv = F.linear(normed1, blk.qkv_w, blk.qkv_b).reshape(-1, 3, num_heads, head_dim)
            q, k, v = qkv.unbind(dim=1)
            q = _apply_neox_rotary_vision(q, rot_cos, rot_sin)
            k = _apply_neox_rotary_vision(k, rot_cos, rot_sin)

            if len(spans) == 1:
                qh = q.transpose(0, 1).unsqueeze(0)
                kh = k.transpose(0, 1).unsqueeze(0)
                vh = v.transpose(0, 1).unsqueeze(0)
                attn_out = (
                    F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
                    .squeeze(0)
                    .transpose(0, 1)
                    .reshape(-1, hidden_size)
                )
            else:
                out_parts = []
                for s0, s1 in spans:
                    qh = q[s0:s1].transpose(0, 1).unsqueeze(0)
                    kh = k[s0:s1].transpose(0, 1).unsqueeze(0)
                    vh = v[s0:s1].transpose(0, 1).unsqueeze(0)
                    part = (
                        F.scaled_dot_product_attention(qh, kh, vh, is_causal=False)
                        .squeeze(0)
                        .transpose(0, 1)
                        .reshape(s1 - s0, hidden_size)
                    )
                    out_parts.append(part)
                attn_out = torch.cat(out_parts, dim=0)

            x = x + F.linear(attn_out, blk.proj_w, blk.proj_b)

            normed2 = F.layer_norm(x, (hidden_size,), blk.norm2_w, blk.norm2_b, self.cfg.norm_eps)
            mlp_h = _apply_act(F.linear(normed2, blk.fc1_w, blk.fc1_b), self.cfg.hidden_act)
            x = x + F.linear(mlp_h, blk.fc2_w, blk.fc2_b)

            ds_idx = self._deepstack_index_map.get(layer_idx)
            if ds_idx is not None:
                deepstack_outputs.append(self._run_merger(x, self.deepstack_mergers[ds_idx]))

        vision_embeds = self._run_merger(x, self.merger)
        return vision_embeds, deepstack_outputs

    def encode_manifest(
        self,
        manifest: MultimodalManifest,
        *,
        cached_prefix_tokens: int = 0,
        prompt_token_ids: np.ndarray | None = None,
    ) -> SlotMultimodalState:
        """Preprocess and encode all uncached images/videos in `manifest` onto `self.device`."""
        import torch

        mrope_pos_np, delta, flat_indices_np = compute_qwen4_mrope_positions(
            manifest.prompt_len,
            manifest.items,
            prompt_token_ids=prompt_token_ids,
            vision_start_token_id=self.cfg.vision_start_token_id,
            vision_end_token_id=self.cfg.vision_end_token_id,
            video_token_id=self.cfg.video_token_id,
        )
        mrope_pos_gpu = torch.from_numpy(np.ascontiguousarray(mrope_pos_np, dtype=np.int32)).to(
            device=self.device, non_blocking=True
        )

        # APC fast-path: if every multimodal span is strictly covered by cached KV prefix, skip ViT.
        all_cached = all(item.span_end <= cached_prefix_tokens for item in manifest.items)
        if not manifest.items or all_cached:
            return SlotMultimodalState(
                prompt_len=manifest.prompt_len,
                mrope_position_delta=delta,
                token_positions_gpu=None,
                vision_embeds_gpu=None,
                deepstack_embeds_gpu=None,
                mrope_positions_gpu=mrope_pos_gpu,
            )

        sorted_items = sorted(manifest.items, key=lambda it: it.span_start)
        total_expected = sum(it.num_vision_tokens for it in sorted_items)
        if total_expected != int(flat_indices_np.shape[0]):
            raise RuntimeError(
                f"Qwen4 vision token count mismatch: manifest items sum to {total_expected} "
                f"rows, mRoPE planner allocated {flat_indices_np.shape[0]} placeholders"
            )

        feature_cache = getattr(self, "_feature_cache", None)
        resolved: list[tuple[np.ndarray, torch.Tensor | None, torch.Tensor | None] | None] = []
        miss_slots: list[tuple[int, MultimodalManifestItem, tuple[object, ...]]] = []
        pos_cursor = 0
        for item in sorted_items:
            item_pos = flat_indices_np[pos_cursor : pos_cursor + item.num_vision_tokens]
            pos_cursor += item.num_vision_tokens
            if item.span_end <= cached_prefix_tokens:
                continue
            cache_key = make_vision_cache_key("qwen4_vl", item)
            cached = (
                feature_cache.get(cache_key, device=self.device)
                if feature_cache is not None
                else None
            )
            if cached is not None:
                c_emb, c_ds = cached
                if int(c_emb.shape[0]) == item.num_vision_tokens:
                    resolved.append((item_pos, c_emb, c_ds))
                    continue
            slot_idx = len(resolved)
            resolved.append((item_pos, None, None))
            miss_slots.append((slot_idx, item, cache_key))

        if miss_slots:
            patch_list: list[np.ndarray] = []
            grid_list: list[tuple[int, int, int]] = []
            for _, item, _ in miss_slots:
                if item.modality == "image":
                    patches = preprocess_qwen4_image(
                        item.frames[0],
                        patch_size=self.cfg.patch_size,
                        spatial_merge_size=self.cfg.spatial_merge_size,
                        temporal_patch_size=self.cfg.temporal_patch_size,
                        grid_thw=item.grid_thw,
                        image_mean=self.cfg.image_mean,
                        image_std=self.cfg.image_std,
                    )
                elif item.modality == "video":
                    patches = preprocess_qwen4_video(
                        item.frames,
                        patch_size=self.cfg.patch_size,
                        spatial_merge_size=self.cfg.spatial_merge_size,
                        temporal_patch_size=self.cfg.temporal_patch_size,
                        grid_thw=item.grid_thw,
                        image_mean=self.cfg.image_mean,
                        image_std=self.cfg.image_std,
                    )
                else:
                    raise ValueError(f"unsupported Qwen4 multimodal modality: {item.modality!r}")
                patch_list.append(patches)
                grid_list.append(item.grid_thw)

            patches_cpu = torch.from_numpy(np.concatenate(patch_list, axis=0))
            with torch.inference_mode():
                miss_embeds, miss_ds_list = self.forward(patches_cpu, grid_list)

            miss_expected = sum(it.num_vision_tokens for _, it, _ in miss_slots)
            if int(miss_embeds.shape[0]) != miss_expected:
                raise RuntimeError(
                    f"Qwen4 vision token count mismatch: encoder emitted {miss_embeds.shape[0]} "
                    f"rows, prompt allocated {miss_expected} placeholders"
                )
            miss_ds_stacked = torch.stack(miss_ds_list, dim=0).contiguous() if miss_ds_list else None
            row_off = 0
            for slot_idx, item, cache_key in miss_slots:
                row_end = row_off + item.num_vision_tokens
                item_emb = miss_embeds[row_off:row_end].contiguous()
                item_ds = (
                    miss_ds_stacked[:, row_off:row_end, :].contiguous()
                    if miss_ds_stacked is not None
                    else None
                )
                row_off = row_end
                if feature_cache is not None:
                    feature_cache.put(cache_key, item_emb, item_ds)
                prev = resolved[slot_idx]
                assert prev is not None
                resolved[slot_idx] = (prev[0], item_emb, item_ds)

        if not resolved:
            return SlotMultimodalState(
                prompt_len=manifest.prompt_len,
                mrope_position_delta=delta,
                token_positions_gpu=None,
                vision_embeds_gpu=None,
                deepstack_embeds_gpu=None,
                mrope_positions_gpu=mrope_pos_gpu,
            )

        pos_parts = [r[0] for r in resolved if r is not None]
        emb_parts = [r[1] for r in resolved if r is not None and r[1] is not None]
        ds_parts = [r[2] for r in resolved if r is not None and r[2] is not None]

        vision_embeds = (
            emb_parts[0] if len(emb_parts) == 1 else torch.cat(emb_parts, dim=0)
        ).contiguous()
        ds_gpu = (
            (ds_parts[0] if len(ds_parts) == 1 else torch.cat(ds_parts, dim=1)).contiguous()
            if len(ds_parts) == len(emb_parts) and ds_parts
            else None
        )
        token_pos_cpu = np.ascontiguousarray(np.concatenate(pos_parts, axis=0), dtype=np.int64)
        token_pos_gpu = torch.from_numpy(token_pos_cpu).to(device=self.device, non_blocking=True)
        return SlotMultimodalState(
            prompt_len=manifest.prompt_len,
            mrope_position_delta=delta,
            token_positions_gpu=token_pos_gpu,
            vision_embeds_gpu=vision_embeds,
            token_positions_cpu=token_pos_cpu,
            deepstack_embeds_gpu=ds_gpu,
            mrope_positions_gpu=mrope_pos_gpu,
        )


def build_qwen4_mrope_cos_sin_for_rows(
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    mrope_pos_3xn: torch.Tensor,
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool,
    *,
    half_dim_table: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-row `[rows, rotary_dim]` (or `[rows, rotary_dim // 2]` when
    `half_dim_table=True`) 3D mRoPE `cos`/`sin` tensors on device."""
    import torch

    if half_dim_table:
        half = cos_table.shape[1]
        cos_half = cos_table
        sin_half = sin_table
    else:
        rotary_dim = cos_table.shape[1]
        half = rotary_dim // 2
        cos_half = cos_table[:, :half]
        sin_half = sin_table[:, :half]
    max_pos = cos_table.shape[0] - 1
    pos_i64 = mrope_pos_3xn.to(torch.int64).clamp(min=0, max=max_pos)

    ct = cos_half.index_select(0, pos_i64[0])
    ch = cos_half.index_select(0, pos_i64[1])
    cw = cos_half.index_select(0, pos_i64[2])

    st = sin_half.index_select(0, pos_i64[0])
    sh = sin_half.index_select(0, pos_i64[1])
    sw = sin_half.index_select(0, pos_i64[2])

    s_t, s_h, s_w = mrope_section
    if mrope_interleaved:
        offs = torch.arange(half, device=cos_table.device, dtype=torch.int64)
        h_mask = ((offs % 3) == 1) & (offs < 3 * s_h)
        w_mask = ((offs % 3) == 2) & (offs < 3 * s_w)
        c_comb = torch.where(h_mask[None, :], ch, ct)
        c_comb = torch.where(w_mask[None, :], cw, c_comb)
        s_comb = torch.where(h_mask[None, :], sh, st)
        s_comb = torch.where(w_mask[None, :], sw, s_comb)
    else:
        c_comb = torch.cat([ct[:, :s_t], ch[:, s_t : s_t + s_h], cw[:, s_t + s_h :]], dim=-1)
        s_comb = torch.cat([st[:, :s_t], sh[:, s_t : s_t + s_h], sw[:, s_t + s_h :]], dim=-1)

    if half_dim_table:
        return c_comb.contiguous(), s_comb.contiguous()
    cos_row = torch.cat([c_comb, c_comb], dim=-1).contiguous()
    sin_row = torch.cat([s_comb, s_comb], dim=-1).contiguous()
    return cos_row, sin_row


def merge_qwen4_multimodal_prefill(
    *,
    slot_states: dict[int, SlotMultimodalState],
    emb: torch.Tensor,
    q_start_np: np.ndarray,
    slot_np: np.ndarray,
    pos_np: np.ndarray,
    positions_gpu: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    mrope_section: tuple[int, int, int],
    mrope_interleaved: bool,
    half_dim_table: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Scatter staged Qwen4 vision embeddings into `emb` (in-place) and build per-row mRoPE
    `cos`/`sin` + optional DeepStack `[L_ds, rows, H]` tensor for a varlen prefill/mixed step."""
    import torch

    rows, hidden_size = emb.shape
    num_seqs = len(q_start_np) - 1
    mrope_pos_3xn = positions_gpu.to(torch.int32).unsqueeze(0).expand(3, rows).clone()

    deepstack_levels = 0
    for s_i in range(num_seqs):
        beg = int(q_start_np[s_i])
        slot = int(slot_np[beg])
        st = slot_states.get(slot)
        if st is not None and st.deepstack_embeds_gpu is not None:
            deepstack_levels = max(deepstack_levels, int(st.deepstack_embeds_gpu.shape[0]))

    deepstack_buf: torch.Tensor | None = (
        torch.zeros((deepstack_levels, rows, hidden_size), dtype=emb.dtype, device=emb.device)
        if deepstack_levels > 0
        else None
    )

    any_mrope = False
    for s_i in range(num_seqs):
        beg = int(q_start_np[s_i])
        end = int(q_start_np[s_i + 1])
        if end <= beg:
            continue
        slot = int(slot_np[beg])
        st = slot_states.get(slot)
        if st is None:
            continue

        any_mrope = True
        seq_pos = positions_gpu[beg:end].to(torch.int64)
        p_beg = int(pos_np[beg])
        p_end = int(pos_np[end - 1]) + 1

        if st.mrope_positions_gpu is not None:
            in_prompt = seq_pos < st.prompt_len
            clamped = seq_pos.clamp(min=0, max=max(0, st.prompt_len - 1))
            prompt_3d = st.mrope_positions_gpu.index_select(1, clamped)
            decode_3d = (seq_pos.to(torch.int32) + int(st.mrope_position_delta)).unsqueeze(0).expand(3, -1)
            mrope_pos_3xn[:, beg:end] = torch.where(in_prompt.unsqueeze(0), prompt_3d, decode_3d)
        else:
            mrope_pos_3xn[:, beg:end] = (
                (seq_pos.to(torch.int32) + int(st.mrope_position_delta)).unsqueeze(0).expand(3, -1)
            )

        if st.token_positions_gpu is not None and st.vision_embeds_gpu is not None:
            if p_beg < st.prompt_len:
                # Zero-sync O(log N) slice of pre-encoded vision tokens overlapping `[p_beg, p_end)`.
                tok_pos = st.token_positions_gpu
                tok_pos_cpu = st.token_positions_cpu
                if tok_pos_cpu is not None:
                    lo = int(np.searchsorted(tok_pos_cpu, p_beg, side="left"))
                    hi = int(np.searchsorted(tok_pos_cpu, p_end, side="left"))
                    if hi > lo:
                        dst_rows = (tok_pos[lo:hi] - p_beg + beg).to(torch.int64)
                        src_emb = st.vision_embeds_gpu[lo:hi].to(emb.dtype)
                        emb.index_copy_(0, dst_rows, src_emb)
                        if deepstack_buf is not None and st.deepstack_embeds_gpu is not None:
                            for lvl in range(st.deepstack_embeds_gpu.shape[0]):
                                ds_src = st.deepstack_embeds_gpu[lvl, lo:hi].to(emb.dtype)
                                deepstack_buf[lvl].index_copy_(0, dst_rows, ds_src)
                else:
                    # Sync-free fallback when `token_positions_cpu` is absent:
                    # route masked-out indices to an extra throwaway row so valid rows never collide.
                    chunk_len = end - beg
                    mask = (tok_pos >= p_beg) & (tok_pos < p_end)
                    rel_dst = torch.where(
                        mask,
                        (tok_pos - p_beg).to(torch.int64),
                        torch.full_like(tok_pos, chunk_len, dtype=torch.int64),
                    )
                    chunk_pad = torch.empty(
                        (chunk_len + 1, emb.shape[1]), dtype=emb.dtype, device=emb.device
                    )
                    chunk_pad[:chunk_len].copy_(emb[beg:end])
                    chunk_pad.index_copy_(0, rel_dst, st.vision_embeds_gpu.to(emb.dtype))
                    emb[beg:end].copy_(chunk_pad[:chunk_len])
                    if deepstack_buf is not None and st.deepstack_embeds_gpu is not None:
                        for lvl in range(st.deepstack_embeds_gpu.shape[0]):
                            chunk_pad[:chunk_len].copy_(deepstack_buf[lvl][beg:end])
                            chunk_pad.index_copy_(
                                0, rel_dst, st.deepstack_embeds_gpu[lvl].to(emb.dtype)
                            )
                            deepstack_buf[lvl][beg:end].copy_(chunk_pad[:chunk_len])

    if not any_mrope:
        return None, None, None
    cos_row, sin_row = build_qwen4_mrope_cos_sin_for_rows(
        cos_table,
        sin_table,
        mrope_pos_3xn,
        mrope_section,
        mrope_interleaved,
        half_dim_table=half_dim_table,
    )
    return cos_row, sin_row, deepstack_buf
