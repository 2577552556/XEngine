# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Standalone PyTorch vision tower (ViT + Aligner + delimiters) for DeepSeek-V4.1-Flash."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from xengine_worker.multimodal.cache import VisionFeatureCache, make_vision_cache_key
from xengine_worker.multimodal.payload import (
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_TOKEN_ROLE,
    MultimodalManifest,
    SlotMultimodalState,
    preprocess_deepseek_v41_image,
)

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class DeepSeekV41VisionConfig:
    """DeepSeek-V4.1 vision tower configuration parsed from `<model_dir>/config.json`."""

    vision_dim: int
    vision_n_layers: int
    vision_n_heads: int
    vision_inter_dim: int
    vision_patch_size: int
    vision_rope_theta: float
    vision_downsample_ratio: int
    hidden_size: int
    image_token_id: int
    max_wh_ratio: float | None = None

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> DeepSeekV41VisionConfig | None:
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
        image_tok_raw = raw.get("image_token_id", vc.get("image_token_id", tc.get("image_token_id")))
        if image_tok_raw is None:
            image_tok_raw = 129264
        max_wh_raw = vc.get("max_wh_ratio", raw.get("max_wh_ratio"))
        return cls(
            vision_dim=int(vc.get("hidden_size", raw.get("vision_dim", 1024))),
            vision_n_layers=int(vc.get("num_hidden_layers", raw.get("vision_n_layers", 32))),
            vision_n_heads=int(vc.get("num_attention_heads", raw.get("vision_n_heads", 16))),
            vision_inter_dim=int(vc.get("intermediate_size", raw.get("vision_inter_dim", 2816))),
            vision_patch_size=int(vc.get("patch_size", raw.get("vision_patch_size", 14))),
            vision_rope_theta=float(vc.get("rope_theta", raw.get("vision_rope_theta", 10000.0))),
            vision_downsample_ratio=int(
                vc.get("downsample_ratio", raw.get("vision_downsample_ratio", 3))
            ),
            hidden_size=int(tc.get("hidden_size", raw.get("hidden_size", 5120))),
            image_token_id=int(image_tok_raw),
            max_wh_ratio=float(max_wh_raw) if max_wh_raw is not None else None,
        )


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    import torch

    orig_dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * weight.float()).to(orig_dtype)


def _compute_vision_cos_sin(
    n_h: int, n_w: int, dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
    hpos = torch.arange(n_h, dtype=torch.float32).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w, dtype=torch.float32).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1) * inv_freq
    freqs = freqs.flatten(1)
    cos = freqs.cos().unsqueeze(1).to(device=device, non_blocking=True).contiguous()
    sin = freqs.sin().unsqueeze(1).to(device=device, non_blocking=True).contiguous()
    return cos, sin


def _apply_vision_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    import torch

    orig_dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(orig_dtype)


def _collect_deepseek_vision_keys(model_dir: Path) -> dict[str, tuple[Path, str]]:
    """Collect `vision.*`, `aligner.*`, and `image_{start,newline,end}` safetensors keys."""
    wanted_exact = {"image_start", "image_newline", "image_end"}
    wanted_prefixes = ("vision.", "aligner.")

    def _normalize(full_key: str) -> str | None:
        key = full_key[6:] if full_key.startswith("model.") else full_key
        if key in wanted_exact or key.startswith(wanted_prefixes):
            return key
        return None

    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.is_file():
        quant_index = model_dir / "quant_model_weights.safetensors.index.json"
        if quant_index.is_file():
            index_path = quant_index
    out: dict[str, tuple[Path, str]] = {}
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        for full_key, rel_file in idx.get("weight_map", {}).items():
            norm = _normalize(full_key)
            if norm is not None:
                out[norm] = (model_dir / rel_file, full_key)
        return out

    from safetensors import safe_open

    for sf_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as fh:
            for full_key in fh.keys():
                norm = _normalize(full_key)
                if norm is not None:
                    out[norm] = (sf_path, full_key)
    return out


@dataclass
class _DeepSeekVisionBlockWeights:
    norm1_w: torch.Tensor
    norm2_w: torch.Tensor
    wqkv_w: torch.Tensor
    wqkv_b: torch.Tensor
    wo_w: torch.Tensor
    wo_b: torch.Tensor
    w1_w: torch.Tensor
    w2_w: torch.Tensor


class DeepSeekV41VisionTower:
    """Standalone PyTorch implementation of `DeepseekV4ViT` + `DeepseekV4Aligner` + delimiters."""

    def __init__(
        self,
        cfg: DeepSeekV41VisionConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        patch_w: torch.Tensor,
        patch_b: torch.Tensor,
        blocks: list[_DeepSeekVisionBlockWeights],
        final_norm_w: torch.Tensor,
        aligner_w1_w: torch.Tensor,
        aligner_w1_b: torch.Tensor,
        aligner_w2_w: torch.Tensor,
        aligner_w2_b: torch.Tensor,
        image_start: torch.Tensor,
        image_newline: torch.Tensor,
        image_end: torch.Tensor,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.head_dim = cfg.vision_dim // cfg.vision_n_heads
        self.rope_dim = self.head_dim // 2
        self.patch_w = patch_w
        self.patch_b = patch_b
        self.blocks = blocks
        self.final_norm_w = final_norm_w
        self.aligner_w1_w = aligner_w1_w
        self.aligner_w1_b = aligner_w1_b
        self.aligner_w2_w = aligner_w2_w
        self.aligner_w2_b = aligner_w2_b
        self.image_start = image_start
        self.image_newline = image_newline
        self.image_end = image_end
        self._cos_sin_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._feature_cache: VisionFeatureCache = VisionFeatureCache.from_env()

    @classmethod
    def load_from_model_dir(
        cls,
        model_dir: Path,
        cfg: DeepSeekV41VisionConfig,
        *,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> DeepSeekV41VisionTower:
        import torch
        from safetensors import safe_open

        target_dtype = torch.bfloat16 if dtype is None else dtype
        key_map = _collect_deepseek_vision_keys(model_dir)
        if not key_map:
            raise FileNotFoundError(
                f"no DeepSeek-V4.1 vision weights found under `vision.*`/`aligner.*` in {model_dir}"
            )

        by_file: dict[Path, list[tuple[str, str]]] = {}
        for rel_key, (sf_path, full_key) in key_map.items():
            by_file.setdefault(sf_path, []).append((rel_key, full_key))

        raw_cpu: dict[str, torch.Tensor] = {}
        for sf_path, entries in by_file.items():
            with safe_open(str(sf_path), framework="pt", device="cpu") as fh:
                for rel_key, full_key in entries:
                    raw_cpu[rel_key] = fh.get_tensor(full_key)

        def _take(name: str, *, out_dtype: torch.dtype = target_dtype) -> torch.Tensor:
            if name not in raw_cpu:
                raise KeyError(f"missing DeepSeek-V4.1 vision weight {name!r} in {model_dir}")
            return raw_cpu.pop(name).to(device=device, dtype=out_dtype).contiguous()

        def _take_opt_bias(name: str, dim: int) -> torch.Tensor:
            if name in raw_cpu:
                return raw_cpu.pop(name).to(device=device, dtype=target_dtype).contiguous()
            return torch.zeros((dim,), dtype=target_dtype, device=device)

        patch_w = _take("vision.patch_embed.proj.weight").reshape(cfg.vision_dim, -1).contiguous()
        patch_b = _take_opt_bias("vision.patch_embed.proj.bias", cfg.vision_dim)

        blocks: list[_DeepSeekVisionBlockWeights] = []
        for idx in range(cfg.vision_n_layers):
            p = f"vision.blocks.{idx}"
            blocks.append(
                _DeepSeekVisionBlockWeights(
                    norm1_w=_take(f"{p}.norm1.weight", out_dtype=torch.float32),
                    norm2_w=_take(f"{p}.norm2.weight", out_dtype=torch.float32),
                    wqkv_w=_take(f"{p}.attn.wqkv.weight"),
                    wqkv_b=_take_opt_bias(f"{p}.attn.wqkv.bias", 3 * cfg.vision_dim),
                    wo_w=_take(f"{p}.attn.wo.weight"),
                    wo_b=_take_opt_bias(f"{p}.attn.wo.bias", cfg.vision_dim),
                    w1_w=_take(f"{p}.mlp.w1.weight"),
                    w2_w=_take(f"{p}.mlp.w2.weight"),
                )
            )

        final_norm_w = _take("vision.norm.weight", out_dtype=torch.float32)
        aligner_w1_w = _take("aligner.w1.weight")
        aligner_w1_b = _take_opt_bias("aligner.w1.bias", cfg.hidden_size)
        aligner_w2_w = _take("aligner.w2.weight")
        aligner_w2_b = _take_opt_bias("aligner.w2.bias", cfg.hidden_size)
        image_start = _take("image_start", out_dtype=torch.float32)
        image_newline = _take("image_newline", out_dtype=torch.float32)
        image_end = _take("image_end", out_dtype=torch.float32)

        return cls(
            cfg,
            device=device,
            dtype=target_dtype,
            patch_w=patch_w,
            patch_b=patch_b,
            blocks=blocks,
            final_norm_w=final_norm_w,
            aligner_w1_w=aligner_w1_w,
            aligner_w1_b=aligner_w1_b,
            aligner_w2_w=aligner_w2_w,
            aligner_w2_b=aligner_w2_b,
            image_start=image_start,
            image_newline=image_newline,
            image_end=image_end,
        )

    def _get_cos_sin(self, n_h: int, n_w: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (n_h, n_w)
        cached = self._cos_sin_cache.get(key)
        if cached is not None:
            return cached
        cos, sin = _compute_vision_cos_sin(
            n_h, n_w, self.rope_dim, self.cfg.vision_rope_theta, self.device
        )
        if len(self._cos_sin_cache) < 32:
            self._cos_sin_cache[key] = (cos, sin)
        return cos, sin

    def forward_single_image(
        self,
        patches: torch.Tensor,
        n_vit_h: int,
        n_vit_w: int,
        token_types: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one image's `[n_vit_h * n_vit_w, 3, p, p]` patches into its full delimiter-wrapped span."""
        import torch
        import torch.nn.functional as F

        x = F.linear(
            patches.flatten(1).to(device=self.device, dtype=self.dtype),
            self.patch_w,
            self.patch_b,
        )
        cos, sin = self._get_cos_sin(n_vit_h, n_vit_w)
        n_tokens = x.shape[0]
        n_heads = self.cfg.vision_n_heads
        head_dim = self.head_dim

        for blk in self.blocks:
            h1 = _rms_norm(x, blk.norm1_w, eps=1e-6)
            qkv = F.linear(h1, blk.wqkv_w, blk.wqkv_b)
            q_raw, k_raw, v_raw = qkv.chunk(3, dim=-1)
            q = _apply_vision_rotary(q_raw.view(n_tokens, n_heads, head_dim), cos, sin)
            k = _apply_vision_rotary(k_raw.view(n_tokens, n_heads, head_dim), cos, sin)
            v = v_raw.view(n_tokens, n_heads, head_dim)

            attn_out = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=False,
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(n_tokens, self.cfg.vision_dim)
            )
            x = x + F.linear(attn_out, blk.wo_w, blk.wo_b)

            h2 = _rms_norm(x, blk.norm2_w, eps=1e-6)
            gate_up = F.linear(h2, blk.w1_w)
            gate, up = gate_up.chunk(2, dim=-1)
            x = x + F.linear(F.silu(gate) * up, blk.w2_w)

        x = _rms_norm(x, self.final_norm_w, eps=1e-6)

        # Aligner: spatial merge (r x r) via pad + unfold + 2-layer GELU MLP.
        r = self.cfg.vision_downsample_ratio
        feat = x.view(n_vit_h, n_vit_w, self.cfg.vision_dim).permute(2, 0, 1)
        feat = F.pad(feat, (0, (-n_vit_w) % r, 0, (-n_vit_h) % r))
        unfolded = F.unfold(feat.unsqueeze(0), kernel_size=r, stride=r).squeeze(0).transpose(0, 1)
        aligned = F.linear(
            F.gelu(F.linear(unfolded, self.aligner_w1_w, self.aligner_w1_b)),
            self.aligner_w2_w,
            self.aligner_w2_b,
        )

        # Assemble `[IMAGE_START, row_0, IMAGE_NEW_LINE, ..., IMAGE_END]` span.
        types_gpu = token_types.to(device=self.device, dtype=torch.int64)
        n_rows = aligned.shape[0]
        is_image = types_gpu == IMAGE_TOKEN_ROLE
        src_idx = torch.where(
            is_image,
            is_image.cumsum(0) - 1,
            n_rows
            + (types_gpu == IMAGE_NEW_LINE).to(torch.int64)
            + 2 * (types_gpu == IMAGE_END).to(torch.int64),
        )
        delims = torch.stack([self.image_start, self.image_newline, self.image_end], dim=0).to(
            aligned.dtype
        )
        src = torch.cat([aligned, delims], dim=0)
        return src.index_select(0, src_idx)

    def encode_manifest(
        self,
        manifest: MultimodalManifest,
        *,
        cached_prefix_tokens: int = 0,
    ) -> SlotMultimodalState:
        """Preprocess and encode all uncached images in `manifest` onto `self.device`."""
        import torch

        all_cached = all(item.span_end <= cached_prefix_tokens for item in manifest.items)
        if not manifest.items or all_cached:
            return SlotMultimodalState(
                prompt_len=manifest.prompt_len,
                mrope_position_delta=0,
                token_positions_gpu=None,
                vision_embeds_gpu=None,
                deepstack_embeds_gpu=None,
                mrope_positions_gpu=None,
            )

        embed_parts: list[torch.Tensor] = []
        pos_parts: list[np.ndarray] = []
        feature_cache = getattr(self, "_feature_cache", None)
        with torch.inference_mode():
            for item in sorted(manifest.items, key=lambda it: it.span_start):
                if item.modality != "image":
                    raise ValueError(
                        f"DeepSeek-V4.1 vision tower supports image modality only, got {item.modality!r}"
                    )
                if item.span_end <= cached_prefix_tokens:
                    continue
                cache_key = make_vision_cache_key("deepseek_v41", item)
                cached = (
                    feature_cache.get(cache_key, device=self.device)
                    if feature_cache is not None
                    else None
                )
                if cached is not None and int(cached[0].shape[0]) == item.num_vision_tokens:
                    span_embeds = cached[0]
                else:
                    patches_np, types_np = preprocess_deepseek_v41_image(
                        item.frames[0],
                        patch_size=self.cfg.vision_patch_size,
                        grid_thw=item.grid_thw,
                        llm_grid_hw=item.llm_grid_hw,
                        max_wh_ratio=self.cfg.max_wh_ratio,
                    )
                    span_embeds = self.forward_single_image(
                        torch.from_numpy(patches_np),
                        item.grid_thw[1],
                        item.grid_thw[2],
                        torch.from_numpy(types_np),
                    )
                    if span_embeds.shape[0] != item.num_vision_tokens:
                        raise RuntimeError(
                            f"DeepSeek-V4.1 vision span length mismatch: encoder emitted "
                            f"{span_embeds.shape[0]}, prompt allocated {item.num_vision_tokens}"
                        )
                    if feature_cache is not None:
                        feature_cache.put(cache_key, span_embeds)
                embed_parts.append(span_embeds)
                pos_parts.append(
                    np.arange(
                        item.token_offset,
                        item.token_offset + item.num_vision_tokens,
                        dtype=np.int64,
                    )
                )

        if not embed_parts:
            return SlotMultimodalState(
                prompt_len=manifest.prompt_len,
                mrope_position_delta=0,
                token_positions_gpu=None,
                vision_embeds_gpu=None,
            )

        vision_embeds_gpu = torch.cat(embed_parts, dim=0).contiguous()
        token_positions_cpu = np.ascontiguousarray(np.concatenate(pos_parts, axis=0), dtype=np.int64)
        token_positions_gpu = torch.from_numpy(token_positions_cpu).to(
            device=self.device, non_blocking=True
        )
        return SlotMultimodalState(
            prompt_len=manifest.prompt_len,
            mrope_position_delta=0,
            token_positions_gpu=token_positions_gpu,
            vision_embeds_gpu=vision_embeds_gpu,
            token_positions_cpu=token_positions_cpu,
        )


def merge_deepseek_multimodal_prefill(
    *,
    slot_states: dict[int, SlotMultimodalState],
    emb: torch.Tensor,
    q_start_np: np.ndarray,
    slot_np: np.ndarray,
    pos_np: np.ndarray,
) -> None:
    """Scatter staged DeepSeek-V4.1 vision span embeddings into `emb` (in-place)."""
    import torch

    num_seqs = len(q_start_np) - 1
    for s_i in range(num_seqs):
        beg = int(q_start_np[s_i])
        end = int(q_start_np[s_i + 1])
        if end <= beg:
            continue
        slot = int(slot_np[beg])
        st = slot_states.get(slot)
        if st is None or st.token_positions_gpu is None or st.vision_embeds_gpu is None:
            continue
        p_beg = int(pos_np[beg])
        p_end = int(pos_np[end - 1]) + 1
        if p_beg >= st.prompt_len:
            continue
        tok_pos = st.token_positions_gpu
        tok_pos_cpu = st.token_positions_cpu
        if tok_pos_cpu is not None:
            lo = int(np.searchsorted(tok_pos_cpu, p_beg, side="left"))
            hi = int(np.searchsorted(tok_pos_cpu, p_end, side="left"))
            if hi > lo:
                dst_rows = (tok_pos[lo:hi] - p_beg + beg).to(torch.int64)
                src_emb = st.vision_embeds_gpu[lo:hi].to(emb.dtype)
                emb.index_copy_(0, dst_rows, src_emb)
        else:
            # Sync-free fallback if a caller constructed `SlotMultimodalState` without CPU positions:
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
