# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Shape-agnostic occupancy and K-tile staging specialization for `b12x` compact W4A8 MoE.

Adapts two structural parameters of `flashinfer.experimental.b12x` compact W4A8 MoE
without hardcoding model dimensions or per-batch lookup tables:
1. FC1 gate/up projection (`AdaptiveW4A8CompactMicroProjectionKernel`): selects an
   8-stage `cp.async` ring when the total projection CTA count fits in one SM wave
   (`proj_ctas <= sm_count`), and 4 stages otherwise.
2. Materialized FC2 down-projection (`AdaptiveW4A8MaterializedPhase2Kernel`): selects
   2 stages (18,432 B/CTA -> up to 5 CTAs/SM on SM120) whenever K128 tile count
   `n_tiles < 4` (where a 4-stage 35,840 B/CTA ring leaves stage slot 3 unused and
   caps residency at 2 CTAs/SM), and replaces scalar bytewise `n64_repacked` SFB
   staging with 16-byte `cp.async` vector copies plus zero-extended `Uint16` tail stores.
"""

from __future__ import annotations


def select_compact_w4a8_stages(
    *,
    max_tokens: int,
    num_topk: int,
    n: int,
    sm_count: int,
) -> tuple[int, int]:
    """Select `(projection_stages, phase2_stages)` from grid wave occupancy and K128 tile count."""
    if max_tokens <= 0 or num_topk <= 0 or n < 64 or n % 64 != 0 or sm_count <= 0:
        raise ValueError(
            f"Invalid compact W4A8 geometry: max_tokens={max_tokens}, "
            f"num_topk={num_topk}, n={n}, sm_count={sm_count}"
        )
    n_tiles = (int(n) + 127) // 128
    proj_ctas = int(max_tokens) * int(num_topk) * 2 * n_tiles
    proj_stages = 8 if proj_ctas <= int(sm_count) else 4
    phase2_stages = 2 if n_tiles < 4 else 4
    return proj_stages, phase2_stages


try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import torch
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.intrinsics import (
        cp_async4_shared_global,
        cp_async_u32_shared_global,
        e2m1x8_to_qmma_e2m1x8,
        get_ptr_as_int64,
        ld_shared_u32,
        ld_shared_v2_u32,
        ld_shared_v4_u32,
        mxfp8_mma_m16n8k32_f32_e2m1,
        st_shared_u32,
    )
    from b12x._lib.program_cache import program_cache
    from b12x._lib.quant.mxfp4_csf_inline import (
        BASE_BYTES as _CSF_BASE_BYTES,
        TILE_BYTES as _CSF_TILE_BYTES,
        inline_row_bases,
        inline_scale_words,
        stage_inline_tile,
    )
    from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
    from b12x._lib.utils import current_cuda_stream, make_ptr
    from b12x.moe._shared.kernels.w4a8_compact_activation import (
        W4A8CompactMicroActivationKernel,
    )
    from b12x.moe._shared.kernels.w4a8_compact_projection import (
        W4A8CompactMicroProjectionKernel as _BaseCompactProjectionKernel,
    )
    from b12x.moe._shared.kernels.w4a8_phase2 import (
        W4A8MaterializedPhase2Kernel as _BaseMaterializedPhase2Kernel,
    )
    from cutlass.cutlass_dsl import Int32, Int64, Uint32

    _HAS_B12X_CUTE = True
except ImportError:
    _HAS_B12X_CUTE = False


if _HAS_B12X_CUTE:

    class AdaptiveW4A8CompactMicroProjectionKernel(_BaseCompactProjectionKernel):
        """Compact W4A8 FC1 projection parameterized over power-of-two pipeline stages (4 or 8)."""

        def __init__(
            self,
            k: int,
            n: int,
            num_topk: int,
            csf_inline: bool = False,
            stages: int = 4,
        ) -> None:
            if stages not in (4, 8):
                raise ValueError(f"compact projection stages must be 4 or 8, got {stages!r}")
            self.stages = int(stages)
            super().__init__(k, n, num_topk, csf_inline=csf_inline)

        @cute.jit
        def _stage_slice(
            self,
            a_words: cute.Tensor,
            scale_words: cute.Tensor,
            w13_rp: cute.Tensor,
            w13_sfb: cute.Tensor,
            smem_base: Int32,
            tid: Int32,
            pair: Int32,
            expert: Int32,
            projection_tile: Int32,
            k64_slice: Int32,
        ):
            stage_base = smem_base + (k64_slice & Int32(self.stages - 1)) * Int32(
                self.stage_bytes
            )
            token = pair // Int32(self.num_topk)
            if tid < Int32(4):
                src_word = (
                    Int64(token) * Int64(self.k // 4)
                    + Int64(k64_slice) * Int64(16)
                    + Int64(tid * 4)
                )
                cp_async4_shared_global(
                    stage_base + Int32(self.a_offset) + tid * Int32(16),
                    get_ptr_as_int64(a_words, src_word),
                )
            if tid == Int32(0):
                sf_src = Int64(token) * Int64(self.k // 32) + Int64(
                    k64_slice >> 1
                ) * Int64(4)
                cp_async_u32_shared_global(
                    stage_base + Int32(self.sfa_offset),
                    get_ptr_as_int64(scale_words, sf_src),
                )
            b_base = stage_base + Int32(self.b_offset)
            sfb_base = stage_base + Int32(self.sfb_offset)
            k128_slice = k64_slice >> Int32(1)
            if cutlass.const_expr(self.n64_tail):
                projection = projection_tile // Int32(self.n_tiles)
                output_tile = projection_tile % Int32(self.n_tiles)
                self._stage_n64_b_k64(
                    w13_rp,
                    b_base,
                    expert,
                    projection,
                    output_tile,
                    k64_slice,
                    tid,
                )
                if cutlass.const_expr(self.csf_inline):
                    stage_inline_tile(
                        get_ptr_as_int64(w13_sfb, Int32(0)),
                        (Int64(expert) * Int64(2 * self.n_tiles) + Int64(projection_tile))
                        * Int64(self.k // 128)
                        + Int64(k128_slice),
                        sfb_base,
                        tid,
                        0,
                    )
                else:
                    self._stage_n64_sfb(
                        w13_sfb,
                        sfb_base,
                        expert,
                        projection,
                        output_tile,
                        k128_slice,
                        tid,
                    )
            else:
                packed_tile = projection_tile // Int32(2)
                packed_half = projection_tile % Int32(2)
                packed_tile_index = (
                    Int64(expert) * Int64(self.n // 128) + Int64(packed_tile)
                ) * Int64(self.k // 128) + Int64(k128_slice)
                tile_word_base = packed_tile_index * Int64(4096)
                self._stage_b_k64(
                    w13_rp,
                    b_base,
                    tile_word_base,
                    packed_half,
                    k64_slice & Int32(1),
                    tid,
                )
                scale_word_base = packed_tile_index * Int64(256)
                self._stage_sfb(
                    w13_sfb,
                    sfb_base,
                    scale_word_base,
                    packed_half,
                    tid,
                )

        @cute.jit
        def _run_task(
            self,
            a_words: cute.Tensor,
            scale_words: cute.Tensor,
            w13_rp: cute.Tensor,
            w13_sfb: cute.Tensor,
            projections: cute.Tensor,
            alpha: cute.Tensor,
            input_scale: cute.Tensor,
            smem_base: Int32,
            tid: Int32,
            warp: Int32,
            pair: Int32,
            expert: Int32,
            projection_tile: Int32,
        ):
            lane = tid & Int32(31)
            q = lane >> Int32(2)
            c = lane & Int32(3)
            if cutlass.const_expr(self.csf_inline):
                csf_blocks = Int64(2 * self.n_tiles)
                csf_experts = Int64(alpha.shape[0])
                csf_tiles_bytes = (
                    csf_experts
                    * csf_blocks
                    * Int64(self.k // 128)
                    * Int64(_CSF_TILE_BYTES)
                )
                csf_storage = get_ptr_as_int64(w13_sfb, Int32(0))
                csf_raw = (
                    csf_storage
                    + csf_tiles_bytes
                    + csf_experts * csf_blocks * Int64(_CSF_BASE_BYTES)
                )
                csf_slot = warp * Int32(32) + q * Int32(4)
                csf_bases = inline_row_bases(
                    csf_storage,
                    csf_tiles_bytes,
                    Int64(expert) * csf_blocks + Int64(projection_tile),
                    csf_slot,
                )
            for preload in cutlass.range_constexpr(self.stages - 1):
                if cutlass.const_expr(preload < self.k // 64):
                    self._stage_slice(
                        a_words,
                        scale_words,
                        w13_rp,
                        w13_sfb,
                        smem_base,
                        tid,
                        pair,
                        expert,
                        projection_tile,
                        Int32(preload),
                    )
                cute.arch.cp_async_commit_group()

            acc = tuple(cute.make_rmem_tensor((4,), cutlass.Float32) for _ in range(4))
            for nt in cutlass.range_constexpr(4):
                acc[nt].fill(0.0)
            k64_slice = Int32(0)
            k64_tiles = Int32(self.k // 64)
            while k64_slice < k64_tiles:
                stage_base = smem_base + (k64_slice & Int32(self.stages - 1)) * Int32(
                    self.stage_bytes
                )
                b_base = stage_base + Int32(self.b_offset)
                sfb_base = stage_base + Int32(self.sfb_offset)
                next_slice = k64_slice + Int32(self.stages - 1)
                if next_slice < k64_tiles:
                    self._stage_slice(
                        a_words,
                        scale_words,
                        w13_rp,
                        w13_sfb,
                        smem_base,
                        tid,
                        pair,
                        expert,
                        projection_tile,
                        next_slice,
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(self.stages - 1)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_threads()
                scale_shift = Uint32(k64_slice & Int32(1)) * Uint32(16)
                if cutlass.const_expr(self.csf_inline):
                    csf_scales = inline_scale_words(
                        sfb_base, csf_bases, csf_slot, csf_raw
                    )
                asc = ld_shared_u32(stage_base + Int32(self.sfa_offset)) >> scale_shift
                for kb in cutlass.range_constexpr(2):
                    a_src = (
                        stage_base
                        + Int32(self.a_offset)
                        + Int32(kb * 32)
                        + c * Int32(8)
                    )
                    a0, a2 = ld_shared_v2_u32(a_src)
                    a1, a3 = a0, a2
                    b_words = cute.make_rmem_tensor((4,), Uint32)
                    bw0, bw1, bw2, bw3 = ld_shared_v4_u32(
                        b_base
                        + (((Int32(kb * 4) + warp) * Int32(32) + lane) << Int32(4))
                    )
                    b_words[0] = bw0
                    b_words[1] = bw1
                    b_words[2] = bw2
                    b_words[3] = bw3
                    for nt in cutlass.range_constexpr(4):
                        b0, b1 = e2m1x8_to_qmma_e2m1x8(b_words[nt])
                        n8 = warp * Int32(4) + Int32(nt)
                        if cutlass.const_expr(self.csf_inline):
                            sfb = csf_scales[nt] >> scale_shift
                        else:
                            sfb = (
                                ld_shared_u32(
                                    sfb_base + ((n8 * Int32(8) + q) << Int32(2))
                                )
                                >> scale_shift
                            )
                        fragment = acc[nt]
                        x0, x1, x2, x3 = mxfp8_mma_m16n8k32_f32_e2m1(
                            cutlass.Float32(0.0),
                            cutlass.Float32(0.0),
                            cutlass.Float32(0.0),
                            cutlass.Float32(0.0),
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            asc,
                            sfb,
                            bid_a=kb,
                            bid_b=kb,
                        )
                        fragment[0] = fragment[0] + x0
                        fragment[1] = fragment[1] + x1
                        fragment[2] = fragment[2] + x2
                        fragment[3] = fragment[3] + x3
                cute.arch.sync_threads()
                k64_slice += Int32(1)
            cute.arch.cp_async_wait_group(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()

            scale_expert = expert
            if cutlass.const_expr(input_scale.shape[0] == 1):
                scale_expert = Int32(0)
            value_scale = alpha[expert].to(cutlass.Float32) * input_scale[
                Int64(scale_expert)
            ].to(cutlass.Float32)
            source_tile = projection_tile % Int32(self.n_tiles)
            dst_base = source_tile * Int32(self.tile_n)
            if projection_tile < Int32(self.n_tiles):
                dst_base += Int32(self.n)
            if q == Int32(0):
                col_base = warp * Int32(32) + (c << Int32(1))
                for nt in cutlass.range_constexpr(4):
                    tile_col = col_base + Int32(nt * 8)
                    if source_tile * Int32(self.tile_n) + tile_col < Int32(self.n):
                        col = dst_base + tile_col
                        fragment = acc[nt]
                        projections[Int64(pair) * Int64(2 * self.n) + Int64(col)] = (
                            value_scale * fragment[0]
                        ).to(cutlass.BFloat16)
                        projections[
                            Int64(pair) * Int64(2 * self.n) + Int64(col + Int32(1))
                        ] = (value_scale * fragment[1]).to(cutlass.BFloat16)

    class AdaptiveW4A8MaterializedPhase2Kernel(_BaseMaterializedPhase2Kernel):
        """Materialized W4A8 FC2 kernel with configurable 2/4 stages and vectorized N64 SFB staging."""

        def __init__(
            self,
            *,
            source_tile_m: int = 128,
            deterministic_output: bool = False,
            trellis_bits: int | None = None,
            trellis_direct_lut: bool = False,
            n64_repacked: bool = False,
            n64_tail: bool = False,
            direct_routes: bool = False,
            csf_inline: bool = False,
            stages: int | None = None,
        ) -> None:
            super().__init__(
                source_tile_m=source_tile_m,
                deterministic_output=deterministic_output,
                trellis_bits=trellis_bits,
                trellis_direct_lut=trellis_direct_lut,
                n64_repacked=n64_repacked,
                n64_tail=n64_tail,
                direct_routes=direct_routes,
                csf_inline=csf_inline,
            )
            default_stages = 4 if self.direct_routes else 2
            resolved_stages = default_stages if stages is None else int(stages)
            if resolved_stages not in (2, 4):
                raise ValueError(
                    f"materialized phase 2 stages must be 2 or 4, got {stages!r}"
                )
            if resolved_stages != self.stages:
                self.stages = resolved_stages
                self.a_storage_bytes = self.stages * self.a_stage_bytes
                self.b_storage_offset = ((self.a_storage_bytes + 1023) // 1024) * 1024
                self.b_storage_bytes = self.stages * self.b_stage_bytes
                self.sfb_storage_offset = self.b_storage_offset + self.b_storage_bytes
                self.shared_bytes = (
                    self.sfb_storage_offset + self.stages * self.sfb_stage_bytes
                )
                self.shared_words = (self.shared_bytes + 3) // 4
                if self.w4a8_trellis:
                    self.trellis_lut_offset = self.shared_bytes
                    if not self.trellis_direct_lut:
                        self.shared_words = (self.shared_bytes + 4096 + 3) // 4

        @cute.jit
        def _stage_n64_sfb(
            self,
            scales: cute.Tensor,
            dst_base: Int32,
            expert_idx: Int32,
            output_tile: Int32,
            k128_slice: Int32,
            total_output_tiles: Int32,
            total_k32: cutlass.Constexpr,
            tid: Int32,
        ):
            # Because `n` is a multiple of 64, `total_k32 = n // 32` is always even,
            # so `expert_bytes` and `output_base = output_tile * 128 * total_k32` are
            # multiples of 256 bytes (16-byte aligned for `cp.async.cg.shared.global`).
            total_output_n = total_output_tiles * Int32(128)
            expert_bytes = total_output_n * Int32(total_k32)
            output_base = output_tile * Int32(128 * total_k32)
            base = (
                Int64(expert_idx) * Int64(expert_bytes)
                + Int64(output_base)
                + Int64(k128_slice * Int32(512))
            )
            tail = Int32(0)
            if cutlass.const_expr(self.n64_tail):
                if k128_slice == Int32(total_k32 // 4):
                    tail = Int32(1)
            if tail == Int32(1):
                halves = cute.recast_tensor(scales, cutlass.Uint16)
                value = Uint32(halves[(base >> Int64(1)) + Int64(tid)])
                st_shared_u32(dst_base + tid * Int32(4), value)
            else:
                if tid < Int32(32):
                    src = (base >> Int64(2)) + Int64(tid * Int32(4))
                    cp_async4_shared_global(
                        dst_base + tid * Int32(16), get_ptr_as_int64(scales, src)
                    )

    class AdaptiveDirectW4A8CompactLaunch:
        """Capture-safe direct compact W4A8 launch selecting stages from SM wave occupancy and K-tiles."""

        def __init__(
            self,
            *,
            max_tokens: int,
            num_topk: int,
            k: int,
            n: int,
            experts: int,
            input_scale_count: int,
            down_scale_count: int,
            swiglu_limit: float | None,
            fast_math: bool,
            csf_inline: bool = False,
            sm_count: int | None = None,
        ) -> None:
            self.capacity = max_tokens
            self.topk = num_topk
            self.k = k
            self.n = n
            self.experts = experts
            self.input_scale_count = input_scale_count
            self.down_scale_count = down_scale_count
            self.csf_inline = bool(csf_inline)
            resolved_sms = (
                int(sm_count)
                if sm_count is not None
                else int(
                    torch.cuda.get_device_properties(
                        torch.cuda.current_device()
                    ).multi_processor_count
                )
            )
            proj_stages, phase2_stages = select_compact_w4a8_stages(
                max_tokens=max_tokens,
                num_topk=num_topk,
                n=n,
                sm_count=resolved_sms,
            )
            self.proj_stages = proj_stages
            self.phase2_stages = phase2_stages
            self.projection = AdaptiveW4A8CompactMicroProjectionKernel(
                k, n, num_topk, csf_inline=self.csf_inline, stages=proj_stages
            )
            self.activation = W4A8CompactMicroActivationKernel(
                n,
                experts,
                swiglu_limit=swiglu_limit,
                fast_math=fast_math,
            )
            self.phase2 = AdaptiveW4A8MaterializedPhase2Kernel(
                source_tile_m=1,
                deterministic_output=True,
                direct_routes=True,
                n64_repacked=self.n % 128 == 64,
                n64_tail=self.n % 128 == 64,
                csf_inline=self.csf_inline,
                stages=phase2_stages,
            )

        @cute.jit
        def __call__(
            self,
            packed_a_ptr: cute.Pointer,
            a_scales_ptr: cute.Pointer,
            w13_ptr: cute.Pointer,
            w13_scales_ptr: cute.Pointer,
            intermediate_ptr: cute.Pointer,
            projections_ptr: cute.Pointer,
            token_weights_ptr: cute.Pointer,
            topk_ids_ptr: cute.Pointer,
            alpha1_ptr: cute.Pointer,
            input_scale_ptr: cute.Pointer,
            w2_ptr: cute.Pointer,
            w2_scales_ptr: cute.Pointer,
            route_output_ptr: cute.Pointer,
            alpha2_ptr: cute.Pointer,
            down_scale_ptr: cute.Pointer,
            num_pairs: Int32,
            max_active_clusters: Int32,
            stream: cuda.CUstream,
        ):
            pairs = self.capacity * self.topk
            rows = pairs
            packed_a = cute.make_tensor(
                packed_a_ptr, cute.make_layout((self.capacity * self.k,))
            )
            a_scales = cute.make_tensor(
                a_scales_ptr, cute.make_layout((self.capacity * self.k // 32,))
            )
            n_tiles = (self.n + 127) // 128
            n_padded = n_tiles * 128
            w13 = cute.make_tensor(
                w13_ptr,
                cute.make_layout((self.experts * self.n * self.k // 4,)),
            )
            w13_scales = cute.make_tensor(
                w13_scales_ptr,
                cute.make_layout((self.experts * self.n * self.k // 64,)),
            )
            w2 = cute.make_tensor(
                w2_ptr,
                cute.make_layout((self.experts * self.k * self.n // 8,)),
            )
            w2_scales = cute.make_tensor(
                w2_scales_ptr,
                cute.make_layout((self.experts * self.k * self.n // 128,)),
            )
            intermediate = cute.make_tensor(
                intermediate_ptr,
                cute.make_layout((rows * (n_padded + n_tiles * 4) // 4,)),
            )
            projections = cute.make_tensor(
                projections_ptr,
                cute.make_ordered_layout((pairs, 2 * self.n), order=(1, 0)),
            )
            token_map = cute.make_tensor(intermediate_ptr, cute.make_layout((rows,)))
            unused_metadata = cute.make_tensor(intermediate_ptr, cute.make_layout((1,)))
            token_weights = cute.make_tensor(
                token_weights_ptr, cute.make_layout((pairs,))
            )
            topk_ids = cute.make_tensor(topk_ids_ptr, cute.make_layout((pairs,)))
            alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout((self.experts,)))
            input_scale = cute.make_tensor(
                input_scale_ptr, cute.make_layout((self.input_scale_count,))
            )
            alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout((self.experts,)))
            down_scale = cute.make_tensor(
                down_scale_ptr, cute.make_layout((self.down_scale_count,))
            )
            route_output = cute.make_tensor(
                route_output_ptr,
                cute.make_ordered_layout((pairs, self.k), order=(1, 0)),
            )
            self.projection(
                packed_a,
                a_scales,
                w13,
                w13_scales,
                projections,
                topk_ids,
                alpha1,
                input_scale,
                num_pairs,
                max_active_clusters,
                stream,
            )
            self.activation(
                projections,
                intermediate,
                topk_ids,
                num_pairs,
                stream,
            )
            self.phase2(
                intermediate,
                w2,
                w2_scales,
                route_output,
                token_map,
                token_weights,
                topk_ids,
                unused_metadata,
                unused_metadata,
                alpha2,
                down_scale,
                packed_a,
                Int32(n_tiles),
                Int32(self.k // 256),
                max_active_clusters,
                num_pairs,
                stream,
            )

    @program_cache
    def _compiled_adaptive_direct_w4a8_compact(
        device_index: int,
        max_tokens: int,
        num_topk: int,
        k: int,
        n: int,
        experts: int,
        ids_dtype: torch.dtype,
        input_scale_count: int,
        down_scale_count: int,
        swiglu_limit: float | None,
        fast_math: bool,
        csf_inline: bool = False,
    ):
        sm_count = int(
            torch.cuda.get_device_properties(device_index).multi_processor_count
        )
        launch = AdaptiveDirectW4A8CompactLaunch(
            max_tokens=max_tokens,
            num_topk=num_topk,
            k=k,
            n=n,
            experts=experts,
            input_scale_count=input_scale_count,
            down_scale_count=down_scale_count,
            swiglu_limit=swiglu_limit,
            fast_math=fast_math,
            csf_inline=csf_inline,
            sm_count=sm_count,
        )
        ids_type = cutlass.Int32 if ids_dtype == torch.int32 else cutlass.Int64

        def dummy(dtype: object, align: int = 16):
            return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)

        cache_tuple = (
            device_index,
            max_tokens,
            num_topk,
            k,
            n,
            experts,
            ids_dtype,
            input_scale_count,
            down_scale_count,
            swiglu_limit,
            fast_math,
            launch.proj_stages,
            launch.phase2_stages,
            *(("csf_inline",) if csf_inline else ()),
        )
        raise_if_kernel_resolution_frozen(
            "cute.compile",
            target=launch,
            cache_key=cache_tuple,
        )
        return b12x_compile(
            launch,
            dummy(cutlass.Uint8),
            dummy(cutlass.Uint8),
            dummy(cutlass.Uint32),
            dummy(cutlass.Uint32),
            dummy(cutlass.Uint32),
            dummy(cutlass.BFloat16),
            dummy(cutlass.Float32, 4),
            dummy(ids_type, 4 if ids_dtype == torch.int32 else 8),
            dummy(cutlass.Float32),
            dummy(cutlass.Float32),
            dummy(cutlass.Uint32),
            dummy(cutlass.Uint32),
            dummy(cutlass.BFloat16),
            dummy(cutlass.Float32),
            dummy(cutlass.Float32),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "moe.w4a8.compact_micro.adaptive_v1",
                2,
                (
                    device_index,
                    max_tokens,
                    num_topk,
                    k,
                    n,
                    experts,
                    str(ids_dtype),
                    input_scale_count,
                    down_scale_count,
                    swiglu_limit,
                    fast_math,
                    launch.proj_stages,
                    launch.phase2_stages,
                    *(("csf_inline",) if csf_inline else ()),
                ),
            ),
        )


_INSTALLED = False


def install_b12x_w4a8_compact_kernels() -> bool:
    """Install adaptive compact W4A8 MoE kernels into `b12x` in-process (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return True
    if not _HAS_B12X_CUTE:
        return False

    import sys
    import b12x.moe._shared.kernels.w4a8_compact_micro as micro_mod
    import b12x.moe._shared.kernels.w4a8_compact_projection as proj_mod
    import b12x.moe._shared.kernels.w4a8_phase2 as phase2_mod

    proj_mod.W4A8CompactMicroProjectionKernel = AdaptiveW4A8CompactMicroProjectionKernel
    phase2_mod.W4A8MaterializedPhase2Kernel = AdaptiveW4A8MaterializedPhase2Kernel
    micro_mod.W4A8CompactMicroProjectionKernel = AdaptiveW4A8CompactMicroProjectionKernel
    micro_mod.W4A8MaterializedPhase2Kernel = AdaptiveW4A8MaterializedPhase2Kernel
    micro_mod._DirectW4A8CompactLaunch = AdaptiveDirectW4A8CompactLaunch
    micro_mod._compiled_direct_w4a8_compact = _compiled_adaptive_direct_w4a8_compact

    dyn_mod = sys.modules.get("b12x.moe._shared.kernels.dynamic")
    if dyn_mod is not None and hasattr(dyn_mod, "W4A8MaterializedPhase2Kernel"):
        dyn_mod.W4A8MaterializedPhase2Kernel = AdaptiveW4A8MaterializedPhase2Kernel

    _INSTALLED = True
    return True
