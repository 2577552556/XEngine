"""Startup-only sizing for the BF16 DeepSeek V4.1 SM120 arenas."""

from dataclasses import dataclass


def available_bytes(free: int, total: int, utilization: float) -> int:
    if not 0 < utilization <= 1 or not 0 <= free <= total:
        raise ValueError("invalid device memory or utilization")
    # Graph pools, lazy kernels and allocator rounding are still outstanding.
    reserve = max(1 << 30, total // 32)
    return int(total * utilization) - (total - free) - reserve


@dataclass(frozen=True)
class ArenaCost:
    mla: int
    swa: int
    scratch: int

    def size(self, pages: int, swa: int) -> int:
        # Both pools include the null and graph dummy pages.
        return (pages + 2) * self.mla + ((swa or pages) + 2) * self.swa + self.scratch

    def plan(
        self,
        budget: int,
        *,
        context: int,
        ceiling: int,
        swa_cap: int,
        auto_swa: bool,
        slots: int,
        step: int,
    ) -> tuple[int, int]:
        if not swa_cap:
            pages = (budget - self.scratch) // (self.mla + self.swa) - 2
            if min(ceiling, pages) >= context:
                return min(ceiling, pages), 0
            required = self.size(context, 0)
        else:
            # Reserve the active windows and an entire chunk, even at a page boundary.
            floor = 3 * slots + (step + 127) // 128 + 1
            swa = floor if auto_swa else swa_cap
            minimum = max(context, swa + 1)
            required = self.size(minimum, swa)
            if floor <= swa <= swa_cap and minimum <= ceiling and required <= budget:
                if auto_swa:
                    # Grow both pools at the same fraction of their remaining capacity.
                    span = self.size(ceiling, swa_cap) - required
                    if span > 0:
                        extra = min(budget - required, span)
                        return minimum + (ceiling - minimum) * extra // span, swa + (
                            swa_cap - swa
                        ) * extra // span
                pages = min(ceiling, (budget - self.scratch - (swa + 2) * self.swa) // self.mla - 2)
                if pages > swa:
                    return pages, swa
        raise ValueError(
            f"insufficient DeepSeek KV capacity: budget={budget} required={required} bytes "
            f"context_pages={context} ceiling={ceiling} swa_cap={swa_cap}. "
            "Reduce max-model-len, max-seqs or max-step-tokens, or offload more weights."
        )
