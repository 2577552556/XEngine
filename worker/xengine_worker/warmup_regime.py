# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Structured graph-capture warmup regime selection, kernel-owned warmup registry,
null-block write isolation, and Evolith-consumable warmup coverage manifest export.

Pure Python with zero top-level PyTorch or hardware-backend imports so CPU CI,
offline planning, and Evolith audits run deterministically without GPU stacks.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
import inspect
import json
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

WARMUP_MANIFEST_SCHEMA_VERSION: str = "xengine.warmup_manifest.v1"
OBSERVATION_SOURCE_DIRECT: str = "direct_kernel_dispatch"
OBSERVATION_SOURCE_STEP_HEADER: str = "step_header_inferred"

_SIZE_FIELDS: frozenset[str] = frozenset({"num_tokens", "num_reqs"})
_VALID_GRAPH_MODES: frozenset[str] = frozenset({"eager", "piecewise", "full"})
_VALID_COMPILE_MODES: frozenset[str] = frozenset({"none", "compiled", "external"})
_VALID_OBSERVATION_SOURCES: frozenset[str] = frozenset(
    {OBSERVATION_SOURCE_DIRECT, OBSERVATION_SOURCE_STEP_HEADER}
)


class CompileRange(NamedTuple):
    """Inclusive token-count compilation range `[start, end]`."""

    start: int
    end: int

    def contains(self, num_tokens: int) -> bool:
        return self.start <= num_tokens <= self.end


def find_compile_range(
    num_tokens: int,
    compile_ranges: Sequence[CompileRange],
) -> CompileRange | None:
    """Return the first `CompileRange` containing `num_tokens`, or `None`."""
    for cr in compile_ranges:
        if cr.contains(num_tokens):
            return cr
    return None


@dataclass(frozen=True)
class CaptureDescriptor:
    """Immutable descriptor of a single graph/eager capture shape.

    Size fields (`num_tokens`, `num_reqs`) are stripped when forming a
    `WarmupRegime` key so only the widest descriptor per shared regime runs an
    eager warmup pass before capture.
    """

    num_tokens: int
    num_reqs: int | None = None
    graph_mode: str = "full"
    phase: str = "decode"
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_ubatches: int = 1
    spec_width: int = 0
    mixed_step: bool = False
    has_aux_save_states: bool = False
    seq_len_tier: int = 0
    dtype: str = "bf16"
    backend: str = "common"
    extra_attrs: tuple[tuple[str, Hashable], ...] = ()

    def __post_init__(self) -> None:
        if self.num_tokens <= 0:
            raise ValueError(f"CaptureDescriptor.num_tokens must be > 0 (got {self.num_tokens})")
        if self.num_reqs is not None and self.num_reqs <= 0:
            raise ValueError(f"CaptureDescriptor.num_reqs must be > 0 (got {self.num_reqs})")
        if self.graph_mode not in _VALID_GRAPH_MODES:
            raise ValueError(
                f"Unsupported graph_mode={self.graph_mode!r}; "
                f"expected one of {sorted(_VALID_GRAPH_MODES)}"
            )
        if self.num_ubatches <= 0:
            raise ValueError(
                f"CaptureDescriptor.num_ubatches must be > 0 (got {self.num_ubatches})"
            )
        if self.spec_width < 0:
            raise ValueError(
                f"CaptureDescriptor.spec_width must be >= 0 (got {self.spec_width})"
            )

    def effective_num_reqs(self, max_num_reqs: int) -> int:
        """Resolve the dummy request count used to distinguish 1-token-per-req steps."""
        if max_num_reqs <= 0:
            raise ValueError(f"max_num_reqs must be > 0 (got {max_num_reqs})")
        if self.num_reqs is not None:
            return min(self.num_reqs, max_num_reqs)
        if self.uniform_token_count is not None and self.uniform_token_count > 0:
            return min(max_num_reqs, max(1, self.num_tokens // self.uniform_token_count))
        return min(self.num_tokens, max_num_reqs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_tokens": self.num_tokens,
            "num_reqs": self.num_reqs,
            "graph_mode": self.graph_mode,
            "phase": self.phase,
            "uniform_token_count": self.uniform_token_count,
            "max_query_len": self.max_query_len,
            "num_ubatches": self.num_ubatches,
            "spec_width": self.spec_width,
            "mixed_step": self.mixed_step,
            "has_aux_save_states": self.has_aux_save_states,
            "seq_len_tier": self.seq_len_tier,
            "dtype": self.dtype,
            "backend": self.backend,
            "extra_attrs": [[k, v] for k, v in self.extra_attrs],
        }


class WarmupRegime(NamedTuple):
    """Capture regime shared across batch sizes.

    Warmup deduplication assumes non-compiled kernels specialize only on the
    attributes held in this key.
    """

    desc_type: type[CaptureDescriptor]
    attrs: tuple[tuple[str, Hashable], ...]
    one_token_per_req: bool
    compile_range: CompileRange | None


def warmup_regime_for(
    desc: CaptureDescriptor,
    *,
    max_num_reqs: int,
    compile_ranges: Sequence[CompileRange] = (),
    compile_mode: str = "none",
) -> WarmupRegime | None:
    """Return a shared `WarmupRegime` key for `desc`, or `None` to warm individually."""
    if compile_mode not in _VALID_COMPILE_MODES:
        raise ValueError(
            f"Unsupported compile_mode={compile_mode!r}; "
            f"expected one of {sorted(_VALID_COMPILE_MODES)}"
        )
    if (
        desc.graph_mode == "full"
        and desc.uniform_token_count is None
        and desc.max_query_len is None
    ):
        # Unbounded mixed FULL graphs bind num_tokens as max_query_len and must
        # warm individually rather than deduplicating across batch sizes.
        return None
    compile_range: CompileRange | None = None
    if compile_mode == "compiled":
        if desc.num_ubatches > 1:
            return None
        compile_range = find_compile_range(desc.num_tokens, compile_ranges)
    elif compile_mode != "none":
        return None

    return WarmupRegime(
        desc_type=type(desc),
        attrs=tuple(
            (f.name, getattr(desc, f.name))
            for f in fields(desc)
            if f.name not in _SIZE_FIELDS
        ),
        one_token_per_req=(desc.num_tokens == desc.effective_num_reqs(max_num_reqs)),
        compile_range=compile_range,
    )


def select_descs_to_warm(
    descs: Sequence[CaptureDescriptor],
    *,
    max_num_reqs: int,
    compile_ranges: Sequence[CompileRange] = (),
    compile_mode: str = "none",
    warmup_once_per_regime: bool = True,
) -> list[CaptureDescriptor]:
    """Select the descriptors that require eager warmup, preserving capture order.

    For every shared `WarmupRegime`, only the widest descriptor (largest
    `(num_tokens, effective_num_reqs)`, breaking ties by earliest capture
    position) is selected. Descriptors with `warmup_regime_for(...) is None` are
    always retained.
    """
    if not descs:
        return []
    if not warmup_once_per_regime:
        return list(descs)

    widest_index_by_regime: dict[WarmupRegime, tuple[int, tuple[int, int]]] = {}
    individual_indices: set[int] = set()

    for idx, desc in enumerate(descs):
        regime = warmup_regime_for(
            desc,
            max_num_reqs=max_num_reqs,
            compile_ranges=compile_ranges,
            compile_mode=compile_mode,
        )
        if regime is None:
            individual_indices.add(idx)
            continue
        width = (desc.num_tokens, desc.effective_num_reqs(max_num_reqs))
        prev = widest_index_by_regime.get(regime)
        if prev is None or width > prev[1]:
            widest_index_by_regime[regime] = (idx, width)

    selected_indices = individual_indices | {idx for idx, _ in widest_index_by_regime.values()}
    return [descs[i] for i in sorted(selected_indices)]


@dataclass(frozen=True)
class KernelSpecializationSpec:
    """Declarative specialization key owned by a kernel module for warmup & auditing."""

    backend: str
    kernel_name: str
    dtype: str
    shape_bucket: str
    alignment: int = 1
    has_aux_save_states: bool = False
    mixed_step: bool = False
    spec_width: int = 0
    graph_mode: str = "eager"

    def __post_init__(self) -> None:
        if not self.backend.strip():
            raise ValueError("KernelSpecializationSpec.backend must be non-empty")
        if not self.kernel_name.strip():
            raise ValueError("KernelSpecializationSpec.kernel_name must be non-empty")
        if not self.dtype.strip():
            raise ValueError("KernelSpecializationSpec.dtype must be non-empty")
        if not self.shape_bucket.strip():
            raise ValueError("KernelSpecializationSpec.shape_bucket must be non-empty")
        if self.alignment <= 0:
            raise ValueError(
                f"KernelSpecializationSpec.alignment must be > 0 (got {self.alignment})"
            )
        if self.spec_width < 0:
            raise ValueError(
                f"KernelSpecializationSpec.spec_width must be >= 0 (got {self.spec_width})"
            )
        if self.graph_mode not in _VALID_GRAPH_MODES:
            raise ValueError(
                f"Unsupported graph_mode={self.graph_mode!r}; "
                f"expected one of {sorted(_VALID_GRAPH_MODES)}"
            )

    def canonical_key(self) -> str:
        """Return a stable canonical specialization identifier for manifest diffing."""
        return (
            f"{self.backend}::{self.kernel_name}::{self.dtype}::{self.shape_bucket}"
            f"::align={self.alignment}"
            f"::aux={int(self.has_aux_save_states)}"
            f"::mixed={int(self.mixed_step)}"
            f"::spec={self.spec_width}"
            f"::graph={self.graph_mode}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.canonical_key(),
            "backend": self.backend,
            "kernel_name": self.kernel_name,
            "dtype": self.dtype,
            "shape_bucket": self.shape_bucket,
            "alignment": self.alignment,
            "has_aux_save_states": self.has_aux_save_states,
            "mixed_step": self.mixed_step,
            "spec_width": self.spec_width,
            "graph_mode": self.graph_mode,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> KernelSpecializationSpec:
        return cls(
            backend=str(data["backend"]),
            kernel_name=str(data["kernel_name"]),
            dtype=str(data["dtype"]),
            shape_bucket=str(data["shape_bucket"]),
            alignment=int(data.get("alignment", 1)),
            has_aux_save_states=bool(data.get("has_aux_save_states", False)),
            mixed_step=bool(data.get("mixed_step", False)),
            spec_width=int(data.get("spec_width", 0)),
            graph_mode=str(data.get("graph_mode", "eager")),
        )


KernelSpecsProvider = Callable[[Any], Sequence[KernelSpecializationSpec]]
KernelWarmupCallback = Callable[[Sequence[KernelSpecializationSpec], Any], Any]


@dataclass(frozen=True)
class KernelWarmupEntry:
    """Registered kernel-owned warmup contract."""

    name: str
    backend: str
    model_family: str
    specs_provider: KernelSpecsProvider
    warmup_fn: KernelWarmupCallback | None = None


@dataclass(frozen=True)
class WarmupExecutionReceipt:
    """Explicit execution & verification receipt returned by a warmup executor/callback.

    Distinguishes no-op callback invocation (`None`), confirmed execution (`executed=True`),
    and independently verified warmup (`executed=True, verified=True, verifier=<non-empty>`).
    """

    executed: bool
    verified: bool = False
    verifier: str | None = None
    compile_count_delta: int | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.executed, bool):
            raise TypeError(f"WarmupExecutionReceipt.executed must be bool (got {type(self.executed).__name__})")
        if not isinstance(self.verified, bool):
            raise TypeError(f"WarmupExecutionReceipt.verified must be bool (got {type(self.verified).__name__})")
        if self.verifier is not None and not isinstance(self.verifier, str):
            raise TypeError(f"WarmupExecutionReceipt.verifier must be str or None (got {type(self.verifier).__name__})")
        if self.compile_count_delta is not None and (
            isinstance(self.compile_count_delta, bool)
            or not isinstance(self.compile_count_delta, int)
            or self.compile_count_delta < 0
        ):
            raise ValueError(
                f"WarmupExecutionReceipt.compile_count_delta must be a non-negative int or None (got {self.compile_count_delta!r})"
            )

    @property
    def has_valid_verifier(self) -> bool:
        return self.executed and self.verified and bool(self.verifier and self.verifier.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed": self.executed,
            "verified": self.verified,
            "verifier": self.verifier,
            "compile_count_delta": self.compile_count_delta,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class WarmupRunSummary:
    """Structured summary of executing registered kernel warmups."""

    runner_present: bool
    declared_entries: tuple[str, ...]
    executed_entries: tuple[str, ...]
    declaration_only_entries: tuple[str, ...]
    declared_specs: tuple[KernelSpecializationSpec, ...]
    invoked_specs: tuple[KernelSpecializationSpec, ...]
    executed_specs: tuple[KernelSpecializationSpec, ...]
    verified_specs: tuple[KernelSpecializationSpec, ...]
    failed_specs: tuple[tuple[KernelSpecializationSpec, str], ...]
    warmed_specs: tuple[KernelSpecializationSpec, ...]
    results: dict[str, Any]


def _invoke_runner_verifier(
    verifier: Callable[..., Any],
    spec: KernelSpecializationSpec,
    receipt: WarmupExecutionReceipt,
) -> Any:
    """Invoke `verify_warm_spec(spec, receipt)` (or 1-arg `verify_warm_spec(spec)`)."""
    try:
        sig = inspect.signature(verifier)
    except (TypeError, ValueError):
        return verifier(spec, receipt)
    params = list(sig.parameters.values())
    accepts_varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    positional_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if accepts_varargs or len(positional_params) >= 2:
        return verifier(spec, receipt)
    return verifier(spec)


class WarmupCoverageManifest:
    """Tracks 5 explicit warmup evidence tiers plus failures and runtime JIT events:

    1. `declared_specs` — declared in the kernel warmup registry.
    2. `invoked_specs` — warmup callback/runner method was invoked.
    3. `executed_specs` — callback returned explicit `True` or `WarmupExecutionReceipt(executed=True, ...)`.
       Returning `None` (e.g. a no-op `pass` stub) counts ONLY as `invoked_specs`, never `executed_specs`.
    4. `verified_specs` — confirmed by an independent `verify_warm_spec(spec, receipt)` returning `True`
       or a `WarmupExecutionReceipt(executed=True, verified=True, verifier=<non-empty>)`.
       `warmed_specs` mirrors ONLY `verified_specs`.
    5. `observed_dispatches` — runtime observations tagged with
       `observation_source: "direct_kernel_dispatch" | "step_header_inferred"`.
    """

    def __init__(
        self,
        *,
        backend: str = "common",
        model_family: str = "",
        runner_present: bool = False,
    ) -> None:
        self.backend: str = backend
        self.model_family: str = model_family
        self.runner_present: bool = bool(runner_present)
        self._declared_specs: dict[str, KernelSpecializationSpec] = {}
        self._invoked_specs: dict[str, KernelSpecializationSpec] = {}
        self._invoked_counts: dict[str, int] = {}
        self._executed_specs: dict[str, KernelSpecializationSpec] = {}
        self._executed_counts: dict[str, int] = {}
        self._verified_specs: dict[str, KernelSpecializationSpec] = {}
        self._verified_counts: dict[str, int] = {}
        self._verified_verifiers: dict[str, str] = {}
        self._failed_specs: dict[str, tuple[KernelSpecializationSpec, str]] = {}
        self._observed_specs: dict[str, KernelSpecializationSpec] = {}
        self._observed_counts: dict[str, int] = {}
        self._observed_sources: dict[str, set[str]] = {}
        self._runtime_jit_compilations: dict[str, int] = {}
        self._total_capture_descs: int = 0
        self._warmed_capture_descs: list[CaptureDescriptor] = []

    def record_declared(self, spec: KernelSpecializationSpec) -> str:
        key = spec.canonical_key()
        self._declared_specs[key] = spec
        return key

    def record_invoked(self, spec: KernelSpecializationSpec, *, count: int = 1) -> str:
        key = spec.canonical_key()
        self._declared_specs[key] = spec
        self._invoked_specs[key] = spec
        self._invoked_counts[key] = self._invoked_counts.get(key, 0) + int(count)
        return key

    def record_executed(self, spec: KernelSpecializationSpec, *, count: int = 1) -> str:
        key = spec.canonical_key()
        self._declared_specs[key] = spec
        if key not in self._invoked_specs:
            self._invoked_specs[key] = spec
            self._invoked_counts[key] = self._invoked_counts.get(key, 0) + int(count)
        self._executed_specs[key] = spec
        self._executed_counts[key] = self._executed_counts.get(key, 0) + int(count)
        return key

    def record_verified(
        self,
        spec: KernelSpecializationSpec,
        *,
        count: int = 1,
        verifier: str | None = None,
    ) -> str:
        key = spec.canonical_key()
        self._declared_specs[key] = spec
        if key not in self._invoked_specs:
            self._invoked_specs[key] = spec
            self._invoked_counts[key] = self._invoked_counts.get(key, 0) + int(count)
        if key not in self._executed_specs:
            self._executed_specs[key] = spec
            self._executed_counts[key] = self._executed_counts.get(key, 0) + int(count)
        self._verified_specs[key] = spec
        self._verified_counts[key] = self._verified_counts.get(key, 0) + int(count)
        if verifier and verifier.strip():
            self._verified_verifiers[key] = verifier.strip()
        self._failed_specs.pop(key, None)
        return key

    def record_failed(self, spec: KernelSpecializationSpec, *, reason: str) -> str:
        key = spec.canonical_key()
        self._declared_specs[key] = spec
        self._verified_specs.pop(key, None)
        self._verified_counts.pop(key, None)
        self._verified_verifiers.pop(key, None)
        clean_reason = str(reason).strip() or "unknown warmup failure"
        self._failed_specs[key] = (spec, clean_reason)
        return key

    def record_warmed(
        self,
        spec: KernelSpecializationSpec,
        *,
        count: int = 1,
        verifier: str | None = None,
    ) -> str:
        """Record a verified pre-warmed specialization (alias for `record_verified`)."""
        return self.record_verified(spec, count=count, verifier=verifier)

    def record_observed(
        self,
        spec: KernelSpecializationSpec,
        *,
        count: int = 1,
        observation_source: str = OBSERVATION_SOURCE_DIRECT,
    ) -> str:
        key = spec.canonical_key()
        return self.record_observed_fast(
            key,
            spec,
            count=count,
            observation_source=observation_source,
        )

    def record_observed_fast(
        self,
        canonical_key: str,
        spec: KernelSpecializationSpec,
        *,
        count: int = 1,
        observation_source: str = OBSERVATION_SOURCE_DIRECT,
    ) -> str:
        """O(1) steady-state observation recording using a precomputed canonical key."""
        if observation_source not in _VALID_OBSERVATION_SOURCES:
            raise ValueError(
                f"Unsupported observation_source={observation_source!r}; "
                f"expected one of {sorted(_VALID_OBSERVATION_SOURCES)}"
            )
        if canonical_key not in self._observed_specs:
            self._observed_specs[canonical_key] = spec
            self._observed_counts[canonical_key] = int(count)
            self._observed_sources[canonical_key] = {observation_source}
        else:
            self._observed_counts[canonical_key] += int(count)
            self._observed_sources[canonical_key].add(observation_source)
        return canonical_key

    def _effective_observation_source(self, canonical_key: str) -> str:
        sources = self._observed_sources.get(canonical_key)
        if sources and OBSERVATION_SOURCE_DIRECT in sources:
            return OBSERVATION_SOURCE_DIRECT
        return OBSERVATION_SOURCE_STEP_HEADER

    @property
    def has_direct_observations(self) -> bool:
        return any(
            OBSERVATION_SOURCE_DIRECT in srcs for srcs in self._observed_sources.values()
        )

    def record_capture_plan(
        self,
        all_descs: Sequence[CaptureDescriptor],
        warmed_descs: Sequence[CaptureDescriptor],
    ) -> None:
        self._total_capture_descs = len(all_descs)
        self._warmed_capture_descs = list(warmed_descs)

    def record_runtime_jit(self, kernel_name: str, *, count: int = 1) -> None:
        name = str(kernel_name).strip()
        if not name:
            raise ValueError("kernel_name must be non-empty")
        self._runtime_jit_compilations[name] = (
            self._runtime_jit_compilations.get(name, 0) + int(count)
        )

    def warmup_gaps(self) -> list[str]:
        """Return sorted runtime-observed specialization keys that were NOT verified pre-warmed."""
        return sorted(set(self._observed_specs) - set(self._verified_specs))

    def overwarmed_specs(self) -> list[str]:
        """Return sorted verified pre-warmed specialization keys never observed at runtime."""
        return sorted(set(self._verified_specs) - set(self._observed_specs))

    @property
    def total_runtime_jit_compilations(self) -> int:
        return sum(self._runtime_jit_compilations.values())

    @property
    def coverage_ratio(self) -> float | None:
        if not self._observed_specs:
            return None
        covered = len(set(self._observed_specs) & set(self._verified_specs))
        return round(covered / float(len(self._observed_specs)), 6)

    @property
    def evidence_status(self) -> str:
        if self._failed_specs:
            return "partial_warmup_failure"
        if not self.runner_present:
            return "unexecuted_declaration_only"
        if not self._verified_specs:
            if self._executed_specs:
                return "executed_unverified"
            if self._invoked_specs:
                return "unverified_noop_execution"
            return "unexecuted_declaration_only"
        if self.total_runtime_jit_compilations > 0:
            return "runtime_jit_detected"
        if not self._observed_specs:
            return "no_runtime_observations"
        if self.warmup_gaps() or self.coverage_ratio != 1.0:
            return "warmup_gaps_detected"
        if not self.has_direct_observations:
            return "step_header_inferred_only"
        return "verified_full"

    @property
    def zero_runtime_jit_ok(self) -> bool:
        return self.evidence_status == "verified_full"

    def to_dict(self) -> dict[str, Any]:
        gaps = self.warmup_gaps()
        unused = self.overwarmed_specs()
        deduped = max(0, self._total_capture_descs - len(self._warmed_capture_descs))
        verified_list: list[dict[str, Any]] = []
        for k in sorted(self._verified_specs):
            entry: dict[str, Any] = {
                **self._verified_specs[k].to_dict(),
                "warmup_calls": self._verified_counts[k],
            }
            verifier = self._verified_verifiers.get(k)
            if verifier is not None:
                entry["verifier"] = verifier
            verified_list.append(entry)
        return {
            "schema_version": WARMUP_MANIFEST_SCHEMA_VERSION,
            "backend": self.backend,
            "model_family": self.model_family,
            "runner_present": self.runner_present,
            "evidence_status": self.evidence_status,
            "declared_specs": [
                self._declared_specs[k].to_dict() for k in sorted(self._declared_specs)
            ],
            "invoked_specs": [
                {
                    **self._invoked_specs[k].to_dict(),
                    "invoked_calls": self._invoked_counts[k],
                }
                for k in sorted(self._invoked_specs)
            ],
            "executed_specs": [
                {
                    **self._executed_specs[k].to_dict(),
                    "executed_calls": self._executed_counts[k],
                }
                for k in sorted(self._executed_specs)
            ],
            "verified_specs": verified_list,
            "failed_specs": [
                {
                    **self._failed_specs[k][0].to_dict(),
                    "error": self._failed_specs[k][1],
                }
                for k in sorted(self._failed_specs)
            ],
            "warmed_specs": [dict(item) for item in verified_list],
            "observed_dispatches": [
                {
                    **self._observed_specs[k].to_dict(),
                    "observed_calls": self._observed_counts[k],
                    "prewarmed": k in self._verified_specs,
                    "observation_source": self._effective_observation_source(k),
                }
                for k in sorted(self._observed_specs)
            ],
            "unwarmed_runtime_dispatches": gaps,
            "unused_warmed_specs": unused,
            "coverage_ratio": self.coverage_ratio,
            "runtime_jit_compilations": dict(sorted(self._runtime_jit_compilations.items())),
            "total_runtime_jit_compilations": self.total_runtime_jit_compilations,
            "zero_runtime_jit_ok": self.zero_runtime_jit_ok,
            "capture_plan": {
                "total_descriptors": self._total_capture_descs,
                "warmed_descriptors": len(self._warmed_capture_descs),
                "deduped_descriptors": deduped,
                "warmed": [d.to_dict() for d in self._warmed_capture_descs],
            },
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False) + "\n"

    def export_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(), encoding="utf-8")
        return target

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WarmupCoverageManifest:
        schema = str(data.get("schema_version", ""))
        if schema != WARMUP_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported warmup manifest schema_version={schema!r}; "
                f"expected {WARMUP_MANIFEST_SCHEMA_VERSION!r}"
            )
        has_verified_field = "verified_specs" in data
        verified_raw = data.get("verified_specs") if has_verified_field else data.get("warmed_specs")
        runner_present_raw = data.get("runner_present")
        inferred_runner = bool(verified_raw) if runner_present_raw is None else bool(runner_present_raw)
        manifest = cls(
            backend=str(data.get("backend", "common")),
            model_family=str(data.get("model_family", "")),
            runner_present=inferred_runner,
        )
        for item in data.get("declared_specs") or ():
            manifest.record_declared(KernelSpecializationSpec.from_dict(item))
        for item in data.get("invoked_specs") or ():
            spec = KernelSpecializationSpec.from_dict(item)
            manifest.record_invoked(spec, count=int(item.get("invoked_calls", 1)))
        for item in data.get("executed_specs") or ():
            spec = KernelSpecializationSpec.from_dict(item)
            manifest.record_executed(spec, count=int(item.get("executed_calls", 1)))
        for item in verified_raw or ():
            spec = KernelSpecializationSpec.from_dict(item)
            verifier_raw = item.get("verifier")
            manifest.record_verified(
                spec,
                count=int(item.get("warmup_calls", 1)),
                verifier=str(verifier_raw) if verifier_raw is not None else None,
            )
        for item in data.get("failed_specs") or ():
            spec = KernelSpecializationSpec.from_dict(item)
            manifest.record_failed(spec, reason=str(item.get("error", "unknown warmup failure")))
        for item in data.get("observed_dispatches") or ():
            spec = KernelSpecializationSpec.from_dict(item)
            obs_src = str(item.get("observation_source") or OBSERVATION_SOURCE_DIRECT)
            manifest.record_observed(
                spec,
                count=int(item.get("observed_calls", 1)),
                observation_source=obs_src,
            )
        for kname, cnt in (data.get("runtime_jit_compilations") or {}).items():
            manifest.record_runtime_jit(str(kname), count=int(cnt))
        cap = data.get("capture_plan") or {}
        warmed_raw = cap.get("warmed") or ()
        warmed_descs = [
            CaptureDescriptor(
                num_tokens=int(d["num_tokens"]),
                num_reqs=int(d["num_reqs"]) if d.get("num_reqs") is not None else None,
                graph_mode=str(d.get("graph_mode", "full")),
                phase=str(d.get("phase", "decode")),
                uniform_token_count=(
                    int(d["uniform_token_count"])
                    if d.get("uniform_token_count") is not None
                    else None
                ),
                max_query_len=(
                    int(d["max_query_len"]) if d.get("max_query_len") is not None else None
                ),
                num_ubatches=int(d.get("num_ubatches", 1)),
                spec_width=int(d.get("spec_width", 0)),
                mixed_step=bool(d.get("mixed_step", False)),
                has_aux_save_states=bool(d.get("has_aux_save_states", False)),
                seq_len_tier=int(d.get("seq_len_tier", 0)),
                dtype=str(d.get("dtype", "bf16")),
                backend=str(d.get("backend", "common")),
                extra_attrs=tuple((str(k), v) for k, v in (d.get("extra_attrs") or ())),
            )
            for d in warmed_raw
        ]
        manifest._total_capture_descs = int(cap.get("total_descriptors", len(warmed_descs)))
        manifest._warmed_capture_descs = warmed_descs
        return manifest

    @classmethod
    def load_json(cls, path: str | Path) -> WarmupCoverageManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


class KernelWarmupRegistry:
    """Registry mapping kernel modules to their reachable specialization specs and warmups."""

    def __init__(self) -> None:
        self._entries: dict[str, KernelWarmupEntry] = {}

    def register(
        self,
        name: str,
        *,
        backend: str,
        model_family: str,
        specs: Sequence[KernelSpecializationSpec] | KernelSpecsProvider,
        warmup_fn: KernelWarmupCallback | None = None,
        overwrite: bool = False,
    ) -> KernelWarmupEntry:
        norm_name = name.strip()
        if not norm_name:
            raise ValueError("KernelWarmupEntry.name must be non-empty")
        if norm_name in self._entries and not overwrite:
            raise ValueError(f"Kernel warmup entry {norm_name!r} is already registered")
        if callable(specs):
            provider: KernelSpecsProvider = specs
        else:
            provider = _static_specs_provider(tuple(specs))
        entry = KernelWarmupEntry(
            name=norm_name,
            backend=backend.strip().lower(),
            model_family=model_family.strip().lower(),
            specs_provider=provider,
            warmup_fn=warmup_fn,
        )
        self._entries[norm_name] = entry
        return entry

    def entries(
        self,
        *,
        backend: str | None = None,
        model_family: str | None = None,
    ) -> list[KernelWarmupEntry]:
        be = backend.strip().lower() if backend is not None else None
        mf = model_family.strip().lower() if model_family is not None else None
        out: list[KernelWarmupEntry] = []
        for entry in self._entries.values():
            if be is not None and entry.backend not in (be, "common"):
                continue
            if mf is not None and entry.model_family not in (mf, "all"):
                continue
            out.append(entry)
        return out

    def collect_specs(
        self,
        *,
        backend: str | None = None,
        model_family: str | None = None,
        context: Any = None,
    ) -> list[KernelSpecializationSpec]:
        collected: list[KernelSpecializationSpec] = []
        seen: set[str] = set()
        for entry in self.entries(backend=backend, model_family=model_family):
            for spec in entry.specs_provider(context):
                key = spec.canonical_key()
                if key not in seen:
                    seen.add(key)
                    collected.append(spec)
        return collected

    def run_warmups(
        self,
        *,
        backend: str | None = None,
        model_family: str | None = None,
        context: Any = None,
        manifest: WarmupCoverageManifest | None = None,
    ) -> WarmupRunSummary:
        runner_present = context is not None
        if manifest is not None:
            manifest.runner_present = runner_present

        declared_entries: list[str] = []
        executed_entries: list[str] = []
        declaration_only_entries: list[str] = []
        declared_specs: list[KernelSpecializationSpec] = []
        invoked_specs: list[KernelSpecializationSpec] = []
        executed_specs: list[KernelSpecializationSpec] = []
        verified_specs: list[KernelSpecializationSpec] = []
        failed_specs: list[tuple[KernelSpecializationSpec, str]] = []
        results: dict[str, Any] = {}

        runner_executor = getattr(context, "warm_spec", None) if runner_present else None
        runner_verifier = getattr(context, "verify_warm_spec", None) if runner_present else None
        has_runner_executor = callable(runner_executor)
        has_runner_verifier = callable(runner_verifier)

        def _evaluate_spec_outcome(
            spec: KernelSpecializationSpec,
            raw_res: Any,
        ) -> tuple[bool, bool, bool]:
            """Classify a single spec callback return value into (executed, verified, failed)."""
            if raw_res is False:
                reason = "warm_spec returned False"
                failed_specs.append((spec, reason))
                if manifest is not None:
                    manifest.record_failed(spec, reason=reason)
                return False, False, True

            if isinstance(raw_res, WarmupExecutionReceipt):
                receipt = raw_res
                if not receipt.executed:
                    reason = receipt.detail.strip() or "WarmupExecutionReceipt(executed=False)"
                    failed_specs.append((spec, reason))
                    if manifest is not None:
                        manifest.record_failed(spec, reason=reason)
                    return False, False, True
            elif raw_res is True:
                receipt = WarmupExecutionReceipt(executed=True)
            else:
                # Returning None (e.g. `def warm_spec(self, spec): pass`) or an untyped value
                # is ONLY invoked, never executed and never verified.
                return False, False, False

            executed_specs.append(spec)
            if manifest is not None:
                manifest.record_executed(spec)

            verifier_name: str | None = None
            verified_ok = False
            if has_runner_verifier and runner_verifier is not None:
                try:
                    verify_res = _invoke_runner_verifier(runner_verifier, spec, receipt)
                except Exception as exc:
                    reason = f"verify_warm_spec failed: {type(exc).__name__}: {exc}"
                    failed_specs.append((spec, reason))
                    if manifest is not None:
                        manifest.record_failed(spec, reason=reason)
                    return True, False, True
                if verify_res is False:
                    reason = "verify_warm_spec returned False"
                    failed_specs.append((spec, reason))
                    if manifest is not None:
                        manifest.record_failed(spec, reason=reason)
                    return True, False, True
                if isinstance(verify_res, WarmupExecutionReceipt):
                    if not verify_res.executed:
                        reason = (
                            verify_res.detail.strip()
                            or "verify_warm_spec returned executed=False"
                        )
                        failed_specs.append((spec, reason))
                        if manifest is not None:
                            manifest.record_failed(spec, reason=reason)
                        return True, False, True
                    if verify_res.has_valid_verifier:
                        verified_ok = True
                        verifier_name = verify_res.verifier
                elif verify_res is True:
                    verified_ok = True
                    verifier_name = receipt.verifier or "verify_warm_spec"
            elif receipt.has_valid_verifier:
                verified_ok = True
                verifier_name = receipt.verifier

            if verified_ok:
                verified_specs.append(spec)
                if manifest is not None:
                    manifest.record_verified(spec, verifier=verifier_name)
                return True, True, False
            return True, False, False

        for entry in self.entries(backend=backend, model_family=model_family):
            specs = tuple(entry.specs_provider(context))
            declared_entries.append(entry.name)
            for spec in specs:
                declared_specs.append(spec)
                if manifest is not None:
                    manifest.record_declared(spec)

            if not runner_present:
                declaration_only_entries.append(entry.name)
                results[entry.name] = "declaration_only:no_runner"
                continue

            if entry.warmup_fn is None:
                if not has_runner_executor or runner_executor is None:
                    declaration_only_entries.append(entry.name)
                    results[entry.name] = "declaration_only:no_warm_spec"
                    continue
                executed_entries.append(entry.name)
                invoked_count = 0
                exec_count = 0
                ok_count = 0
                fail_count = 0
                for spec in specs:
                    invoked_specs.append(spec)
                    invoked_count += 1
                    if manifest is not None:
                        manifest.record_invoked(spec)
                    try:
                        exec_res = runner_executor(spec)
                    except Exception as exc:
                        reason = f"{type(exc).__name__}: {exc}"
                        failed_specs.append((spec, reason))
                        if manifest is not None:
                            manifest.record_failed(spec, reason=reason)
                        fail_count += 1
                        continue
                    did_exec, did_verify, did_fail = _evaluate_spec_outcome(spec, exec_res)
                    if did_exec:
                        exec_count += 1
                    if did_verify:
                        ok_count += 1
                    if did_fail:
                        fail_count += 1
                results[entry.name] = {
                    "invoked": invoked_count,
                    "executed": exec_count,
                    "verified": ok_count,
                    "failed": fail_count,
                }
                continue

            executed_entries.append(entry.name)
            for spec in specs:
                invoked_specs.append(spec)
                if manifest is not None:
                    manifest.record_invoked(spec)
            try:
                res = entry.warmup_fn(specs, context)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                for spec in specs:
                    failed_specs.append((spec, reason))
                    if manifest is not None:
                        manifest.record_failed(spec, reason=reason)
                results[entry.name] = {"error": reason}
                continue
            results[entry.name] = res
            for spec in specs:
                if isinstance(res, Mapping):
                    per_spec_res = res.get(spec, res.get(spec.canonical_key()))
                else:
                    per_spec_res = res
                _evaluate_spec_outcome(spec, per_spec_res)

        return WarmupRunSummary(
            runner_present=runner_present,
            declared_entries=tuple(declared_entries),
            executed_entries=tuple(executed_entries),
            declaration_only_entries=tuple(declaration_only_entries),
            declared_specs=tuple(declared_specs),
            invoked_specs=tuple(invoked_specs),
            executed_specs=tuple(executed_specs),
            verified_specs=tuple(verified_specs),
            failed_specs=tuple(failed_specs),
            warmed_specs=tuple(verified_specs),
            results=results,
        )

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._entries


def _static_specs_provider(
    specs: tuple[KernelSpecializationSpec, ...],
) -> KernelSpecsProvider:
    def _provider(_ctx: Any) -> Sequence[KernelSpecializationSpec]:
        return specs

    return _provider


DEFAULT_KERNEL_WARMUP_REGISTRY: KernelWarmupRegistry = KernelWarmupRegistry()


def register_kernel_warmup(
    name: str,
    *,
    backend: str,
    model_family: str,
    specs: Sequence[KernelSpecializationSpec] | KernelSpecsProvider,
    registry: KernelWarmupRegistry | None = None,
    overwrite: bool = False,
) -> Callable[[KernelWarmupCallback], KernelWarmupCallback]:
    """Decorator registering a kernel-owned warmup callback and its specialization specs."""
    target_registry = DEFAULT_KERNEL_WARMUP_REGISTRY if registry is None else registry

    def _decorator(fn: KernelWarmupCallback) -> KernelWarmupCallback:
        target_registry.register(
            name,
            backend=backend,
            model_family=model_family,
            specs=specs,
            warmup_fn=fn,
            overwrite=overwrite,
        )
        return fn

    return _decorator


def _qwen4_gdn_specs(backend: str, *, state_dtype: str = "bf16") -> tuple[KernelSpecializationSpec, ...]:
    return (
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_gdn_decode",
            dtype=state_dtype,
            shape_bucket="decode_q1",
            alignment=1,
            has_aux_save_states=False,
            mixed_step=False,
            spec_width=0,
            graph_mode="full",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_gdn_grouped_prefill",
            dtype=state_dtype,
            shape_bucket="rows>=128_aligned16",
            alignment=16,
            has_aux_save_states=True,
            mixed_step=False,
            spec_width=0,
            graph_mode="eager",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_gdn_grouped_prefill",
            dtype=state_dtype,
            shape_bucket="rows>=128_unaligned",
            alignment=1,
            has_aux_save_states=True,
            mixed_step=False,
            spec_width=0,
            graph_mode="eager",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_gdn_spec_verify",
            dtype=state_dtype,
            shape_bucket="verify_q4",
            alignment=1,
            has_aux_save_states=True,
            mixed_step=False,
            spec_width=3,
            graph_mode="full",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_gdn_mixed_prefill_decode",
            dtype=state_dtype,
            shape_bucket="mixed_prefill_decode",
            alignment=16,
            has_aux_save_states=True,
            mixed_step=True,
            spec_width=3,
            graph_mode="piecewise",
        ),
    )


def _qwen4_qsa_specs(
    backend: str,
    *,
    kv_dtypes: Sequence[str] = ("bf16", "nvfp4"),
) -> tuple[KernelSpecializationSpec, ...]:
    specs: list[KernelSpecializationSpec] = [
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_qsa_indexer_decode",
            dtype="bf16",
            shape_bucket="decode_mqa_paged",
            alignment=16,
            has_aux_save_states=False,
            mixed_step=False,
            spec_width=0,
            graph_mode="full",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_qsa_gvr2_topk",
            dtype="fp32",
            shape_bucket="decode_topk_width",
            alignment=16,
            has_aux_save_states=False,
            mixed_step=False,
            spec_width=0,
            graph_mode="full",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="qwen4_qsa_gvr2_topk",
            dtype="fp32",
            shape_bucket="prefill_topk_width",
            alignment=16,
            has_aux_save_states=False,
            mixed_step=False,
            spec_width=0,
            graph_mode="eager",
        ),
    ]
    for kv_dtype in kv_dtypes:
        specs.append(
            KernelSpecializationSpec(
                backend=backend,
                kernel_name="qwen4_qsa_sparse_paged_attn",
                dtype=kv_dtype,
                shape_bucket="sparse_splitk_merge",
                alignment=16,
                has_aux_save_states=False,
                mixed_step=False,
                spec_width=0,
                graph_mode="full",
            )
        )
        specs.append(
            KernelSpecializationSpec(
                backend=backend,
                kernel_name="qwen4_qsa_hisparse_decode",
                dtype=kv_dtype,
                shape_bucket="hisparse_hot_cache",
                alignment=16,
                has_aux_save_states=False,
                mixed_step=False,
                spec_width=0,
                graph_mode="full",
            )
        )
    return tuple(specs)


def _moe_specs(backend: str, *, weight_dtype: str) -> tuple[KernelSpecializationSpec, ...]:
    return (
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="moe_fused_gemv_decode",
            dtype=weight_dtype,
            shape_bucket="rows<=16",
            alignment=1,
            has_aux_save_states=False,
            mixed_step=False,
            spec_width=0,
            graph_mode="full",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="moe_grouped_gemm_prefill",
            dtype=weight_dtype,
            shape_bucket="rows>=128_aligned16",
            alignment=16,
            has_aux_save_states=False,
            mixed_step=False,
            spec_width=0,
            graph_mode="piecewise",
        ),
        KernelSpecializationSpec(
            backend=backend,
            kernel_name="moe_grouped_gemm_mixed",
            dtype=weight_dtype,
            shape_bucket="mixed_prefill_decode",
            alignment=16,
            has_aux_save_states=False,
            mixed_step=True,
            spec_width=3,
            graph_mode="piecewise",
        ),
    )


def _register_builtin_kernel_warmups(registry: KernelWarmupRegistry) -> None:
    """Register backend-isolated concrete Qwen4/GDN/QSA/MoE warmup descriptors."""
    for backend, gdn_dtype, qsa_dtypes, moe_dtype in (
        ("sm120", "bf16", ("bf16", "nvfp4"), "mxfp4"),
        ("sail", "bf16", ("bf16",), "mxfp4"),
        ("ascend", "bf16", ("bf16",), "w8a8"),
        ("dcu", "bf16", ("bf16",), "fp8_e4m3"),
    ):
        gdn_specs = _qwen4_gdn_specs(backend, state_dtype=gdn_dtype)
        qsa_specs = _qwen4_qsa_specs(backend, kv_dtypes=qsa_dtypes)
        moe_specs = _moe_specs(backend, weight_dtype=moe_dtype)

        registry.register(
            f"qwen4_gdn_{backend}",
            backend=backend,
            model_family="qwen4",
            specs=_static_specs_provider(gdn_specs),
            warmup_fn=None,
        )
        registry.register(
            f"qwen4_qsa_{backend}",
            backend=backend,
            model_family="qwen4",
            specs=_static_specs_provider(qsa_specs),
            warmup_fn=None,
        )
        registry.register(
            f"moe_{backend}",
            backend=backend,
            model_family="all",
            specs=_static_specs_provider(moe_specs),
            warmup_fn=None,
        )


_register_builtin_kernel_warmups(DEFAULT_KERNEL_WARMUP_REGISTRY)


@runtime_checkable
class BlockZeroerProtocol(Protocol):
    """Protocol for zeroing KV cache pages by physical block ID."""

    def zero_block_ids(self, block_ids: Sequence[int]) -> None: ...


@dataclass
class NullBlockIsolationReport:
    """Observable outcome of a `preserve_serving_state` null-block isolation block."""

    null_block_id: int = 0
    requests_drained_before: int = 0
    requests_drained_after: int = 0
    redirect_enabled: bool = False
    redirect_restored: bool = False
    page_table_redirected: bool = False
    page_table_restored: bool = False
    null_blocks_zeroed: tuple[int, ...] = ()


@dataclass
class NullBlockKvTarget:
    """Pure-Python / NumPy KV serving-state adapter for `preserve_serving_state`.

    Wraps a mutable page table and KV cache buffer (2D+ sequence/ndarray where
    axis 0 indexes physical blocks) so warmup writes redirect to `null_block_id`
    and never pollute live KV pages `1..N`.
    """

    page_table: Any
    kv_buffers: list[Any] = field(default_factory=list)
    active_requests: list[str] = field(default_factory=list)
    redirect_writes_to_null_block: bool = False
    zeroed_history: list[int] = field(default_factory=list)

    def remove_all_requests(self) -> int:
        count = len(self.active_requests)
        self.active_requests.clear()
        return count

    def zero_block_ids(self, block_ids: Sequence[int]) -> None:
        for bid in block_ids:
            idx = int(bid)
            self.zeroed_history.append(idx)
            for buf in self.kv_buffers:
                _zero_block_slice(buf, idx)


def _zero_block_slice(buf: Any, block_id: int) -> None:
    slot = buf[block_id]
    if hasattr(slot, "zero_"):
        slot.zero_()
    elif hasattr(slot, "fill"):
        slot.fill(0)
    elif isinstance(slot, bytearray):
        slot[:] = bytes(len(slot))
    elif isinstance(slot, list):
        for i in range(len(slot)):
            slot[i] = 0
    else:
        buf[block_id] = 0


def _drain_requests(target: Any) -> int:
    remove_all = getattr(target, "remove_all_requests", None)
    if callable(remove_all):
        res = remove_all()
        return int(res) if isinstance(res, int) else 0
    req_states = getattr(target, "req_states", None)
    remove_one = getattr(target, "_remove_request", None)
    if req_states is not None and callable(remove_one):
        req_map = getattr(req_states, "req_id_to_index", None)
        if isinstance(req_map, Mapping):
            req_ids = list(req_map)
            for req_id in req_ids:
                remove_one(req_id)
            return len(req_ids)
    return 0


def _snapshot_and_redirect_page_table(page_table: Any, null_block_id: int) -> Any:
    if hasattr(page_table, "clone") and hasattr(page_table, "fill_"):
        snapshot = page_table.clone()
        page_table.fill_(null_block_id)
        return ("tensor", snapshot)
    if hasattr(page_table, "copy") and hasattr(page_table, "fill"):
        snapshot = page_table.copy()
        page_table.fill(null_block_id)
        return ("ndarray", snapshot)
    if isinstance(page_table, list):
        snapshot = list(page_table)
        for i in range(len(page_table)):
            if isinstance(page_table[i], list):
                snapshot[i] = list(page_table[i])
                page_table[i][:] = [null_block_id] * len(page_table[i])
            else:
                page_table[i] = null_block_id
        return ("list", snapshot)
    return None


def _restore_page_table(page_table: Any, saved: Any) -> bool:
    if saved is None:
        return False
    kind, snapshot = saved
    if kind == "tensor":
        page_table.copy_(snapshot)
        return True
    if kind == "ndarray":
        page_table[...] = snapshot
        return True
    if kind == "list":
        for i in range(len(snapshot)):
            if isinstance(snapshot[i], list):
                page_table[i][:] = snapshot[i]
            else:
                page_table[i] = snapshot[i]
        return True
    return False


def _zero_null_block(target: Any, null_block_id: int) -> bool:
    zeroer = getattr(target, "kv_block_zeroer", None)
    if zeroer is not None and callable(getattr(zeroer, "zero_block_ids", None)):
        zeroer.zero_block_ids([null_block_id])
        return True
    direct_zeroer = getattr(target, "zero_block_ids", None)
    if callable(direct_zeroer):
        direct_zeroer([null_block_id])
        return True
    kv_buffers = getattr(target, "kv_buffers", None)
    if kv_buffers:
        for buf in kv_buffers:
            _zero_block_slice(buf, null_block_id)
        return True
    return False


@contextmanager
def preserve_serving_state(
    target: Any,
    *,
    null_block_id: int = 0,
) -> Iterator[NullBlockIsolationReport]:
    """Isolate warmup KV writes to `null_block_id` (default `0`) and restore on exit.

    Mirrors vLLM's `preserve_serving_state`:
    1. Drains warmup/parked request slots before entering warmup.
    2. Redirects KV writes to `null_block_id` (via `block_tables.redirect_writes_to_null_block`,
       `target.redirect_writes_to_null_block`, and/or snapshotting+filling `page_table`).
    3. On exit (including on exception), drains warmup requests, restores write-redirection
       flags and any saved page table, and zeroes `null_block_id` so live KV pages `1..N`
       are never polluted.
    """
    if null_block_id < 0:
        raise ValueError(f"null_block_id must be >= 0 (got {null_block_id})")

    report = NullBlockIsolationReport(null_block_id=int(null_block_id))
    report.requests_drained_before = _drain_requests(target)

    redirect_owner: Any = None
    prev_redirect: bool | None = None
    block_tables = getattr(target, "block_tables", None)
    if block_tables is not None and hasattr(block_tables, "redirect_writes_to_null_block"):
        redirect_owner = block_tables
    elif hasattr(target, "redirect_writes_to_null_block"):
        redirect_owner = target

    if redirect_owner is not None:
        prev_redirect = bool(redirect_owner.redirect_writes_to_null_block)
        redirect_owner.redirect_writes_to_null_block = True
        report.redirect_enabled = True

    page_table = getattr(target, "page_table", None)
    saved_page_table = None
    if page_table is not None:
        saved_page_table = _snapshot_and_redirect_page_table(page_table, null_block_id)
        report.page_table_redirected = saved_page_table is not None

    try:
        yield report
    finally:
        report.requests_drained_after = _drain_requests(target)
        if redirect_owner is not None and prev_redirect is not None:
            redirect_owner.redirect_writes_to_null_block = prev_redirect
            report.redirect_restored = True
        if page_table is not None and saved_page_table is not None:
            report.page_table_restored = _restore_page_table(page_table, saved_page_table)
        if _zero_null_block(target, null_block_id):
            report.null_blocks_zeroed = (int(null_block_id),)


def normalize_warmup_backend(raw_backend: str | None) -> str:
    """Normalize runtime backend labels to canonical `KernelWarmupRegistry` backend names."""
    norm = str(raw_backend or "").strip().lower()
    if norm in ("", "auto", "cuda", "sm120"):
        return "sm120"
    if norm in ("sail", "ppu"):
        return "sail"
    if norm in ("ascend", "npu"):
        return "ascend"
    if norm in ("dcu", "hip", "rocm"):
        return "dcu"
    return norm


def normalize_warmup_model_family(model_type: str | None) -> str:
    """Normalize HF `model_type` strings to `KernelWarmupRegistry` model families."""
    norm = str(model_type or "").strip().lower()
    if norm.startswith(("qwen4", "qwen3_8", "qwen3_5")):
        return "qwen4"
    return norm


def collect_runner_capture_descriptors(
    runner: Any,
    *,
    backend: str,
) -> list[CaptureDescriptor]:
    """Extract sorted `CaptureDescriptor` entries from live runner graph dictionaries."""
    if runner is None:
        return []
    descs: list[CaptureDescriptor] = []
    decode_graphs = getattr(runner, "decode_graphs", None)
    if isinstance(decode_graphs, Mapping):
        for key in sorted(k for k in decode_graphs if isinstance(k, int) and k > 0):
            descs.append(
                CaptureDescriptor(
                    num_tokens=int(key),
                    num_reqs=int(key),
                    graph_mode="full",
                    phase="decode",
                    uniform_token_count=1,
                    backend=backend,
                )
            )
    verify_graphs = getattr(runner, "verify_graphs", None)
    if isinstance(verify_graphs, Mapping):
        for key in verify_graphs:
            if isinstance(key, int) and key > 0:
                descs.append(
                    CaptureDescriptor(
                        num_tokens=int(key),
                        num_reqs=int(key),
                        graph_mode="full",
                        phase="verify",
                        spec_width=max(1, int(getattr(runner, "num_spec_tokens", 1) or 1)),
                        backend=backend,
                    )
                )
            elif (
                isinstance(key, tuple)
                and len(key) >= 2
                and isinstance(key[0], int)
                and isinstance(key[1], int)
                and key[0] > 0
                and key[1] > 0
            ):
                descs.append(
                    CaptureDescriptor(
                        num_tokens=int(key[0]) * (1 + int(key[1])),
                        num_reqs=int(key[0]),
                        graph_mode="full",
                        phase="verify",
                        uniform_token_count=1 + int(key[1]),
                        spec_width=int(key[1]),
                        backend=backend,
                    )
                )
    prefill_graphs = getattr(runner, "prefill_graphs", None)
    if isinstance(prefill_graphs, Mapping):
        for key in sorted(k for k in prefill_graphs if isinstance(k, int) and k > 0):
            descs.append(
                CaptureDescriptor(
                    num_tokens=int(key),
                    num_reqs=1,
                    graph_mode="piecewise",
                    phase="prefill",
                    backend=backend,
                )
            )
    return descs


def resolve_warmup_manifest_output_path(manifest_path: str | Path, *, rank: int = 0) -> Path | None:
    """Resolve rank-safe warmup manifest path (rank 0 writes exact path; peers write `.rank<N>.json`)."""
    raw = str(manifest_path or "").strip()
    if not raw:
        return None
    if int(rank) == 0:
        return Path(raw)
    return Path(f"{raw}.rank{int(rank)}.json")


def run_and_export_warmup_manifest(
    *,
    runner: Any = None,
    backend: str | None = None,
    model_family: str | None = None,
    rank: int = 0,
    manifest_path: str | Path = "",
    auditor: Any = None,
    registry: KernelWarmupRegistry | None = None,
    warmup_once_per_regime: bool = True,
) -> WarmupCoverageManifest:
    """Execute registered kernel warmups, attach `WarmupCoverageManifest` to `exec_auditor`, and export JSON.

    Called during real worker startup (`RuntimeLoop.__init__`) and after in-place graph
    recapture (`GraphLifecycleRegistry.recapture`) so `XENGINE_WARMUP_MANIFEST_PATH` and
    `ExecutionPathAuditor.build_report()["warmup_coverage"]` always reflect live warmup state.
    """
    inferred_backend = backend or getattr(runner, "backend_name", None)
    norm_backend = normalize_warmup_backend(inferred_backend)
    inferred_family = model_family or getattr(runner, "model_type", None) or ""
    norm_family = normalize_warmup_model_family(inferred_family)
    reg = DEFAULT_KERNEL_WARMUP_REGISTRY if registry is None else registry

    manifest = WarmupCoverageManifest(
        backend=norm_backend,
        model_family=norm_family,
        runner_present=runner is not None,
    )
    reg.run_warmups(
        backend=norm_backend,
        model_family=norm_family,
        context=runner,
        manifest=manifest,
    )

    all_descs = collect_runner_capture_descriptors(runner, backend=norm_backend)
    if all_descs:
        max_reqs = max((d.num_reqs or d.num_tokens for d in all_descs), default=1)
        warmed_descs = select_descs_to_warm(
            all_descs,
            max_num_reqs=max_reqs,
            warmup_once_per_regime=warmup_once_per_regime,
        )
        manifest.record_capture_plan(all_descs, warmed_descs)

    target_auditor = auditor if auditor is not None else getattr(runner, "exec_auditor", None)
    if target_auditor is not None and hasattr(target_auditor, "attach_warmup_manifest"):
        target_auditor.attach_warmup_manifest(manifest)

    if runner is not None:
        try:
            runner.warmup_manifest = manifest
        except (AttributeError, TypeError):
            pass

    out_path = resolve_warmup_manifest_output_path(manifest_path, rank=rank)
    if out_path is not None:
        manifest.export_json(out_path)

    return manifest


def record_step_warmup_observation(
    manifest: WarmupCoverageManifest | None,
    *,
    header: Any = None,
    spec: KernelSpecializationSpec | None = None,
    kernel_name: str | None = None,
    dtype: str = "bf16",
    shape_bucket: str | None = None,
    alignment: int | None = None,
    has_aux_save_states: bool | None = None,
    mixed_step: bool | None = None,
    spec_width: int | None = None,
    graph_mode: str | None = None,
    observation_source: str | None = None,
    triton_recomp_deltas: Mapping[str, int] | None = None,
    cache: dict[tuple[Any, ...], tuple[str, KernelSpecializationSpec]] | None = None,
    max_cache_entries: int = 256,
) -> str | None:
    """Zero-sync O(1) steady-state helper recording runtime step dispatches and JIT deltas.

    Explicit `spec` observations default to `observation_source="direct_kernel_dispatch"`,
    whereas observations inferred from a `StepHeader` default to
    `observation_source="step_header_inferred"` so step-header inference is never
    conflated with direct kernel dispatch telemetry.
    """
    if manifest is None:
        return None

    observed_key: str | None = None
    if spec is not None:
        eff_source = observation_source or OBSERVATION_SOURCE_DIRECT
        if cache is not None:
            cache_key = ("spec", spec)
            cached = cache.get(cache_key)
            if cached is not None:
                canonical_key, cached_spec = cached
                observed_key = manifest.record_observed_fast(
                    canonical_key,
                    cached_spec,
                    observation_source=eff_source,
                )
            else:
                canonical_key = spec.canonical_key()
                if len(cache) < max_cache_entries:
                    cache[cache_key] = (canonical_key, spec)
                observed_key = manifest.record_observed_fast(
                    canonical_key,
                    spec,
                    observation_source=eff_source,
                )
        else:
            observed_key = manifest.record_observed(spec, observation_source=eff_source)
    elif header is not None or kernel_name is not None:
        eff_source = observation_source or (
            OBSERVATION_SOURCE_STEP_HEADER if header is not None else OBSERVATION_SOURCE_DIRECT
        )
        flags = int(getattr(header, "flags", 0)) if header is not None else 0
        is_decode = (flags & 1) != 0
        num_seqs = int(getattr(header, "num_seqs", 0)) if header is not None else 0
        num_tokens = int(getattr(header, "num_encoder_tokens", 0)) if header is not None else 0
        enc_bucket = int(getattr(header, "encoder_graph_bucket", 0)) if header is not None else 0
        dec_bucket = int(getattr(header, "decoder_graph_bucket", 0)) if header is not None else 0
        is_verify_flag = bool(getattr(header, "is_dspark_verify", 0)) if header is not None else False

        eff_spec_width = (
            int(spec_width)
            if spec_width is not None
            else (
                max(0, (num_tokens // max(1, num_seqs)) - 1)
                if (is_verify_flag or (is_decode and num_seqs > 0 and num_tokens > num_seqs))
                else 0
            )
        )
        eff_mixed = (
            bool(mixed_step)
            if mixed_step is not None
            else ((not is_decode) and num_seqs > 1 and num_tokens > num_seqs)
        )
        if graph_mode is not None:
            eff_graph_mode = str(graph_mode)
        elif enc_bucket > 0 and dec_bucket > 0:
            eff_graph_mode = "full"
        elif enc_bucket > 0 or dec_bucket > 0:
            eff_graph_mode = "piecewise"
        else:
            eff_graph_mode = "eager"

        if alignment is not None:
            eff_alignment = int(alignment)
        elif (is_decode and eff_spec_width == 0) or (eff_spec_width > 0 and not eff_mixed):
            eff_alignment = 1
        else:
            eff_alignment = 16 if (num_tokens > 0 and num_tokens % 16 == 0) else 1

        if shape_bucket is not None:
            eff_shape_bucket = str(shape_bucket)
        elif eff_mixed:
            eff_shape_bucket = "mixed_prefill_decode"
        elif eff_spec_width > 0:
            eff_shape_bucket = f"verify_q{1 + eff_spec_width}"
        elif is_decode:
            eff_shape_bucket = "decode_q1"
        elif num_tokens >= 128 and num_tokens % 16 == 0:
            eff_shape_bucket = "rows>=128_aligned16"
        elif num_tokens >= 128:
            eff_shape_bucket = "rows>=128_unaligned"
        else:
            eff_shape_bucket = f"prefill_rows={max(1, num_tokens)}"

        if has_aux_save_states is not None:
            eff_aux = bool(has_aux_save_states)
        else:
            eff_aux = (not is_decode) or (eff_spec_width > 0) or eff_mixed

        if kernel_name is not None:
            eff_kernel_name = str(kernel_name)
        elif manifest.model_family == "qwen4":
            if eff_mixed:
                eff_kernel_name = "qwen4_gdn_mixed_prefill_decode"
            elif eff_spec_width > 0:
                eff_kernel_name = "qwen4_gdn_spec_verify"
            elif is_decode:
                eff_kernel_name = "qwen4_gdn_decode"
            else:
                eff_kernel_name = "qwen4_gdn_grouped_prefill"
        else:
            if eff_mixed:
                eff_kernel_name = "step_mixed_prefill_decode"
            elif eff_spec_width > 0:
                eff_kernel_name = "step_spec_verify"
            elif is_decode:
                eff_kernel_name = "step_decode"
            else:
                eff_kernel_name = "step_prefill"

        cache_key = (
            manifest.backend,
            eff_kernel_name,
            dtype,
            eff_shape_bucket,
            eff_alignment,
            eff_aux,
            eff_mixed,
            eff_spec_width,
            eff_graph_mode,
        )
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                canonical_key, cached_spec = cached
                observed_key = manifest.record_observed_fast(
                    canonical_key,
                    cached_spec,
                    observation_source=eff_source,
                )
            else:
                spec_obj = KernelSpecializationSpec(
                    backend=manifest.backend,
                    kernel_name=eff_kernel_name,
                    dtype=dtype,
                    shape_bucket=eff_shape_bucket,
                    alignment=eff_alignment,
                    has_aux_save_states=eff_aux,
                    mixed_step=eff_mixed,
                    spec_width=eff_spec_width,
                    graph_mode=eff_graph_mode,
                )
                canonical_key = spec_obj.canonical_key()
                if len(cache) < max_cache_entries:
                    cache[cache_key] = (canonical_key, spec_obj)
                observed_key = manifest.record_observed_fast(
                    canonical_key,
                    spec_obj,
                    observation_source=eff_source,
                )
        else:
            spec_obj = KernelSpecializationSpec(
                backend=manifest.backend,
                kernel_name=eff_kernel_name,
                dtype=dtype,
                shape_bucket=eff_shape_bucket,
                alignment=eff_alignment,
                has_aux_save_states=eff_aux,
                mixed_step=eff_mixed,
                spec_width=eff_spec_width,
                graph_mode=eff_graph_mode,
            )
            observed_key = manifest.record_observed(spec_obj, observation_source=eff_source)

    if triton_recomp_deltas:
        for jit_kernel, delta in triton_recomp_deltas.items():
            if int(delta) > 0:
                manifest.record_runtime_jit(str(jit_kernel), count=int(delta))

    return observed_key
