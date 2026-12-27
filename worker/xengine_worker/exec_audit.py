# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Zero-sync execution-path auditor for xengine model/kernel/collective entrypoints.

Records actual executed kernel tactics, CUDA Graph bucket hits vs eager fallbacks
(with explicit fallback reasons), and collective algorithms/payload buckets without
introducing any device synchronization or host-to-device transfers on hot paths.

The emitted JSON report is directly consumable by Evolith's
``audit_operator_dispatch`` and ``MultiRegimeLedger`` to automatically surface
"optimization implemented/configured but silently bypassed at runtime" issues.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from xengine_worker.policy_artifact import PolicyLoadResult, RuntimeEnvironmentFingerprint
from xengine_worker.warmup_regime import WarmupCoverageManifest

EXEC_AUDIT_SCHEMA_VERSION = "xengine.exec_audit.v2"
EXEC_AUDIT_MERGED_SCHEMA_VERSION = "xengine.exec_audit.merged.v2"
COMPATIBLE_EXEC_AUDIT_SCHEMAS = frozenset({"xengine.exec_audit.v1", EXEC_AUDIT_SCHEMA_VERSION})

# Lifecycle stages. Only ``serving`` counts as evidence that a policy executed on
# real requests; ``init_registration`` (static route registration), ``warmup``
# and ``graph_capture`` are recorded separately so they can never be mistaken
# for request-path execution. ``unspecified`` marks records from runners that
# have not yet been instrumented with ``set_stage`` and is likewise not serving.
STAGE_INIT_REGISTRATION = "init_registration"
STAGE_WARMUP = "warmup"
STAGE_GRAPH_CAPTURE = "graph_capture"
STAGE_SERVING = "serving"
STAGE_UNSPECIFIED = "unspecified"
AUDIT_STAGES: tuple[str, ...] = (
    STAGE_INIT_REGISTRATION,
    STAGE_WARMUP,
    STAGE_GRAPH_CAPTURE,
    STAGE_SERVING,
    STAGE_UNSPECIFIED,
)


class RankCoverageError(ValueError):
    """Raised when per-rank audit reports do not cover every participating rank."""


def _payload_bucket_label(payload_bytes: int) -> str:
    if payload_bytes <= 0:
        return "0B"
    if payload_bytes <= 16_384:
        return "<=16KB"
    if payload_bytes <= 131_072:
        return "16KB-128KB"
    if payload_bytes <= 1_048_576:
        return "128KB-1MB"
    if payload_bytes <= 16_777_216:
        return "1MB-16MB"
    return ">16MB"


@dataclass
class _RouteRecord:
    op_name: str
    configured_tactic: str
    executed_tactic: str
    phase: str
    is_fallback: bool
    fallback_reason: str
    stage: str = STAGE_UNSPECIFIED
    tuned_compute_units: tuple[int, ...] = ()
    requires_all_to_all_p2p: bool = False
    calls: int = 0
    buckets: set[int] = field(default_factory=set)


@dataclass
class _CollectiveRecord:
    op_name: str
    algo_configured: str
    algo_executed: str
    is_fallback: bool
    fallback_reason: str
    stage: str = STAGE_UNSPECIFIED
    calls: int = 0
    total_bytes: int = 0
    payload_buckets: dict[str, int] = field(default_factory=dict)


@dataclass
class _PolicyResolutionRecord:
    op_name: str
    phase: str
    stage: str
    regime: str
    policy_id: str
    rule_matched: bool
    resolved_backend: str
    default_backend: str
    executed_backend: str
    calls: int = 0


class ExecutionPathAuditor:
    """Lightweight CPU-side recorder for real runtime execution paths.

    Designed for zero-overhead integration into ``launch`` / ``execute`` /
    forward entrypoints: all methods perform pure Python dict/counter updates
    with zero GPU synchronization, zero tensor ``.item()``/``.cpu()`` calls,
    and zero I/O until ``flush_json()`` is explicitly called at shutdown.
    """

    def __init__(
        self,
        *,
        out_path: str = "",
        rank: int = 0,
        world_size: int = 1,
        environment: RuntimeEnvironmentFingerprint | None = None,
        policy_result: PolicyLoadResult | None = None,
    ) -> None:
        self.out_path = out_path.strip()
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.enabled = bool(self.out_path)
        self.environment = environment or RuntimeEnvironmentFingerprint(
            world_size=self.world_size
        )
        self.policy_result = policy_result
        self._captured_buckets: list[int] = []
        self._routes: dict[tuple[str, str, str, str, str, str], _RouteRecord] = {}
        self._collectives: dict[tuple[str, str, str, str, str], _CollectiveRecord] = {}
        self._graph_hits: int = 0
        self._eager_fallbacks: int = 0
        self._graph_hits_by_bucket: dict[int, int] = {}
        self._eager_reasons: dict[str, int] = {}
        self._steps_by_phase: dict[str, int] = {}
        self._stage: str = STAGE_UNSPECIFIED
        self._steps_by_stage: dict[str, int] = {}
        self._policy_resolutions: dict[
            tuple[str, str, str, str, bool, str, str, str], _PolicyResolutionRecord
        ] = {}
        self._warmup_manifest: WarmupCoverageManifest | None = None

    @property
    def stage(self) -> str:
        return self._stage

    def attach_warmup_manifest(self, manifest: WarmupCoverageManifest | None) -> None:
        """Attach a `WarmupCoverageManifest` to export alongside execution audit reports."""
        self._warmup_manifest = manifest

    def set_stage(self, stage: str) -> None:
        """Set the lifecycle stage attributed to subsequent records (pure CPU, no sync)."""
        st = str(stage or "").strip().lower()
        if st not in AUDIT_STAGES:
            raise ValueError(f"unknown exec-audit stage {stage!r}; expected one of {AUDIT_STAGES}")
        self._stage = st

    def set_environment(self, env: RuntimeEnvironmentFingerprint) -> None:
        self.environment = env

    def set_policy_result(self, result: PolicyLoadResult) -> None:
        self.policy_result = result

    def set_captured_buckets(self, buckets: Sequence[int]) -> None:
        self._captured_buckets = sorted({int(b) for b in buckets if int(b) > 0})

    def record_route(
        self,
        op_name: str,
        configured_tactic: str,
        executed_tactic: str,
        *,
        phase: str = "decode",
        bucket: int = 0,
        is_fallback: bool | None = None,
        fallback_reason: str = "",
        tuned_compute_units: Sequence[int] = (),
        requires_all_to_all_p2p: bool = False,
        calls: int = 1,
    ) -> None:
        """Record an operator dispatch route (configured vs actually executed)."""
        if not self.enabled:
            return
        cfg = str(configured_tactic or "default").strip()
        exe = str(executed_tactic or "default").strip()
        ph = str(phase or "decode").strip().lower()
        reason = str(fallback_reason or "").strip()
        inferred_fallback = (
            bool(is_fallback)
            if is_fallback is not None
            else (
                bool(reason)
                or (cfg != "auto" and cfg != exe)
                or exe in ("default", "fallback", "eager_py", "stock")
            )
        )
        key = (op_name, ph, cfg, exe, reason, self._stage)
        rec = self._routes.get(key)
        if rec is None:
            rec = _RouteRecord(
                op_name=op_name,
                configured_tactic=cfg,
                executed_tactic=exe,
                phase=ph,
                is_fallback=inferred_fallback,
                fallback_reason=reason,
                stage=self._stage,
                tuned_compute_units=tuple(int(x) for x in tuned_compute_units),
                requires_all_to_all_p2p=bool(requires_all_to_all_p2p),
            )
            self._routes[key] = rec
        rec.calls += int(calls)
        if bucket > 0:
            rec.buckets.add(int(bucket))

    def record_graph_step(
        self,
        *,
        phase: str,
        num_tokens: int,
        bucket: int,
        used_graph: bool,
        fallback_reason: str = "",
    ) -> None:
        """Record whether a step executed via captured CUDA Graph or fell back to eager."""
        if not self.enabled:
            return
        ph = str(phase or "decode").strip().lower()
        self._steps_by_phase[ph] = self._steps_by_phase.get(ph, 0) + 1
        self._steps_by_stage[self._stage] = self._steps_by_stage.get(self._stage, 0) + 1
        if used_graph:
            self._graph_hits += 1
            self._graph_hits_by_bucket[int(bucket)] = (
                self._graph_hits_by_bucket.get(int(bucket), 0) + 1
            )
        else:
            self._eager_fallbacks += 1
            reason = fallback_reason.strip() or (
                f"eager_{ph}_tokens_{int(num_tokens)}"
            )
            self._eager_reasons[reason] = self._eager_reasons.get(reason, 0) + 1

    def record_collective(
        self,
        op_name: str,
        *,
        algo_configured: str,
        algo_executed: str,
        payload_bytes: int,
        is_fallback: bool | None = None,
        fallback_reason: str = "",
        calls: int = 1,
    ) -> None:
        """Record a collective invocation's configured vs executed algorithm and size bucket."""
        if not self.enabled:
            return
        cfg = str(algo_configured or "auto").strip()
        exe = str(algo_executed or "unknown").strip()
        reason = str(fallback_reason or "").strip()
        inferred_fallback = (
            bool(is_fallback)
            if is_fallback is not None
            else (bool(reason) or (cfg not in ("auto", "") and cfg != exe))
        )
        key = (op_name, cfg, exe, reason, self._stage)
        rec = self._collectives.get(key)
        if rec is None:
            rec = _CollectiveRecord(
                op_name=op_name,
                algo_configured=cfg,
                algo_executed=exe,
                is_fallback=inferred_fallback,
                fallback_reason=reason,
                stage=self._stage,
            )
            self._collectives[key] = rec
        rec.calls += int(calls)
        rec.total_bytes += max(0, int(payload_bytes)) * int(calls)
        b_label = _payload_bucket_label(int(payload_bytes))
        rec.payload_buckets[b_label] = rec.payload_buckets.get(b_label, 0) + int(calls)

    def record_policy_resolution(
        self,
        op_name: str,
        *,
        phase: str,
        regime: str,
        rule_matched: bool,
        resolved_backend: str,
        default_backend: str,
        executed_backend: str,
        calls: int = 1,
    ) -> None:
        """Record one piecewise policy decision and the backend that actually ran.

        ``rule_matched`` must come from ``PolicyLoadResult.match_piecewise_rule`` (a
        validated, applied rule covered this regime). It is forced to ``False`` when
        no applied policy is loaded, so a baseline-only run can never report a match.
        Evidence consumers must additionally require ``resolved != default`` and
        ``executed == resolved`` before counting a record as policy-specific
        execution: a rule that restates the incumbent backend is indistinguishable
        from a fallback on the request path.
        """
        if not self.enabled:
            return
        ph = str(phase or "").strip().lower()
        policy_applied = bool(self.policy_result is not None and self.policy_result.applied)
        policy_id = (
            str(self.policy_result.policy_id or "legacy")
            if self.policy_result is not None
            else ""
        )
        resolved = str(resolved_backend or "").strip()
        default = str(default_backend or "").strip()
        executed = str(executed_backend or "").strip()
        matched = bool(policy_applied and rule_matched and resolved)
        key = (
            op_name,
            ph,
            self._stage,
            str(regime),
            matched,
            resolved,
            default,
            executed,
        )
        rec = self._policy_resolutions.get(key)
        if rec is None:
            rec = _PolicyResolutionRecord(
                op_name=op_name,
                phase=ph,
                stage=self._stage,
                regime=str(regime),
                policy_id=policy_id,
                rule_matched=matched,
                resolved_backend=resolved,
                default_backend=default,
                executed_backend=executed,
            )
            self._policy_resolutions[key] = rec
        rec.calls += int(calls)

    def build_report(self) -> dict[str, Any]:
        """Build a structured JSON-serializable execution-path audit report."""
        routes_out: list[dict[str, Any]] = []
        bypassed_out: list[dict[str, Any]] = []
        dispatch_obs: list[dict[str, Any]] = []

        for rec in sorted(
            self._routes.values(),
            key=lambda r: (r.op_name, r.phase, r.executed_tactic, r.fallback_reason),
        ):
            entry = {
                "op_name": rec.op_name,
                "phase": rec.phase,
                "stage": rec.stage,
                "configured_tactic": rec.configured_tactic,
                "executed_tactic": rec.executed_tactic,
                "is_fallback": rec.is_fallback,
                "fallback_reason": rec.fallback_reason,
                "calls": rec.calls,
                "buckets": sorted(rec.buckets),
            }
            routes_out.append(entry)
            if rec.is_fallback or (
                rec.configured_tactic not in ("auto", "")
                and rec.configured_tactic != rec.executed_tactic
            ):
                bypassed_out.append(entry)
            dispatch_obs.append(
                {
                    "op_name": rec.op_name,
                    "selected_tactic": rec.executed_tactic,
                    "configured_tactic": rec.configured_tactic,
                    "is_fallback_route": rec.is_fallback,
                    "fallback_reason": rec.fallback_reason,
                    "tuned_compute_units": list(rec.tuned_compute_units),
                    "requires_all_to_all_p2p": rec.requires_all_to_all_p2p,
                    "calls": rec.calls,
                    "phase": rec.phase,
                    "stage": rec.stage,
                }
            )

        collectives_out: list[dict[str, Any]] = []
        collective_fallbacks: list[dict[str, Any]] = []
        for crec in sorted(
            self._collectives.values(),
            key=lambda c: (c.op_name, c.algo_executed, c.fallback_reason),
        ):
            centry = {
                "op_name": crec.op_name,
                "stage": crec.stage,
                "algo_configured": crec.algo_configured,
                "algo_executed": crec.algo_executed,
                "is_fallback": crec.is_fallback,
                "fallback_reason": crec.fallback_reason,
                "calls": crec.calls,
                "total_bytes": crec.total_bytes,
                "payload_buckets": dict(sorted(crec.payload_buckets.items())),
            }
            collectives_out.append(centry)
            if crec.is_fallback:
                collective_fallbacks.append(centry)
            dispatch_obs.append(
                {
                    "op_name": f"collective.{crec.op_name}",
                    "selected_tactic": crec.algo_executed,
                    "configured_tactic": crec.algo_configured,
                    "is_fallback_route": crec.is_fallback,
                    "fallback_reason": crec.fallback_reason,
                    "calls": crec.calls,
                    "stage": crec.stage,
                }
            )

        total_steps = self._graph_hits + self._eager_fallbacks
        graph_hit_rate = (
            round(self._graph_hits / total_steps, 6) if total_steps > 0 else 1.0
        )

        report: dict[str, Any] = {
            "schema_version": EXEC_AUDIT_SCHEMA_VERSION,
            "rank": self.rank,
            "world_size": self.world_size,
            "environment": self.environment.to_dict(),
            "policy_audit": (
                self.policy_result.to_audit_dict()
                if self.policy_result is not None
                else None
            ),
            "graph_audit": {
                "captured_buckets": list(self._captured_buckets),
                "total_steps": total_steps,
                "graph_hits": self._graph_hits,
                "eager_fallbacks": self._eager_fallbacks,
                "graph_hit_rate": graph_hit_rate,
                "graph_hits_by_bucket": {
                    str(k): v for k, v in sorted(self._graph_hits_by_bucket.items())
                },
                "eager_fallback_reasons": dict(sorted(self._eager_reasons.items())),
                "steps_by_phase": dict(sorted(self._steps_by_phase.items())),
                "steps_by_stage": dict(sorted(self._steps_by_stage.items())),
            },
            "kernel_routes": routes_out,
            "collective_routes": collectives_out,
            "bypassed_optimizations": bypassed_out + collective_fallbacks,
            "dispatch_observations": dispatch_obs,
            "policy_resolutions": [
                {
                    "op_name": p.op_name,
                    "phase": p.phase,
                    "stage": p.stage,
                    "regime": p.regime,
                    "policy_id": p.policy_id,
                    "rule_matched": p.rule_matched,
                    "resolved_backend": p.resolved_backend,
                    "default_backend": p.default_backend,
                    "executed_backend": p.executed_backend,
                    "calls": p.calls,
                }
                for p in sorted(
                    self._policy_resolutions.values(),
                    key=lambda p: (p.op_name, p.phase, p.stage, p.regime, p.executed_backend),
                )
            ],
        }
        if self._warmup_manifest is not None:
            report["warmup_coverage"] = self._warmup_manifest.to_dict()
        return report

    def flush_json(self, path_override: str | Path | None = None) -> Path | None:
        """Write rank-scoped JSON execution audit report to disk."""
        base = str(path_override).strip() if path_override is not None else self.out_path
        if not base:
            return None
        target = Path(f"{base}.rank{self.rank}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.build_report(), indent=2) + "\n",
            encoding="utf-8",
        )
        return target


def _seq_bucket(seq_len: int) -> int:
    b = 1024
    while b < seq_len:
        b *= 2
    return b


def make_piecewise_policy_hook(
    policy_result: PolicyLoadResult | None,
    auditor: ExecutionPathAuditor,
):
    """Build a CPU-only dispatch hook: resolve a piecewise rule, audit it, return the backend.

    The returned callable has signature
    ``hook(op_name, phase, batch_tokens, seq_len, default_backend, supported) -> executed``.
    A resolved backend outside ``supported`` is never executed: the hook returns
    ``default_backend`` and records ``executed != resolved`` so admission sees the
    bypass instead of a silent fallback.
    """

    def hook(
        op_name: str,
        phase: str,
        batch_tokens: int,
        seq_len: int,
        default_backend: str,
        supported: Sequence[str],
    ) -> str:
        rule = (
            policy_result.match_piecewise_rule(
                op_name=op_name, phase=phase, batch_tokens=batch_tokens, seq_len=seq_len
            )
            if policy_result is not None
            else None
        )
        resolved = rule.selected_backend if rule is not None else default_backend
        executed = resolved if resolved in supported else default_backend
        if auditor.enabled:
            regime = (
                f"rule:seq~{rule.seq_len}:tok[{rule.min_batch_tokens},{rule.max_batch_tokens}]"
                if rule is not None
                else f"norule:seq<={_seq_bucket(seq_len)}"
            )
            auditor.record_policy_resolution(
                op_name,
                phase=phase,
                regime=regime,
                rule_matched=rule is not None,
                resolved_backend=resolved,
                default_backend=default_backend,
                executed_backend=executed,
            )
        return executed

    return hook


def _sum_int_maps(maps: Sequence[Mapping[str, Any] | None]) -> dict[str, int]:
    out: dict[str, int] = {}
    for m in maps:
        for k, v in (m or {}).items():
            out[str(k)] = out.get(str(k), 0) + int(v)
    return dict(sorted(out.items()))


def _policy_identity(audit: Mapping[str, Any] | None) -> tuple[Any, ...]:
    if not isinstance(audit, Mapping):
        return (None,)
    return (
        audit.get("policy_id"),
        audit.get("schema_version"),
        bool(audit.get("applied")),
        audit.get("fallback_reason") or "",
        int(audit.get("piecewise_rule_count") or 0),
    )


def _merge_keyed(
    reports: Sequence[Mapping[str, Any]],
    ranks: Sequence[int],
    field_name: str,
    key_fields: Sequence[str],
    sum_fields: Sequence[str] = ("calls",),
) -> list[dict[str, Any]]:
    """Merge list-of-dict report sections across ranks, keeping per-rank call counts."""
    merged: dict[tuple[str, ...], dict[str, Any]] = {}
    for rank, report in zip(ranks, reports, strict=True):
        for item in report.get(field_name) or ():
            if not isinstance(item, Mapping):
                continue
            key = tuple(str(item.get(k, "")) for k in key_fields)
            cur = merged.get(key)
            if cur is None:
                cur = dict(item)
                for f in sum_fields:
                    cur[f] = 0
                cur["ranks"] = []
                cur["calls_by_rank"] = {}
                merged[key] = cur
            for f in sum_fields:
                cur[f] = int(cur.get(f, 0)) + int(item.get(f, 0) or 0)
            if rank not in cur["ranks"]:
                cur["ranks"].append(rank)
            by_rank = cur["calls_by_rank"]
            by_rank[str(rank)] = by_rank.get(str(rank), 0) + int(item.get("calls", 0) or 0)
    out = []
    for key in sorted(merged):
        entry = merged[key]
        entry["ranks"] = sorted(entry["ranks"])
        entry["calls_by_rank"] = dict(sorted(entry["calls_by_rank"].items(), key=lambda kv: int(kv[0])))
        out.append(entry)
    return out


def merge_rank_audit_reports(
    reports: Sequence[Mapping[str, Any]],
    *,
    expected_world_size: int | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Merge per-rank execution audit reports into a cluster-level summary.

    Every rank's evidence is retained: dispatch observations, kernel/collective
    routes and policy resolutions are merged across ranks with per-rank call
    counts, policy audits are kept per rank, and cross-rank divergence (an op
    executing different tactics on different ranks, or ranks disagreeing on the
    loaded policy) is surfaced explicitly.

    Rank coverage is a hard invariant: the merged ranks must be exactly
    ``{0, ..., world_size - 1}`` with no duplicates and a consistent
    ``world_size`` across reports. Violations raise ``RankCoverageError`` unless
    ``allow_partial=True``, in which case the result carries
    ``rank_coverage_complete=False`` and ``missing_ranks`` so downstream
    admission must classify it as unverified.
    """
    if not reports:
        raise RankCoverageError("merge_rank_audit_reports requires at least one rank report")

    problems: list[str] = []
    schemas = {str(r.get("schema_version", "")) for r in reports}
    unknown = sorted(s for s in schemas if s not in COMPATIBLE_EXEC_AUDIT_SCHEMAS)
    if unknown:
        raise ValueError(f"unsupported exec-audit schema(s): {unknown}")

    world_sizes = {int(r.get("world_size", 0) or 0) for r in reports}
    if len(world_sizes) != 1:
        problems.append(f"inconsistent world_size across reports: {sorted(world_sizes)}")
    reported_ws = max(world_sizes)
    world_size = int(expected_world_size) if expected_world_size is not None else reported_ws
    if expected_world_size is not None and reported_ws != world_size:
        problems.append(
            f"reports declare world_size={reported_ws} but expected_world_size={world_size}"
        )
    if world_size <= 0:
        problems.append("world_size missing or non-positive")

    ranks: list[int] = []
    for idx, r in enumerate(reports):
        if "rank" not in r:
            problems.append(f"report #{idx} has no rank field")
        ranks.append(int(r.get("rank", -1)))
    dup = sorted({x for x in ranks if ranks.count(x) > 1})
    if dup:
        problems.append(f"duplicate rank reports: {dup}")
    expected_ranks = set(range(max(world_size, 0)))
    missing = sorted(expected_ranks - set(ranks))
    unexpected = sorted(set(ranks) - expected_ranks)
    if missing:
        problems.append(f"missing rank reports: {missing}")
    if unexpected:
        problems.append(f"out-of-range rank reports: {unexpected}")

    complete = not problems
    if not complete and not allow_partial:
        raise RankCoverageError("; ".join(problems))

    order = sorted(range(len(reports)), key=lambda i: ranks[i])
    reports = [reports[i] for i in order]
    ranks = [ranks[i] for i in order]
    first = reports[0]

    graph_maps = [r.get("graph_audit") or {} for r in reports]
    total_steps = sum(int(g.get("total_steps", 0)) for g in graph_maps)
    total_hits = sum(int(g.get("graph_hits", 0)) for g in graph_maps)
    total_eager = sum(int(g.get("eager_fallbacks", 0)) for g in graph_maps)
    bucket_sets = {tuple(int(b) for b in g.get("captured_buckets") or ()) for g in graph_maps}
    if len(bucket_sets) > 1:
        problems.append("captured_buckets differ across ranks")

    bypassed_dedup: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for rank, r in zip(ranks, reports, strict=True):
        for item in r.get("bypassed_optimizations") or ():
            key = (
                str(item.get("op_name", "")),
                str(item.get("configured_tactic", item.get("algo_configured", ""))),
                str(item.get("executed_tactic", item.get("algo_executed", ""))),
                str(item.get("fallback_reason", "")),
                str(item.get("stage", "")),
            )
            cur = bypassed_dedup.get(key)
            if cur is None:
                cur = dict(item)
                cur["calls"] = 0
                cur["ranks"] = []
                bypassed_dedup[key] = cur
            cur["calls"] = int(cur.get("calls", 0)) + int(item.get("calls", 0))
            if rank not in cur["ranks"]:
                cur["ranks"].append(rank)

    dispatch = _merge_keyed(
        reports,
        ranks,
        "dispatch_observations",
        ("op_name", "phase", "stage", "configured_tactic", "selected_tactic", "fallback_reason"),
    )
    executed_by_op_rank: dict[tuple[str, str, str], dict[int, set[str]]] = {}
    for entry in dispatch:
        k = (str(entry.get("op_name", "")), str(entry.get("phase", "")), str(entry.get("stage", "")))
        per_rank = executed_by_op_rank.setdefault(k, {})
        for rk in entry["ranks"]:
            per_rank.setdefault(rk, set()).add(str(entry.get("selected_tactic", "")))
    divergence: list[dict[str, Any]] = []
    for (op, ph, st), per_rank in sorted(executed_by_op_rank.items()):
        tactic_sets = {frozenset(v) for v in per_rank.values()}
        absent = sorted(set(ranks) - set(per_rank))
        if len(tactic_sets) > 1 or absent:
            divergence.append(
                {
                    "op_name": op,
                    "phase": ph,
                    "stage": st,
                    "executed_by_rank": {str(rk): sorted(v) for rk, v in sorted(per_rank.items())},
                    "ranks_without_observation": absent,
                }
            )

    policy_by_rank = {str(rk): r.get("policy_audit") for rk, r in zip(ranks, reports, strict=True)}
    policy_ids = {_policy_identity(a) for a in policy_by_rank.values()}
    policy_consistent = len(policy_ids) == 1
    merged_policy: dict[str, Any] | None
    first_policy = first.get("policy_audit")
    if isinstance(first_policy, Mapping):
        merged_policy = dict(first_policy)
        merged_policy["applied"] = bool(policy_consistent) and all(
            isinstance(a, Mapping) and bool(a.get("applied")) for a in policy_by_rank.values()
        )
        if not policy_consistent:
            merged_policy["fallback_reason"] = (
                (merged_policy.get("fallback_reason") or "") + "; policy_audit differs across ranks"
            ).lstrip("; ")
    else:
        merged_policy = None
        if any(isinstance(a, Mapping) for a in policy_by_rank.values()):
            policy_consistent = False

    return {
        "schema_version": EXEC_AUDIT_MERGED_SCHEMA_VERSION,
        "source_schema_versions": sorted(schemas),
        "world_size": world_size,
        "ranks_merged": ranks,
        "rank_coverage_complete": complete,
        "missing_ranks": missing,
        "merge_problems": problems,
        "environment": first.get("environment"),
        "policy_audit": merged_policy,
        "policy_audit_consistent": policy_consistent,
        "policy_audit_by_rank": policy_by_rank,
        "graph_audit": {
            "captured_buckets": list(first.get("graph_audit", {}).get("captured_buckets", [])),
            "total_steps": total_steps,
            "graph_hits": total_hits,
            "eager_fallbacks": total_eager,
            "graph_hit_rate": round(total_hits / total_steps, 6) if total_steps > 0 else 1.0,
            "eager_fallback_reasons": _sum_int_maps(
                [g.get("eager_fallback_reasons") for g in graph_maps]
            ),
            "graph_hits_by_bucket": _sum_int_maps([g.get("graph_hits_by_bucket") for g in graph_maps]),
            "steps_by_phase": _sum_int_maps([g.get("steps_by_phase") for g in graph_maps]),
            "steps_by_stage": _sum_int_maps([g.get("steps_by_stage") for g in graph_maps]),
            "total_steps_by_rank": {
                str(rk): int(g.get("total_steps", 0)) for rk, g in zip(ranks, graph_maps, strict=True)
            },
        },
        "kernel_routes": _merge_keyed(
            reports,
            ranks,
            "kernel_routes",
            ("op_name", "phase", "stage", "configured_tactic", "executed_tactic", "fallback_reason"),
        ),
        "collective_routes": _merge_keyed(
            reports,
            ranks,
            "collective_routes",
            ("op_name", "stage", "algo_configured", "algo_executed", "fallback_reason"),
            sum_fields=("calls", "total_bytes"),
        ),
        "bypassed_optimizations": [
            {**v, "ranks": sorted(v["ranks"])} for _, v in sorted(bypassed_dedup.items())
        ],
        "dispatch_observations": dispatch,
        "dispatch_divergence": divergence,
        "policy_resolutions": _merge_keyed(
            reports,
            ranks,
            "policy_resolutions",
            (
                "op_name",
                "phase",
                "stage",
                "regime",
                "policy_id",
                "rule_matched",
                "resolved_backend",
                "default_backend",
                "executed_backend",
            ),
        ),
    }


def load_and_merge_rank_audit_reports(
    base_path: str | Path,
    *,
    expected_world_size: int,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Load ``<base>.rank{r}.json`` for every expected rank and merge them.

    A missing or unreadable rank file is treated as a missing participating rank.
    """
    base = str(base_path)
    reports: list[Mapping[str, Any]] = []
    for rank in range(int(expected_world_size)):
        path = Path(f"{base}.rank{rank}.json")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, Mapping):
            reports.append(payload)
    if not reports:
        raise RankCoverageError(f"no readable rank audit reports under {base}.rank*.json")
    return merge_rank_audit_reports(
        reports, expected_world_size=expected_world_size, allow_partial=allow_partial
    )
