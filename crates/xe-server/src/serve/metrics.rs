// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use std::fmt::Write as _;

use super::*;

fn append_histogram<const N: usize>(
    out: &mut String,
    name: &str,
    help: &str,
    bounds: &[f64; N],
    buckets: &[AtomicU64; N],
    count: u64,
    sum_secs: f64,
) {
    let _ = writeln!(out, "# HELP {name} {help}\n# TYPE {name} histogram");
    for (bound, counter) in bounds.iter().zip(buckets) {
        let cumulative = counter.load(Ordering::Relaxed);
        let _ = writeln!(out, "{name}_bucket{{le=\"{bound}\"}} {cumulative}");
    }
    let _ = writeln!(out, "{name}_bucket{{le=\"+Inf\"}} {count}");
    let _ = writeln!(out, "{name}_sum {sum_secs:.6}");
    let _ = writeln!(out, "{name}_count {count}");
}

fn append_prefix_cache_counters(out: &mut String, queries: u64, hits: u64, evictions: u64) {
    let _ = writeln!(
        out,
        "# HELP xengine:prefix_cache_queries_total Prompt tokens queried against Automatic Prefix Caching (APC)\n# TYPE xengine:prefix_cache_queries_total counter\nxengine:prefix_cache_queries_total {queries}"
    );
    let _ = writeln!(
        out,
        "# HELP xengine:prefix_cache_hits_total Prompt tokens served from Automatic Prefix Caching (APC)\n# TYPE xengine:prefix_cache_hits_total counter\nxengine:prefix_cache_hits_total {hits}"
    );
    let _ = writeln!(
        out,
        "# HELP xengine:prefix_cache_evictions_total Cached KV pages evicted from Automatic Prefix Caching (APC)\n# TYPE xengine:prefix_cache_evictions_total counter\nxengine:prefix_cache_evictions_total {evictions}"
    );
}

fn append_spec_decode_metrics(out: &mut String, metrics: &OnlineMetrics) {
    let drafts = metrics.spec_decode_num_drafts.load(Ordering::Relaxed);
    let draft_tokens = metrics.spec_decode_num_draft_tokens.load(Ordering::Relaxed);
    let accepted = metrics
        .spec_decode_num_accepted_tokens
        .load(Ordering::Relaxed);
    let _ = writeln!(
        out,
        "# HELP xengine:spec_decode_num_drafts_total Speculative verification steps\n# TYPE xengine:spec_decode_num_drafts_total counter\nxengine:spec_decode_num_drafts_total {drafts}"
    );
    let _ = writeln!(
        out,
        "# HELP xengine:spec_decode_num_draft_tokens_total Proposed draft tokens\n# TYPE xengine:spec_decode_num_draft_tokens_total counter\nxengine:spec_decode_num_draft_tokens_total {draft_tokens}"
    );
    let _ = writeln!(
        out,
        "# HELP xengine:spec_decode_num_accepted_tokens_total Accepted draft tokens excluding bonus tokens\n# TYPE xengine:spec_decode_num_accepted_tokens_total counter\nxengine:spec_decode_num_accepted_tokens_total {accepted}"
    );
    if drafts > 0 {
        let mean_acceptance = 1.0 + accepted as f64 / drafts as f64;
        let _ = writeln!(
            out,
            "# HELP xengine:spec_decode_mean_acceptance_length Mean accepted tokens per verification step\n# TYPE xengine:spec_decode_mean_acceptance_length gauge\nxengine:spec_decode_mean_acceptance_length {mean_acceptance}"
        );
    }
    out.push_str("# HELP xengine:spec_proposed_by_position_total Speculative draft tokens proposed at each 1-indexed draft position\n# TYPE xengine:spec_proposed_by_position_total counter\n");
    for pos in 0..xe_scheduler::MAX_SPEC_POSITION_DEPTH {
        let val = metrics.spec_proposed_by_position[pos].load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "xengine:spec_proposed_by_position_total{{position=\"{}\"}} {val}",
            pos + 1
        );
    }
    out.push_str("# HELP xengine:spec_accepted_by_position_total Speculative draft tokens accepted at each 1-indexed draft position\n# TYPE xengine:spec_accepted_by_position_total counter\n");
    for pos in 0..xe_scheduler::MAX_SPEC_POSITION_DEPTH {
        let val = metrics.spec_accepted_by_position[pos].load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "xengine:spec_accepted_by_position_total{{position=\"{}\"}} {val}",
            pos + 1
        );
    }
}

fn append_engine_activity_metrics(out: &mut String, snap: xe_scheduler::EngineActivitySnapshot) {
    let _ = writeln!(
        out,
        "# HELP xengine:engine_idle 1 when the serving engine is idle, 0 when executing or draining\n# TYPE xengine:engine_idle gauge\nxengine:engine_idle {}",
        u8::from(snap.is_idle)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:engine_idle_seconds_total Cumulative seconds spent in the idle state\n# TYPE xengine:engine_idle_seconds_total counter\nxengine:engine_idle_seconds_total {:.6}",
        snap.idle_seconds_total
    );
    let _ = writeln!(
        out,
        "# HELP xengine:engine_busy_seconds_total Cumulative non-idle seconds spent executing or draining (subtract engine_draining_seconds_total for active execution)\n# TYPE xengine:engine_busy_seconds_total counter\nxengine:engine_busy_seconds_total {:.6}",
        snap.busy_seconds_total
    );
    let _ = writeln!(
        out,
        "# HELP xengine:engine_draining_seconds_total Cumulative seconds spent in the draining state (subset of engine_busy_seconds_total)\n# TYPE xengine:engine_draining_seconds_total counter\nxengine:engine_draining_seconds_total {:.6}",
        snap.draining_seconds_total
    );
    let _ = writeln!(
        out,
        "# HELP xengine:engine_idle_transitions_total Number of transitions between idle and non-idle states\n# TYPE xengine:engine_idle_transitions_total counter\nxengine:engine_idle_transitions_total {}",
        snap.idle_transitions_total
    );
    let _ = writeln!(
        out,
        "# HELP xengine:last_completed_step_timestamp_seconds Unix epoch timestamp of the most recently completed GPU step\n# TYPE xengine:last_completed_step_timestamp_seconds gauge\nxengine:last_completed_step_timestamp_seconds {:.6}",
        snap.last_completed_step_timestamp_seconds
    );
}

fn escape_prom_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

fn append_render_fingerprint_info(out: &mut String, fingerprint: &str) {
    let escaped = escape_prom_label(fingerprint);
    let _ = writeln!(
        out,
        "# HELP xengine:render_fingerprint_info Deterministic cross-language render fingerprint (rf1)\n# TYPE xengine:render_fingerprint_info gauge\nxengine:render_fingerprint_info{{fingerprint=\"{escaped}\"}} 1"
    );
}

pub(super) fn render_metrics(state: &AppState) -> String {
    let mut out = String::with_capacity(4096);
    let Some(metrics) = state.metrics() else {
        out.push_str(
            "# HELP xengine:num_requests_waiting Requests accepted by HTTP and waiting for a slot lease\n# TYPE xengine:num_requests_waiting gauge\nxengine:num_requests_waiting 0\n",
        );
        out.push_str(
            "# HELP xengine:num_requests_running Active sequences holding a slot lease (prefill + decode)\n# TYPE xengine:num_requests_running gauge\nxengine:num_requests_running 0\n",
        );
        out.push_str(
            "# HELP xengine:kv_cache_usage_perc Physical KV page occupancy in [0,1]\n# TYPE xengine:kv_cache_usage_perc gauge\nxengine:kv_cache_usage_perc 0\n",
        );
        out.push_str(
            "# HELP xengine:num_preemptions_total Sequence preemptions\n# TYPE xengine:num_preemptions_total counter\nxengine:num_preemptions_total 0\n",
        );
        if state.enable_prefix_caching {
            append_prefix_cache_counters(&mut out, 0, 0, 0);
        }
        if state.speculative_enabled {
            append_spec_decode_metrics(&mut out, &OnlineMetrics::default());
        }
        out.push_str(
            "# HELP xengine:triton_recompilations_total Runtime Triton JIT recompilations\n# TYPE xengine:triton_recompilations_total gauge\nxengine:triton_recompilations_total 0\n",
        );
        append_engine_activity_metrics(
            &mut out,
            xe_scheduler::EngineActivitySnapshot {
                is_idle: true,
                ..Default::default()
            },
        );
        append_render_fingerprint_info(&mut out, &state.render_fingerprint());
        return out;
    };

    let gauges = [
        (
            "xengine:num_requests_waiting",
            metrics.waiting.load(Ordering::Relaxed) as f64,
            "Requests accepted by HTTP and waiting for a slot lease",
        ),
        (
            "xengine:num_requests_running",
            metrics.running.load(Ordering::Relaxed) as f64,
            "Active sequences holding a slot lease (prefill + decode)",
        ),
        (
            "xengine:kv_cache_usage_perc",
            metrics.kv_cache_usage(),
            "Physical KV page occupancy in [0,1]",
        ),
    ];
    for (name, value, help) in gauges {
        let _ = writeln!(
            out,
            "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}"
        );
    }
    let _ = writeln!(
        out,
        "# HELP xengine:num_preemptions_total Sequence preemptions\n# TYPE xengine:num_preemptions_total counter\nxengine:num_preemptions_total {}",
        metrics.preemptions.load(Ordering::Relaxed)
    );
    let ledger_states = [
        ("free", metrics.kv_ledger_free.load(Ordering::Relaxed)),
        ("private", metrics.kv_ledger_private.load(Ordering::Relaxed)),
        ("shared", metrics.kv_ledger_shared.load(Ordering::Relaxed)),
        (
            "draining",
            metrics.kv_ledger_draining.load(Ordering::Relaxed),
        ),
        (
            "quarantined",
            metrics.kv_ledger_quarantined.load(Ordering::Relaxed),
        ),
    ];
    out.push_str("# HELP xengine:kv_ledger_pages VS-1 XeLedger physical KV page counts by state\n# TYPE xengine:kv_ledger_pages gauge\n");
    for (st, value) in ledger_states {
        let _ = writeln!(out, "xengine:kv_ledger_pages{{state=\"{st}\"}} {value}");
    }
    if state.enable_prefix_caching {
        append_prefix_cache_counters(
            &mut out,
            metrics.prefix_cache_queries.load(Ordering::Relaxed),
            metrics.prefix_cache_hits.load(Ordering::Relaxed),
            metrics.prefix_cache_evictions.load(Ordering::Relaxed),
        );
        let ckpt_cap = metrics
            .apc_recurrent_checkpoints_capacity
            .load(Ordering::Relaxed);
        if ckpt_cap > 0 {
            let ckpt_used = metrics
                .apc_recurrent_checkpoints_used
                .load(Ordering::Relaxed);
            let ckpt_reclaims = metrics
                .apc_recurrent_internal_reclaims
                .load(Ordering::Relaxed);
            let _ = writeln!(
                out,
                "# HELP xengine:apc_recurrent_checkpoints_used Live recurrent checkpoint slots currently allocated for hybrid APC\n# TYPE xengine:apc_recurrent_checkpoints_used gauge\nxengine:apc_recurrent_checkpoints_used {ckpt_used}"
            );
            let _ = writeln!(
                out,
                "# HELP xengine:apc_recurrent_checkpoints_capacity Total recurrent checkpoint slot capacity for hybrid APC\n# TYPE xengine:apc_recurrent_checkpoints_capacity gauge\nxengine:apc_recurrent_checkpoints_capacity {ckpt_cap}"
            );
            let _ = writeln!(
                out,
                "# HELP xengine:apc_recurrent_internal_reclaims_total Non-branching internal recurrent checkpoints reclaimed to protect active agent tails\n# TYPE xengine:apc_recurrent_internal_reclaims_total counter\nxengine:apc_recurrent_internal_reclaims_total {ckpt_reclaims}"
            );
        }
        let ev_unhit = metrics.apc_evicted_unhit_leaves.load(Ordering::Relaxed);
        let ev_reused = metrics.apc_evicted_reused_leaves.load(Ordering::Relaxed);
        let ev_soft = metrics.apc_evicted_soft_pinned.load(Ordering::Relaxed);
        let _ = writeln!(
            out,
            "# HELP xengine:apc_evicted_unhit_leaves_total APC prefix leaves evicted before ever receiving a reuse hit (hit_count == 0; covers both unhit active tails and one-shot requests)\n# TYPE xengine:apc_evicted_unhit_leaves_total counter\nxengine:apc_evicted_unhit_leaves_total {ev_unhit}"
        );
        let _ = writeln!(
            out,
            "# HELP xengine:apc_evicted_reused_leaves_total APC prefix leaves evicted after receiving at least one reuse hit (hit_count > 0)\n# TYPE xengine:apc_evicted_reused_leaves_total counter\nxengine:apc_evicted_reused_leaves_total {ev_reused}"
        );
        let _ = writeln!(
            out,
            "# HELP xengine:apc_evicted_soft_pinned_total APC prefix leaves evicted while marked soft-pinned\n# TYPE xengine:apc_evicted_soft_pinned_total counter\nxengine:apc_evicted_soft_pinned_total {ev_soft}"
        );
    }
    let l2_put = metrics.shared_l2_put_blocks.load(Ordering::Relaxed);
    let l2_probes = metrics.shared_l2_pull_probes.load(Ordering::Relaxed);
    let l2_hits_blocks = metrics.shared_l2_pull_hits_blocks.load(Ordering::Relaxed);
    let l2_hits_tokens = metrics.shared_l2_pull_hits_tokens.load(Ordering::Relaxed);
    let l2_misses = metrics.shared_l2_pull_misses.load(Ordering::Relaxed);
    if l2_put > 0 || l2_probes > 0 {
        let _ = writeln!(
            out,
            "# HELP xengine:shared_l2_put_blocks_total Prefix KV blocks published to cross-node Shared L2\n# TYPE xengine:shared_l2_put_blocks_total counter\nxengine:shared_l2_put_blocks_total {l2_put}"
        );
        let _ = writeln!(
            out,
            "# HELP xengine:shared_l2_pull_probes_total Cross-node Shared L2 remote pull probes\n# TYPE xengine:shared_l2_pull_probes_total counter\nxengine:shared_l2_pull_probes_total {l2_probes}"
        );
        let _ = writeln!(
            out,
            "# HELP xengine:shared_l2_pull_hits_blocks_total Prefix KV blocks pulled from cross-node Shared L2\n# TYPE xengine:shared_l2_pull_hits_blocks_total counter\nxengine:shared_l2_pull_hits_blocks_total {l2_hits_blocks}"
        );
        let _ = writeln!(
            out,
            "# HELP xengine:shared_l2_pull_hits_tokens_total Prompt tokens restored from cross-node Shared L2\n# TYPE xengine:shared_l2_pull_hits_tokens_total counter\nxengine:shared_l2_pull_hits_tokens_total {l2_hits_tokens}"
        );
        let _ = writeln!(
            out,
            "# HELP xengine:shared_l2_pull_misses_total Cross-node Shared L2 pull probes that missed\n# TYPE xengine:shared_l2_pull_misses_total counter\nxengine:shared_l2_pull_misses_total {l2_misses}"
        );
    }
    if state.speculative_enabled {
        append_spec_decode_metrics(&mut out, &metrics);
    }
    let outcomes = [
        ("finished", metrics.finished.load(Ordering::Relaxed)),
        ("cancelled", metrics.cancelled.load(Ordering::Relaxed)),
        (
            "rejected_overloaded",
            metrics.rejected_overloaded.load(Ordering::Relaxed),
        ),
        ("failed", metrics.failed.load(Ordering::Relaxed)),
    ];
    out.push_str("# HELP xengine:request_outcomes_total Request terminal outcomes\n# TYPE xengine:request_outcomes_total counter\n");
    for (outcome, value) in outcomes {
        let _ = writeln!(
            out,
            "xengine:request_outcomes_total{{outcome=\"{outcome}\"}} {value}"
        );
    }

    let ttft_count = metrics.ttft_count.load(Ordering::Relaxed);
    let ttft_sum = metrics.ttft_micros.load(Ordering::Relaxed) as f64 / 1e6;
    append_histogram(
        &mut out,
        "xengine:time_to_first_token_seconds",
        "Time to first token in seconds",
        &TTFT_BUCKET_BOUNDS_SECS,
        &metrics.ttft_buckets,
        ttft_count,
        ttft_sum,
    );

    let tpot_count = metrics.tpot_count.load(Ordering::Relaxed);
    let tpot_sum = metrics.tpot_micros.load(Ordering::Relaxed) as f64 / 1e6;
    append_histogram(
        &mut out,
        "xengine:time_per_output_token_seconds",
        "Inter-token latency in seconds",
        &TPOT_BUCKET_BOUNDS_SECS,
        &metrics.tpot_buckets,
        tpot_count,
        tpot_sum,
    );

    let _ = writeln!(
        out,
        "# HELP xengine:triton_recompilations_total Runtime Triton JIT recompilations\n# TYPE xengine:triton_recompilations_total gauge\nxengine:triton_recompilations_total {}",
        metrics.triton_recompilations.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:kv_events_dropped_total ZMQ KV cache events dropped due to full non-blocking queue\n# TYPE xengine:kv_events_dropped_total counter\nxengine:kv_events_dropped_total {}",
        state.kv_events_dropped.load(Ordering::Relaxed)
    );
    let ret_summary = state
        .retention
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .summary();
    let _ = writeln!(
        out,
        "# HELP xengine:kv_retention_active_branches Active agent branches tracked for Belady R-weighted KV retention\n# TYPE xengine:kv_retention_active_branches gauge\nxengine:kv_retention_active_branches {}",
        ret_summary.active_branches
    );
    let _ = writeln!(
        out,
        "# HELP xengine:kv_retention_tracked_blocks KV prefix blocks with active branch reference counts (R > 0)\n# TYPE xengine:kv_retention_tracked_blocks gauge\nxengine:kv_retention_tracked_blocks {}",
        ret_summary.tracked_hashes
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_prefill_uncached_tokens_total Cumulative uncached prefill tokens executed across GPU steps\n# TYPE xengine:step_prefill_uncached_tokens_total counter\nxengine:step_prefill_uncached_tokens_total {}",
        metrics.step_prefill_uncached_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_prefill_cached_tokens_total Cumulative cached prefix tokens observed across prefill steps\n# TYPE xengine:step_prefill_cached_tokens_total counter\nxengine:step_prefill_cached_tokens_total {}",
        metrics.step_prefill_cached_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_prefill_restored_tokens_total Cumulative L2/Shared-L2 restored prefix tokens observed across prefill steps\n# TYPE xengine:step_prefill_restored_tokens_total counter\nxengine:step_prefill_restored_tokens_total {}",
        metrics.step_prefill_restored_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_decode_tokens_total Cumulative decode tokens executed across GPU steps\n# TYPE xengine:step_decode_tokens_total counter\nxengine:step_decode_tokens_total {}",
        metrics.step_decode_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_mixed_count_total Cumulative mixed prefill+decode GPU steps executed\n# TYPE xengine:step_mixed_count_total counter\nxengine:step_mixed_count_total {}",
        metrics.step_mixed_count.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_decode_kv_tokens_total Cumulative decode KV context tokens read across GPU steps\n# TYPE xengine:step_decode_kv_tokens_total counter\nxengine:step_decode_kv_tokens_total {}",
        metrics.step_decode_kv_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:step_duration_seconds_total Cumulative GPU step duration in seconds\n# TYPE xengine:step_duration_seconds_total counter\nxengine:step_duration_seconds_total {:.6}",
        metrics.step_duration_micros.load(Ordering::Relaxed) as f64 / 1e6
    );
    let _ = writeln!(
        out,
        "# HELP xengine:scheduled_prefill_requests Prefill requests scheduled in the most recent GPU step\n# TYPE xengine:scheduled_prefill_requests gauge\nxengine:scheduled_prefill_requests {}",
        metrics.scheduled_prefill_requests.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:scheduled_decode_requests Decode requests scheduled in the most recent GPU step\n# TYPE xengine:scheduled_decode_requests gauge\nxengine:scheduled_decode_requests {}",
        metrics.scheduled_decode_requests.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:scheduled_decode_kv_tokens Sum of decode KV context tokens scheduled in the most recent GPU step\n# TYPE xengine:scheduled_decode_kv_tokens gauge\nxengine:scheduled_decode_kv_tokens {}",
        metrics.scheduled_decode_kv_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:scheduled_prefill_length_variance Population variance of scheduled prefill lengths in the most recent step\n# TYPE xengine:scheduled_prefill_length_variance gauge\nxengine:scheduled_prefill_length_variance {:.6}",
        metrics.scheduled_prefill_length_variance()
    );
    let _ = writeln!(
        out,
        "# HELP xengine:scheduled_decode_kv_variance Population variance of scheduled decode KV lengths in the most recent step\n# TYPE xengine:scheduled_decode_kv_variance gauge\nxengine:scheduled_decode_kv_variance {:.6}",
        metrics.scheduled_decode_kv_variance()
    );
    let _ = writeln!(
        out,
        "# HELP xengine:queued_prefill_requests Waiting prefill requests currently in the scheduler queue\n# TYPE xengine:queued_prefill_requests gauge\nxengine:queued_prefill_requests {}",
        metrics.queued_prefill_requests.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:queued_prefill_tokens Sum of prompt tokens across waiting prefill requests\n# TYPE xengine:queued_prefill_tokens gauge\nxengine:queued_prefill_tokens {}",
        metrics.queued_prefill_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:queued_prefill_length_variance Population variance of prompt lengths across waiting prefill requests\n# TYPE xengine:queued_prefill_length_variance gauge\nxengine:queued_prefill_length_variance {:.6}",
        metrics.queued_prefill_length_variance()
    );
    let _ = writeln!(
        out,
        "# HELP xengine:queued_decode_requests Waiting preempted/resuming decode requests in the scheduler queue\n# TYPE xengine:queued_decode_requests gauge\nxengine:queued_decode_requests {}",
        metrics.queued_decode_requests.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:queued_decode_kv_tokens Sum of logical KV tokens across waiting decode requests\n# TYPE xengine:queued_decode_kv_tokens gauge\nxengine:queued_decode_kv_tokens {}",
        metrics.queued_decode_kv_tokens.load(Ordering::Relaxed)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:queued_decode_kv_variance Population variance of logical KV lengths across waiting decode requests\n# TYPE xengine:queued_decode_kv_variance gauge\nxengine:queued_decode_kv_variance {:.6}",
        metrics.queued_decode_kv_variance()
    );
    append_engine_activity_metrics(&mut out, metrics.activity_snapshot());
    append_render_fingerprint_info(&mut out, &state.render_fingerprint());
    let pd_role = state.pd_role_snapshot();
    let _ = writeln!(
        out,
        "# HELP xengine:pd_role_epoch Monotonic CAS epoch of the active dynamic P/D role\n# TYPE xengine:pd_role_epoch gauge\nxengine:pd_role_epoch {}",
        pd_role.epoch
    );
    let _ = writeln!(
        out,
        "# HELP xengine:pd_role_draining_decode 1 while replica is draining in-flight decode legs for a D->P switch\n# TYPE xengine:pd_role_draining_decode gauge\nxengine:pd_role_draining_decode {}",
        u8::from(pd_role.draining_decode)
    );
    let _ = writeln!(
        out,
        "# HELP xengine:pd_role_info Active symmetric P/D role label\n# TYPE xengine:pd_role_info gauge\nxengine:pd_role_info{{role=\"{}\"}} 1",
        pd_role.role.as_str()
    );
    let _ = writeln!(
        out,
        "# HELP xengine:pd_role_ep_active_extra_replicas Active node-scoped EP redundant expert slots linked to the current P/D role\n# TYPE xengine:pd_role_ep_active_extra_replicas gauge\nxengine:pd_role_ep_active_extra_replicas {}",
        pd_role.ep_active_extra_replicas
    );
    let _ = writeln!(
        out,
        "# xengine uptime_seconds {:.3}",
        state.started.elapsed().as_secs_f64()
    );
    out
}
