// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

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
    out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
    for (bound, counter) in bounds.iter().zip(buckets) {
        let cumulative = counter.load(Ordering::Relaxed);
        out.push_str(&format!("{name}_bucket{{le=\"{bound}\"}} {cumulative}\n"));
    }
    out.push_str(&format!("{name}_bucket{{le=\"+Inf\"}} {count}\n"));
    out.push_str(&format!("{name}_sum {sum_secs:.6}\n"));
    out.push_str(&format!("{name}_count {count}\n"));
}

fn append_prefix_cache_counters(out: &mut String, queries: u64, hits: u64, evictions: u64) {
    out.push_str(
        "# HELP xengine:prefix_cache_queries_total Prompt tokens queried against Automatic Prefix Caching (APC)\n# TYPE xengine:prefix_cache_queries_total counter\n",
    );
    out.push_str(&format!("xengine:prefix_cache_queries_total {queries}\n"));
    out.push_str(
        "# HELP xengine:prefix_cache_hits_total Prompt tokens served from Automatic Prefix Caching (APC)\n# TYPE xengine:prefix_cache_hits_total counter\n",
    );
    out.push_str(&format!("xengine:prefix_cache_hits_total {hits}\n"));
    out.push_str(
        "# HELP xengine:prefix_cache_evictions_total Cached KV pages evicted from Automatic Prefix Caching (APC)\n# TYPE xengine:prefix_cache_evictions_total counter\n",
    );
    out.push_str(&format!(
        "xengine:prefix_cache_evictions_total {evictions}\n"
    ));
}

fn append_spec_decode_metrics(out: &mut String, metrics: &OnlineMetrics) {
    let drafts = metrics.spec_decode_num_drafts.load(Ordering::Relaxed);
    let draft_tokens = metrics.spec_decode_num_draft_tokens.load(Ordering::Relaxed);
    let accepted = metrics
        .spec_decode_num_accepted_tokens
        .load(Ordering::Relaxed);
    out.push_str("# HELP xengine:spec_decode_num_drafts_total Speculative verification steps\n# TYPE xengine:spec_decode_num_drafts_total counter\n");
    out.push_str(&format!("xengine:spec_decode_num_drafts_total {drafts}\n"));
    out.push_str("# HELP xengine:spec_decode_num_draft_tokens_total Proposed draft tokens\n# TYPE xengine:spec_decode_num_draft_tokens_total counter\n");
    out.push_str(&format!(
        "xengine:spec_decode_num_draft_tokens_total {draft_tokens}\n"
    ));
    out.push_str("# HELP xengine:spec_decode_num_accepted_tokens_total Accepted draft tokens excluding bonus tokens\n# TYPE xengine:spec_decode_num_accepted_tokens_total counter\n");
    out.push_str(&format!(
        "xengine:spec_decode_num_accepted_tokens_total {accepted}\n"
    ));
    if drafts > 0 {
        let mean_acceptance = 1.0 + accepted as f64 / drafts as f64;
        out.push_str("# HELP xengine:spec_decode_mean_acceptance_length Mean accepted tokens per verification step\n# TYPE xengine:spec_decode_mean_acceptance_length gauge\n");
        out.push_str(&format!(
            "xengine:spec_decode_mean_acceptance_length {mean_acceptance}\n"
        ));
    }
}

pub(super) fn render_metrics(state: &AppState) -> String {
    let mut out = String::new();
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
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} gauge\n"));
        out.push_str(&format!("{name} {value}\n"));
    }
    out.push_str("# HELP xengine:num_preemptions_total Sequence preemptions\n# TYPE xengine:num_preemptions_total counter\n");
    out.push_str(&format!(
        "xengine:num_preemptions_total {}\n",
        metrics.preemptions.load(Ordering::Relaxed)
    ));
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
        out.push_str(&format!(
            "xengine:kv_ledger_pages{{state=\"{st}\"}} {value}\n"
        ));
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
            out.push_str("# HELP xengine:apc_recurrent_checkpoints_used Live recurrent checkpoint slots currently allocated for hybrid APC\n# TYPE xengine:apc_recurrent_checkpoints_used gauge\n");
            out.push_str(&format!(
                "xengine:apc_recurrent_checkpoints_used {ckpt_used}\n"
            ));
            out.push_str("# HELP xengine:apc_recurrent_checkpoints_capacity Total recurrent checkpoint slot capacity for hybrid APC\n# TYPE xengine:apc_recurrent_checkpoints_capacity gauge\n");
            out.push_str(&format!(
                "xengine:apc_recurrent_checkpoints_capacity {ckpt_cap}\n"
            ));
            out.push_str("# HELP xengine:apc_recurrent_internal_reclaims_total Non-branching internal recurrent checkpoints reclaimed to protect active agent tails\n# TYPE xengine:apc_recurrent_internal_reclaims_total counter\n");
            out.push_str(&format!(
                "xengine:apc_recurrent_internal_reclaims_total {ckpt_reclaims}\n"
            ));
        }
        let ev_unhit = metrics.apc_evicted_unhit_leaves.load(Ordering::Relaxed);
        let ev_reused = metrics.apc_evicted_reused_leaves.load(Ordering::Relaxed);
        let ev_soft = metrics.apc_evicted_soft_pinned.load(Ordering::Relaxed);
        out.push_str("# HELP xengine:apc_evicted_unhit_leaves_total APC prefix leaves evicted before ever receiving a reuse hit (hit_count == 0; covers both unhit active tails and one-shot requests)\n# TYPE xengine:apc_evicted_unhit_leaves_total counter\n");
        out.push_str(&format!(
            "xengine:apc_evicted_unhit_leaves_total {ev_unhit}\n"
        ));
        out.push_str("# HELP xengine:apc_evicted_reused_leaves_total APC prefix leaves evicted after receiving at least one reuse hit (hit_count > 0)\n# TYPE xengine:apc_evicted_reused_leaves_total counter\n");
        out.push_str(&format!(
            "xengine:apc_evicted_reused_leaves_total {ev_reused}\n"
        ));
        out.push_str("# HELP xengine:apc_evicted_soft_pinned_total APC prefix leaves evicted while marked soft-pinned\n# TYPE xengine:apc_evicted_soft_pinned_total counter\n");
        out.push_str(&format!(
            "xengine:apc_evicted_soft_pinned_total {ev_soft}\n"
        ));
    }
    let l2_put = metrics.shared_l2_put_blocks.load(Ordering::Relaxed);
    let l2_probes = metrics.shared_l2_pull_probes.load(Ordering::Relaxed);
    let l2_hits_blocks = metrics.shared_l2_pull_hits_blocks.load(Ordering::Relaxed);
    let l2_hits_tokens = metrics.shared_l2_pull_hits_tokens.load(Ordering::Relaxed);
    let l2_misses = metrics.shared_l2_pull_misses.load(Ordering::Relaxed);
    if l2_put > 0 || l2_probes > 0 {
        out.push_str("# HELP xengine:shared_l2_put_blocks_total Prefix KV blocks published to cross-node Shared L2\n# TYPE xengine:shared_l2_put_blocks_total counter\n");
        out.push_str(&format!("xengine:shared_l2_put_blocks_total {l2_put}\n"));
        out.push_str("# HELP xengine:shared_l2_pull_probes_total Cross-node Shared L2 remote pull probes\n# TYPE xengine:shared_l2_pull_probes_total counter\n");
        out.push_str(&format!(
            "xengine:shared_l2_pull_probes_total {l2_probes}\n"
        ));
        out.push_str("# HELP xengine:shared_l2_pull_hits_blocks_total Prefix KV blocks pulled from cross-node Shared L2\n# TYPE xengine:shared_l2_pull_hits_blocks_total counter\n");
        out.push_str(&format!(
            "xengine:shared_l2_pull_hits_blocks_total {l2_hits_blocks}\n"
        ));
        out.push_str("# HELP xengine:shared_l2_pull_hits_tokens_total Prompt tokens restored from cross-node Shared L2\n# TYPE xengine:shared_l2_pull_hits_tokens_total counter\n");
        out.push_str(&format!(
            "xengine:shared_l2_pull_hits_tokens_total {l2_hits_tokens}\n"
        ));
        out.push_str("# HELP xengine:shared_l2_pull_misses_total Cross-node Shared L2 pull probes that missed\n# TYPE xengine:shared_l2_pull_misses_total counter\n");
        out.push_str(&format!(
            "xengine:shared_l2_pull_misses_total {l2_misses}\n"
        ));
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
        out.push_str(&format!(
            "xengine:request_outcomes_total{{outcome=\"{outcome}\"}} {value}\n"
        ));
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

    out.push_str("# HELP xengine:triton_recompilations_total Runtime Triton JIT recompilations\n# TYPE xengine:triton_recompilations_total gauge\n");
    out.push_str(&format!(
        "xengine:triton_recompilations_total {}\n",
        metrics.triton_recompilations.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP xengine:kv_events_dropped_total ZMQ KV cache events dropped due to full non-blocking queue\n# TYPE xengine:kv_events_dropped_total counter\n");
    out.push_str(&format!(
        "xengine:kv_events_dropped_total {}\n",
        state.kv_events_dropped.load(Ordering::Relaxed)
    ));
    let ret_summary = state
        .retention
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .summary();
    out.push_str("# HELP xengine:kv_retention_active_branches Active agent branches tracked for Belady R-weighted KV retention\n# TYPE xengine:kv_retention_active_branches gauge\n");
    out.push_str(&format!(
        "xengine:kv_retention_active_branches {}\n",
        ret_summary.active_branches
    ));
    out.push_str("# HELP xengine:kv_retention_tracked_blocks KV prefix blocks with active branch reference counts (R > 0)\n# TYPE xengine:kv_retention_tracked_blocks gauge\n");
    out.push_str(&format!(
        "xengine:kv_retention_tracked_blocks {}\n",
        ret_summary.tracked_hashes
    ));
    out.push_str("# HELP xengine:step_prefill_uncached_tokens_total Cumulative uncached prefill tokens executed across GPU steps\n# TYPE xengine:step_prefill_uncached_tokens_total counter\n");
    out.push_str(&format!(
        "xengine:step_prefill_uncached_tokens_total {}\n",
        metrics.step_prefill_uncached_tokens.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP xengine:step_prefill_cached_tokens_total Cumulative cached prefix tokens observed across prefill steps\n# TYPE xengine:step_prefill_cached_tokens_total counter\n");
    out.push_str(&format!(
        "xengine:step_prefill_cached_tokens_total {}\n",
        metrics.step_prefill_cached_tokens.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP xengine:step_prefill_restored_tokens_total Cumulative L2/Shared-L2 restored prefix tokens observed across prefill steps\n# TYPE xengine:step_prefill_restored_tokens_total counter\n");
    out.push_str(&format!(
        "xengine:step_prefill_restored_tokens_total {}\n",
        metrics.step_prefill_restored_tokens.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP xengine:step_decode_tokens_total Cumulative decode tokens executed across GPU steps\n# TYPE xengine:step_decode_tokens_total counter\n");
    out.push_str(&format!(
        "xengine:step_decode_tokens_total {}\n",
        metrics.step_decode_tokens.load(Ordering::Relaxed)
    ));
    out.push_str("# HELP xengine:step_duration_seconds_total Cumulative GPU step duration in seconds\n# TYPE xengine:step_duration_seconds_total counter\n");
    out.push_str(&format!(
        "xengine:step_duration_seconds_total {:.6}\n",
        metrics.step_duration_micros.load(Ordering::Relaxed) as f64 / 1e6
    ));
    let pd_role = state.pd_role_snapshot();
    out.push_str("# HELP xengine:pd_role_epoch Monotonic CAS epoch of the active dynamic P/D role\n# TYPE xengine:pd_role_epoch gauge\n");
    out.push_str(&format!("xengine:pd_role_epoch {}\n", pd_role.epoch));
    out.push_str("# HELP xengine:pd_role_draining_decode 1 while replica is draining in-flight decode legs for a D->P switch\n# TYPE xengine:pd_role_draining_decode gauge\n");
    out.push_str(&format!(
        "xengine:pd_role_draining_decode {}\n",
        u8::from(pd_role.draining_decode)
    ));
    out.push_str("# HELP xengine:pd_role_info Active symmetric P/D role label\n# TYPE xengine:pd_role_info gauge\n");
    out.push_str(&format!(
        "xengine:pd_role_info{{role=\"{}\"}} 1\n",
        pd_role.role.as_str()
    ));
    out.push_str("# HELP xengine:pd_role_ep_active_extra_replicas Active node-scoped EP redundant expert slots linked to the current P/D role\n# TYPE xengine:pd_role_ep_active_extra_replicas gauge\n");
    out.push_str(&format!(
        "xengine:pd_role_ep_active_extra_replicas {}\n",
        pd_role.ep_active_extra_replicas
    ));
    out.push_str(&format!(
        "# xengine uptime_seconds {:.3}\n",
        state.started.elapsed().as_secs_f64()
    ));
    out
}
