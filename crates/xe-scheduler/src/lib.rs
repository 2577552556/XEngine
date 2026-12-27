// Copyright (c) 2026 xengine Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Single-master continuous batching scheduler for `xengine`.
//!
//! Computes both `encoder_rows` (Layers 0..19) and narrowed `decoder_rows`
//! (Layers 20..39) plus CUDA Graph bucket targets for all 8 RTX 6000D workers.

#![cfg_attr(not(test), deny(clippy::unwrap_used))]

mod coordinator;
pub mod multimodal;
mod serving;

pub use coordinator::{
    ADAPTIVE_DRAFT_POLICY_SCHEMA, AdaptiveDraftPolicy, AdaptiveDraftPolicyExpectations,
    AdaptiveDraftTableEntry, CoordinatorMetrics, DEFAULT_HEARTBEAT_TIMEOUT, EngineConfig,
    EngineError, KvBucketUnit, KvCalibration, POLICY_APPROVAL_REGISTRY_SCHEMA, SpeculativeConfig,
    SpeculativeMethod, WorkerCoordinator, WorkerLaunchConfig, compute_adaptive_draft_policy_sha256,
};
pub use multimodal::{
    MultimodalRequestPayload, StagedMmItemSpec, StagedMmManifestSpec, stage_multimodal_payload,
};
pub use serving::{
    AggregateMetric, BENCHMARK_RANDOM_SEED, BenchmarkProvenance, BenchmarkTierResult,
    BenchmarkTierSpec, DEFAULT_BACKLOG_HIGH_TOKENS, DEFAULT_BACKLOG_LOW_TOKENS,
    DEFAULT_PREFILL_CHUNK_SHARE, DEFAULT_PREFILL_CHUNK_SHARE_ALLOWANCE,
    DEFAULT_PREFILL_COALESCE_WAIT_MS, DEFAULT_PREFILL_STARVATION_CAP_MS, EngineActivitySnapshot,
    EngineActivityState, EngineState, EventSink, GenerationScheduleStats, GreedyTop2Batch,
    LoopEvent, LoopFinishReason, MAX_SPEC_POSITION_DEPTH, MockScript, OnlineConfig, OnlineMetrics,
    PrefillSchedulingPolicy, QueuedWorkload, QueuedWorkloadTally, RequestShape, SamplingParams,
    ServeLoopHandle, ServingBenchmarkReport, ServingEngine, SlotLease, SlotPool, StepLogprob,
    StepRooflineSample, StepTop2Logits, StepTopLogprob, StepWorkload, SubmitError, SubmitRequest,
    TPOT_BUCKET_BOUNDS_SECS, TTFT_BUCKET_BOUNDS_SECS, TierAggregateStats, TokenConstraint,
    build_deterministic_random_prompts, build_deterministic_random_prompts_seeded,
    compute_step_logprob, population_variance_u128, request_kv_page_demand, spawn_mock,
    spawn_serve_loop, spawn_serve_loop_with_state, splitmix64,
};
pub use xe_kv::{
    DEFAULT_BRANCH_TTL_MS, DEFAULT_LOADING_AREA_RATIO, DEFAULT_SHARED_L2_LOCAL_BUFFER_MB,
    DEFAULT_SHARED_L2_MIN_PULL_TOKENS, DEFAULT_SHARED_L2_SEGMENT_MB,
    DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS, DramTierConfig, DramTierStats, KvMedium, KvRetentionOp,
    KvRetentionSummary, KvRetentionTable, PrefixEvictionPolicy, PrefixEvictionStats,
    SharedKvRetentionTable, SharedL2Config, SharedL2Stats, now_unix_ms, parse_external_hash_hex,
};

/// Select the smallest captured CUDA Graph bucket `>= active_rows`, or `0` (eager)
/// if `active_rows` exceeds the largest captured graph bucket.
pub fn select_graph_bucket(active_rows: u32, sorted_buckets: &[u32]) -> u32 {
    if active_rows == 0 {
        return 0;
    }
    for &bucket in sorted_buckets {
        if bucket >= active_rows {
            return bucket;
        }
    }
    0
}

/// Compute how many rows survive `DeepSeek-V4.1`'s Layer-20 CED narrowing for one
/// scheduled sequence:
/// * Incomplete prefill chunk: 1 row
/// * Final prefill chunk: `min(chunk_tokens, ced_tail_window)` rows (`ced_tail_window = 128`)
/// * Decode / DSpark verify: all `scheduled_tokens` rows (`1` or `6`)
pub fn compute_ced_decoder_rows(
    scheduled_tokens: u32,
    is_prefill: bool,
    completes_prompt: bool,
    ced_tail_window: u32,
) -> u32 {
    if !is_prefill {
        return scheduled_tokens;
    }
    if completes_prompt {
        scheduled_tokens.min(ced_tail_window)
    } else {
        1
    }
}

pub fn host_has_ascend_npu() -> bool {
    std::path::Path::new("/dev/davinci_manager").exists()
        || std::path::Path::new("/dev/davinci0").exists()
}

pub fn host_has_ascend_950_npu() -> bool {
    let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") else {
        return false;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let vendor_ok = std::fs::read_to_string(dir.join("vendor"))
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("0x19e5"));
        if !vendor_ok {
            continue;
        }
        let device_ok = std::fs::read_to_string(dir.join("device"))
            .is_ok_and(|d| d.trim().eq_ignore_ascii_case("0xd806"));
        if device_ok {
            return true;
        }
    }
    false
}

pub fn resolve_runtime_backend(env_backend: Option<&str>, has_ascend_npu: bool) -> Option<String> {
    match env_backend.map(str::trim).filter(|s| !s.is_empty()) {
        Some(v) if !v.eq_ignore_ascii_case("auto") => Some(v.to_owned()),
        other => {
            if has_ascend_npu {
                Some("ascend".to_owned())
            } else {
                other.map(str::to_owned)
            }
        }
    }
}

pub fn is_ascend_backend_name(backend: Option<&str>) -> bool {
    backend
        .map(str::trim)
        .is_some_and(|b| b.eq_ignore_ascii_case("ascend") || b.eq_ignore_ascii_case("npu"))
}

pub fn is_dcu_backend_name(backend: Option<&str>) -> bool {
    backend.map(str::trim).is_some_and(|b| {
        b.eq_ignore_ascii_case("dcu")
            || b.eq_ignore_ascii_case("bw1000")
            || b.eq_ignore_ascii_case("hip")
    })
}

pub fn is_effective_ascend_backend_from_env() -> bool {
    let resolved = resolve_runtime_backend(
        std::env::var("XENGINE_BACKEND").ok().as_deref(),
        host_has_ascend_npu(),
    );
    is_ascend_backend_name(resolved.as_deref())
}

pub fn parse_ascend_dp_env_vars(
    raw_dp_attn: Option<&str>,
    raw_dp_size: Option<&str>,
) -> Result<(bool, usize), String> {
    let enable_dp_attn = raw_dp_attn
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .is_none_or(|v| {
            !matches!(
                v.to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            )
        });
    let requested_dp = match raw_dp_size.map(str::trim) {
        None | Some("") => 0usize,
        Some(raw) => {
            let parsed = raw.parse::<usize>().map_err(|_| {
                format!(
                    "invalid XENGINE_ASCEND_DP_SIZE=`{raw}`: expected empty, 0 (auto), 1, 2, or 4"
                )
            })?;
            if !matches!(parsed, 0 | 1 | 2 | 4) {
                return Err(format!(
                    "unsupported XENGINE_ASCEND_DP_SIZE={parsed}: expected 0 (auto), 1, 2, or 4"
                ));
            }
            parsed
        }
    };
    Ok((enable_dp_attn, requested_dp))
}

pub fn parse_ascend_dp_env_from_process() -> Result<(bool, usize), String> {
    let dp_attn = std::env::var("XENGINE_ASCEND_DP_ATTN").ok();
    let dp_size = std::env::var("XENGINE_ASCEND_DP_SIZE").ok();
    parse_ascend_dp_env_vars(dp_attn.as_deref(), dp_size.as_deref())
}

/// Validate an explicit Ascend Attention DP width against the supported `(world_size, dp_width)`
/// topology table matching Python `ascend_config.resolve_ascend_dp_size`:
/// - `world_size == 16` => `dp_width in {1, 2, 4}`
/// - `world_size == 8`  => `dp_width in {1, 2}`
/// - otherwise          => `dp_width == 1`
pub fn validate_ascend_attention_dp_width(
    world_size: u32,
    dp_width: usize,
) -> Result<usize, String> {
    let supported = match world_size {
        16 => matches!(dp_width, 1 | 2 | 4),
        8 => matches!(dp_width, 1 | 2),
        _ => dp_width == 1,
    };
    if supported {
        Ok(dp_width)
    } else {
        let allowed = match world_size {
            16 => "1, 2, or 4",
            8 => "1 or 2",
            _ => "1",
        };
        Err(format!(
            "unsupported Ascend attention DP topology: dp_width={dp_width} for world_size={world_size} (supported dp_width on Ascend for world_size={world_size}: {allowed})"
        ))
    }
}

/// Validate Ascend Attention DP width against both `(world_size, dp_width)` and model runner capability.
///
/// Only DeepSeek V4.1 MLA/DSA Ascend runners (`supports_attention_dp == true`) implement multi-group
/// Attention DP (`dp_width > 1`); dense / Qwen4 Ascend runners require `dp_width == 1`.
pub fn validate_ascend_attention_dp_width_for_model(
    world_size: u32,
    dp_width: usize,
    supports_attention_dp: bool,
) -> Result<(), String> {
    if !supports_attention_dp {
        if dp_width == 1 {
            return Ok(());
        }
        return Err(format!(
            "unsupported Ascend attention DP width for non-DeepSeek-V4.1 model: dp_width={dp_width} (only DeepSeek V4.1 MLA/DSA supports attention_dp_width > 1 on Ascend; dense/Qwen4 runners require dp_width=1)"
        ));
    }
    validate_ascend_attention_dp_width(world_size, dp_width).map(|_| ())
}

/// Mirror Python `ascend_config.resolve_ascend_dp_size` so scheduler per-DP step budgets
/// match the worker's actual `dp_size` (`DP=2 x TP=4` on 8-NPU Ascend 950PR, `DP=1` on 8-NPU 910C).
pub fn resolve_ascend_attention_dp_width(
    requested_dp: usize,
    world_size: u32,
    enable_dp_attn: bool,
    is_ascend_950: bool,
) -> Result<usize, String> {
    if !matches!(requested_dp, 0 | 1 | 2 | 4) {
        return Err(format!(
            "unsupported XENGINE_ASCEND_DP_SIZE={requested_dp}: expected 0 (auto), 1, 2, or 4"
        ));
    }
    if !enable_dp_attn || requested_dp == 1 {
        return Ok(1);
    }
    if requested_dp > 0 {
        return validate_ascend_attention_dp_width(world_size, requested_dp)
            .map_err(|err| format!("invalid XENGINE_ASCEND_DP_SIZE={requested_dp}: {err}"));
    }
    // requested_dp == 0 (auto)
    if world_size == 16 || (world_size == 8 && is_ascend_950) {
        Ok(2)
    } else {
        Ok(1)
    }
}

pub fn default_step_tokens_for_dp(max_prefill_chunk: usize, attention_dp_width: usize) -> u32 {
    let per_dp_default_step = 4096u32.max(max_prefill_chunk.min(u32::MAX as usize) as u32);
    per_dp_default_step.saturating_mul(attention_dp_width as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ced_narrowing_matches_v41_contract() {
        // Non-final 8192-token prefill chunk keeps 1 row
        assert_eq!(compute_ced_decoder_rows(8192, true, false, 128), 1);
        // Final 4096-token prefill chunk keeps last 128 rows
        assert_eq!(compute_ced_decoder_rows(4096, true, true, 128), 128);
        // DSpark verify step keeps all 6 rows
        assert_eq!(compute_ced_decoder_rows(6, false, true, 128), 6);
    }

    #[test]
    fn bucket_selection_picks_tightest_fit_or_eager() {
        let ladder = [6, 12, 24, 48, 96, 192];
        assert_eq!(select_graph_bucket(48, &ladder), 48);
        assert_eq!(select_graph_bucket(49, &ladder), 96);
        assert_eq!(select_graph_bucket(512, &ladder), 0);
    }

    #[test]
    fn ascend_backend_and_dp_step_budget_helpers_are_consistent() {
        assert_eq!(
            resolve_runtime_backend(None, true).as_deref(),
            Some("ascend")
        );
        assert_eq!(
            resolve_runtime_backend(Some("auto"), true).as_deref(),
            Some("ascend")
        );
        assert!(is_ascend_backend_name(Some("ascend")));
        assert!(is_ascend_backend_name(Some("NPU")));
        assert!(!is_ascend_backend_name(Some("cuda")));
        assert_eq!(parse_ascend_dp_env_vars(None, None), Ok((true, 0)));
        assert_eq!(parse_ascend_dp_env_vars(None, Some("")), Ok((true, 0)));
        assert_eq!(
            parse_ascend_dp_env_vars(Some("OFF"), Some("2")),
            Ok((false, 2))
        );
        assert!(parse_ascend_dp_env_vars(None, Some("two")).is_err());
        assert!(parse_ascend_dp_env_vars(None, Some("-1")).is_err());
        assert!(parse_ascend_dp_env_vars(None, Some("3")).is_err());
        assert!(parse_ascend_dp_env_vars(None, Some("8")).is_err());
        assert_eq!(resolve_ascend_attention_dp_width(0, 8, true, true), Ok(2));
        assert_eq!(resolve_ascend_attention_dp_width(0, 8, true, false), Ok(1));
        assert_eq!(resolve_ascend_attention_dp_width(2, 8, true, false), Ok(2));
        assert_eq!(resolve_ascend_attention_dp_width(4, 16, true, true), Ok(4));
        assert!(resolve_ascend_attention_dp_width(4, 8, true, true).is_err());
        assert!(resolve_ascend_attention_dp_width(2, 4, true, true).is_err());
        assert!(resolve_ascend_attention_dp_width(3, 8, true, true).is_err());
        assert_eq!(default_step_tokens_for_dp(2048, 1), 4096);
        assert_eq!(default_step_tokens_for_dp(2048, 2), 8192);
    }
}
