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
    CoordinatorMetrics, DEFAULT_HEARTBEAT_TIMEOUT, EngineConfig, EngineError, SpeculativeConfig,
    SpeculativeMethod, WorkerCoordinator, WorkerLaunchConfig,
};
pub use multimodal::{
    MultimodalRequestPayload, StagedMmItemSpec, StagedMmManifestSpec, stage_multimodal_payload,
};
pub use serving::{
    AggregateMetric, BENCHMARK_RANDOM_SEED, BenchmarkProvenance, BenchmarkTierResult,
    BenchmarkTierSpec, DEFAULT_BACKLOG_HIGH_TOKENS, DEFAULT_BACKLOG_LOW_TOKENS,
    DEFAULT_PREFILL_CHUNK_SHARE, DEFAULT_PREFILL_CHUNK_SHARE_ALLOWANCE,
    DEFAULT_PREFILL_COALESCE_WAIT_MS, DEFAULT_PREFILL_STARVATION_CAP_MS, EngineState, EventSink,
    GenerationScheduleStats, GreedyTop2Batch, LoopEvent, LoopFinishReason, MockScript,
    OnlineConfig, OnlineMetrics, PrefillSchedulingPolicy, SamplingParams, ServeLoopHandle,
    ServingBenchmarkReport, ServingEngine, SlotLease, SlotPool, StepLogprob, StepRooflineSample,
    StepTop2Logits, StepTopLogprob, SubmitError, SubmitRequest, TPOT_BUCKET_BOUNDS_SECS,
    TTFT_BUCKET_BOUNDS_SECS, TierAggregateStats, TokenConstraint,
    build_deterministic_random_prompts, build_deterministic_random_prompts_seeded,
    compute_step_logprob, request_kv_page_demand, spawn_mock, spawn_serve_loop,
    spawn_serve_loop_with_state, splitmix64,
};
pub use xe_kv::{
    DEFAULT_BRANCH_TTL_MS, DEFAULT_LOADING_AREA_RATIO, DEFAULT_SHARED_L2_LOCAL_BUFFER_MB,
    DEFAULT_SHARED_L2_MIN_PULL_TOKENS, DEFAULT_SHARED_L2_SEGMENT_MB,
    DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS, DramTierConfig, DramTierStats, KvMedium, KvRetentionOp,
    KvRetentionSummary, KvRetentionTable, SharedKvRetentionTable, SharedL2Config, SharedL2Stats,
    now_unix_ms, parse_external_hash_hex,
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
}
