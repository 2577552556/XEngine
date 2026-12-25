// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use xe_wire::{DECODE_GRAPH_BUCKETS, LOGIT_MASK_WORDS};

use super::*;
use crate::select_graph_bucket;

#[test]
fn dirty_pt_mask_detects_every_row() {
    assert!(dirty_pt_mask_is_empty(&[0; DIRTY_PT_WORDS]));
    for row in 0..MAX_DECODE_GRAPH_SEQS as usize {
        let mut slots = EMPTY_DIRTY_PT_SLOTS;
        mark_dirty_pt_range(&mut slots, row, 3, 5);
        assert!(slots.is_dirty(0, row), "row {row}");
        assert!(slots.is_dirty(1, row), "row {row}");
        assert_eq!(slots.range(0, row), Some((3, 5)), "row {row}");
    }
    assert!(!dirty_pt_mask_is_empty(&[u128::MAX; DIRTY_PT_WORDS]));
}

#[test]
fn slot_pool_raii_returns_slots_on_drop_and_unwind() {
    let pool = SlotPool::new(4);
    assert_eq!(pool.available(), 4);
    let s0 = pool.allocate().expect("slot 0");
    let s1 = pool.allocate().expect("slot 1");
    assert_eq!(s0.id(), 0);
    assert_eq!(s1.id(), 1);
    assert_eq!(pool.available(), 2);
    drop(s0);
    assert_eq!(pool.available(), 3);

    let pool_clone = pool.clone();
    let unwind_res = std::panic::catch_unwind(move || {
        let _s_panic = pool_clone.allocate().expect("panic slot");
        assert_eq!(pool_clone.available(), 2);
        panic!("simulated panic while holding SlotLease");
    });
    assert!(unwind_res.is_err());
    assert_eq!(pool.available(), 3);
    drop(s1);
    assert_eq!(pool.available(), 4);
}

#[test]
fn slot_pool_balances_dp2_and_dp4_parities_after_skewed_releases() {
    let pool = SlotPool::new(16);
    // Allocate all 16 slots, then release them in skewed parity order (all even first, then odd)
    // to simulate an arbitrary burst completing before a smaller concurrency wave arrives.
    let mut all: Vec<SlotLease> = (0..16)
        .map(|_| pool.allocate().expect("slot within capacity"))
        .collect();
    let mut evens = Vec::new();
    let mut odds = Vec::new();
    for lease in all.drain(..) {
        if lease.id() % 2 == 0 {
            evens.push(lease);
        } else {
            odds.push(lease);
        }
    }
    drop(evens);
    drop(odds);

    // Re-allocating 10 slots must keep DP2 (5+5) and DP4 (3+3+2+2) strictly balanced.
    let wave: Vec<SlotLease> = (0..10)
        .map(|_| pool.allocate().expect("wave slot"))
        .collect();
    let mut mod2 = [0usize; 2];
    let mut mod4 = [0usize; 4];
    for lease in &wave {
        mod2[(lease.id() % 2) as usize] += 1;
        mod4[(lease.id() % 4) as usize] += 1;
    }
    assert_eq!(mod2, [5, 5]);
    let max_m4 = mod4.iter().copied().max().unwrap_or(0);
    let min_m4 = mod4.iter().copied().min().unwrap_or(0);
    assert!(max_m4 - min_m4 <= 1, "expected balanced mod4, got {mod4:?}");
}

#[test]
fn active_sequence_kv_page_growth_and_raii_release() {
    let slot_pool = SlotPool::new(2);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let mut shadow_pt = vec![-1i32; 2 * 4];

    {
        let mut seq = ActiveSequence {
            request_id: 0,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![42],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 1,
            computed_prompt_tokens: 1,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 0,
            last_token: 42,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 10,
            reserved_pages: 0,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: None,
            last_token_time: None,
        };
        let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
        seq.ensure_kv_pages(17, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty_pt_slots)
            .expect("allocate 2 pages");
        assert_eq!(seq.page_ids.len(), 2);
        assert_eq!(kv_pool.available(), 6);
        assert_eq!(shadow_pt[0], seq.page_ids[0]);
        assert_eq!(shadow_pt[1], seq.page_ids[1]);
        assert_eq!(dirty_pt_slots.range(0, 0), Some((0, 2)));
        assert_eq!(dirty_pt_slots.range(1, 0), Some((0, 2)));

        dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
        // Growing from 17 -> 32 stays within the existing 2 pages (2 * 16 = 32)
        seq.ensure_kv_pages(32, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty_pt_slots)
            .expect("still 2 pages");
        assert_eq!(kv_pool.available(), 6);
        assert_eq!(dirty_pt_slots, EMPTY_DIRTY_PT_SLOTS);

        // Token 33 crosses boundary and allocates page 3
        seq.ensure_kv_pages(33, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty_pt_slots)
            .expect("allocate 3rd page");
        assert_eq!(seq.page_ids.len(), 3);
        assert_eq!(kv_pool.available(), 5);
        assert_eq!(dirty_pt_slots.range(0, 0), Some((2, 3)));
        assert_eq!(dirty_pt_slots.range(1, 0), Some((2, 3)));
    }

    // Dropping `seq` releases all 3 KV blocks and the sequence slot
    assert_eq!(kv_pool.available(), 8);
    assert_eq!(slot_pool.available(), 2);
}

#[test]
fn max_seqs_above_decode_graph_limit_is_rejected() {
    assert!(validate_serving_max_seqs(0).is_err());
    assert!(validate_serving_max_seqs(1).is_ok());
    assert!(validate_serving_max_seqs(128).is_ok());
    assert!(validate_serving_max_seqs(256).is_ok());
    assert!(validate_serving_max_seqs(512).is_ok());
    assert!(validate_serving_max_seqs(513).is_err());
}

#[test]
fn dirty_pt_slot_bitset_handles_slots_above_127_without_aliasing() {
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    mark_dirty_pt_range(&mut dirty, 0, 0, 1);
    mark_dirty_pt_range(&mut dirty, 127, 0, 1);
    mark_dirty_pt_range(&mut dirty, 128, 0, 1);
    mark_dirty_pt_range(&mut dirty, 255, 0, 1);
    mark_dirty_pt_range(&mut dirty, 384, 0, 1);
    mark_dirty_pt_range(&mut dirty, 511, 0, 1);
    for slot in [0usize, 127, 128, 255, 384, 511] {
        assert!(dirty.is_dirty(0, slot));
        assert!(dirty.is_dirty(1, slot));
    }
    for slot in [1usize, 64, 126, 129, 200, 254, 383, 385, 510] {
        assert!(!dirty.is_dirty(0, slot));
        assert!(!dirty.is_dirty(1, slot));
    }
}

#[test]
fn json_string_escapes_rfc8259_and_preserves_utf8() {
    assert_eq!(
        json_string("DeepSeek-V4.1 \"中文\" \\ \n\t\x01\x1f"),
        "\"DeepSeek-V4.1 \\\"中文\\\" \\\\ \\n\\t\\u0001\\u001f\""
    );
}

#[test]
fn overlapped_decode_lookback_includes_token_from_inflight_step() {
    let slot_pool = SlotPool::new(1);
    let now = Instant::now();
    let mut seq = ActiveSequence {
        request_id: 0,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![10, 11, 12, 13],
        prefilled_tokens: 4,
        computed_prompt_tokens: 4,
        cache_key_tokens: None,
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 4,
        last_token: 13,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 4,
        reserved_pages: 0,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };

    // Commit-true staging of the first decode, matching `stage_decode_step`.
    let inflight_pos = seq.current_seq_len;
    assert_eq!(seq.lookback_window(inflight_pos), [11, 12, 13]);
    seq.current_seq_len = inflight_pos + 1;

    // Pre-stage of the next step runs before harvest, so index 4 is absent.
    let stale = seq.lookback_window(seq.current_seq_len);
    assert_eq!(stale, [12, 13, -1]);

    seq.last_token = 99;
    seq.generated_tokens.push(99);
    let (token, repaired) = seq.revise_overlapped_decode();
    assert_eq!(token, 99);
    assert_eq!(repaired, [12, 13, 99]);
    assert_eq!(seq.current_seq_len, 6);
}

#[test]
fn chunked_prefill_progresses_to_exact_prompt_end_and_samples_only_final_chunk() {
    let prompt_len = 10;
    let mut prefilled_tokens = 0;
    let mut ranges = Vec::new();
    while let Some((start, end)) = prefill_chunk_range(prompt_len, prefilled_tokens, 6, 4) {
        assert!(end - start <= 4);
        ranges.push((start, end));
        prefilled_tokens = end;
    }
    assert_eq!(ranges, vec![(0, 4), (4, 8), (8, 10)]);
    assert_eq!(prefilled_tokens, prompt_len);
    let sample_chunks = ranges.iter().filter(|(_, end)| *end == prompt_len).count();
    assert_eq!(sample_chunks, 1);
    assert_eq!(prefill_chunk_range(10, 4, 2, 4), Some((4, 6)));
    assert_eq!(prefill_chunk_range(10, 10, 6, 4), None);
}

#[test]
fn decode_sequences_force_single_prefill_interleaving() {
    let now = Instant::now();
    let waiting: VecDeque<PendingRequest> = (0..4)
        .map(|request_id| PendingRequest {
            request_id,
            prompt_tokens: vec![256; 1024],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 8,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        })
        .collect();
    assert!(should_schedule_prefill(
        1,
        1,
        false,
        8,
        4096,
        2048,
        &waiting,
        0,
        1,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    assert!(!should_schedule_prefill(
        1,
        1,
        false,
        8,
        4096,
        2048,
        &waiting,
        1,
        1,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    assert!(should_schedule_prefill(
        1,
        2,
        true,
        8,
        4096,
        2048,
        &waiting,
        0,
        1,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    assert!(!should_schedule_prefill(
        1,
        2,
        true,
        8,
        4096,
        2048,
        &waiting,
        1,
        1,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    // Unlimited consecutive prefills (0 = prefill-first) keeps scheduling prefill chunks.
    assert!(should_schedule_prefill(
        1,
        2,
        true,
        8,
        4096,
        2048,
        &waiting,
        5,
        0,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    // Explicit N > 1 allows up to N consecutive prefills before yielding to decode.
    assert!(should_schedule_prefill(
        1,
        2,
        true,
        8,
        4096,
        2048,
        &waiting,
        1,
        2,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    assert!(!should_schedule_prefill(
        1,
        2,
        true,
        8,
        4096,
        2048,
        &waiting,
        2,
        2,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
    assert!(should_schedule_prefill(
        0,
        1,
        false,
        8,
        4096,
        2048,
        &waiting,
        4,
        1,
        DEFAULT_PREFILL_COALESCE_WAIT_MS,
    ));
}

#[test]
fn ttft_and_submit_ttft_use_their_respective_start_times() {
    let submit_time = Instant::now();
    let permit_time = submit_time + std::time::Duration::from_millis(40);
    let first_token_time = submit_time + std::time::Duration::from_millis(100);
    let (ttft_us, submit_ttft_us) =
        first_token_latency_us(permit_time, submit_time, first_token_time);
    assert_eq!(ttft_us, 60_000);
    assert_eq!(submit_ttft_us, 100_000);
}

#[test]
fn tier_aggregates_include_permit_and_submit_ttft_population_stats() {
    let results = (0..3)
        .map(|repeat| BenchmarkTierResult {
            label: "tier".to_owned(),
            repeat,
            seed: BENCHMARK_RANDOM_SEED + repeat as u64,
            concurrency: 4,
            num_prompts: 12,
            input_len: 512,
            output_len: 256,
            steps: 100,
            overlapped_decode_steps: 90,
            wall_time_ms: 1_000.0,
            output_throughput_tok_s: 100.0,
            total_throughput_tok_s: 300.0,
            mean_ttft_ms: 40.0,
            median_ttft_ms: 40.0,
            p99_ttft_ms: 45.0,
            mean_submit_ttft_ms: 100.0 * (repeat + 1) as f64,
            median_submit_ttft_ms: 100.0 * (repeat + 1) as f64,
            p99_submit_ttft_ms: 110.0 * (repeat + 1) as f64,
            mean_tpot_ms: 4.0,
            median_tpot_ms: 4.0,
            p99_tpot_ms: 5.0,
            mean_itl_ms: 4.0,
            median_itl_ms: 4.0,
            p99_itl_ms: 6.0,
        })
        .collect::<Vec<_>>();
    let aggregate = TierAggregateStats::from_results("tier".to_owned(), &results)
        .expect("three repeat samples");
    assert_eq!(aggregate.repeats, 3);
    assert_eq!(aggregate.mean_ttft_ms.mean, 40.0);
    assert_eq!(aggregate.mean_submit_ttft_ms.mean, 200.0);
    assert!((aggregate.mean_submit_ttft_ms.std - 81.649_658).abs() < 1e-6);
    assert_eq!(aggregate.mean_submit_ttft_ms.min, 100.0);
    assert_eq!(aggregate.mean_submit_ttft_ms.max, 300.0);
    let encoded = aggregate.to_json();
    assert!(encoded.contains("\"median_submit_ttft_ms\""));
    assert!(encoded.contains("\"p99_submit_ttft_ms\""));
}

#[test]
fn random_prompts_are_distinct_and_in_valid_vocab_range() {
    let prompts = build_deterministic_random_prompts(16, 64);
    assert_eq!(prompts.len(), 16);
    assert_ne!(prompts[0], prompts[1]);
    for p in &prompts {
        assert_eq!(p.len(), 64);
        assert!(p.iter().all(|&tok| (256..65_256).contains(&tok)));
    }

    let round0 = build_deterministic_random_prompts_seeded(8, 64, BENCHMARK_RANDOM_SEED);
    let round1 = build_deterministic_random_prompts_seeded(8, 64, BENCHMARK_RANDOM_SEED + 1_000);
    let round0_again = build_deterministic_random_prompts_seeded(8, 64, BENCHMARK_RANDOM_SEED);
    assert_eq!(round0, round0_again);
    for (p0, p1) in round0.iter().zip(&round1) {
        assert_ne!(p0, p1);
    }
}

#[test]
fn engram_lookback_window_spans_prompt_boundary_and_generated_tokens() {
    let slot_pool = SlotPool::new(1);
    let mut seq = ActiveSequence {
        request_id: 0,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![101, 102],
        prefilled_tokens: 2,
        computed_prompt_tokens: 2,
        cache_key_tokens: None,
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 2,
        last_token: 201,
        generated_tokens: vec![201, 202],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 8,
        reserved_pages: 0,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    // Initial prefill start (`chunk_start = 0`)
    assert_eq!(seq.lookback_window(0), [-1, -1, -1]);
    // Chunked prefill at offset 1 (`chunk_start = 1`)
    assert_eq!(seq.lookback_window(1), [-1, -1, 101]);
    // Decode step 1 (`pos = 2`, feeding `201`)
    assert_eq!(seq.lookback_window(2), [-1, 101, 102]);
    // Overlapped decode step 2 (`pos = 3`, feeding `202`)
    assert_eq!(seq.lookback_window(3), [101, 102, 201]);
    // Steady-state decode step 3 (`pos = 4`)
    seq.generated_tokens.push(203);
    assert_eq!(seq.lookback_window(4), [102, 201, 202]);
    assert_eq!(seq.lookback_window(5), [201, 202, 203]);
}

#[test]
fn ngram_drafter_uses_latest_longest_suffix_and_respects_width() {
    let config = SpeculativeConfig {
        method: SpeculativeMethod::Ngram,
        num_speculative_tokens: 3,
        prompt_lookup_min: 2,
        prompt_lookup_max: 4,
        ..SpeculativeConfig::default()
    };
    let history = [1, 2, 3, 4, 9, 1, 2, 3, 4, 8, 7, 1, 2, 3, 4];
    assert_eq!(ngram_draft_tokens(&history, &config), vec![8, 7, 1]);

    let no_match = [1, 2, 3, 4, 5, 6, 7, 8];
    assert!(ngram_draft_tokens(&no_match, &config).is_empty());
}

#[test]
fn decode_continues_for_all_respects_inflight_prefill_and_waiting() {
    let slot_pool = SlotPool::new(2);
    let now = Instant::now();
    let make_seq =
        |slot_pool: &SlotPool, prefilled: usize, generated: usize, target: usize| ActiveSequence {
            request_id: 0,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![10, 20, 30, 40],
            prefilled_tokens: prefilled,
            computed_prompt_tokens: prefilled,
            cache_key_tokens: None,
            multimodal: None,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: prefilled + generated.saturating_sub(1),
            last_token: 99,
            generated_tokens: vec![99; generated],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: target,
            reserved_pages: 0,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        };

    assert!(!decode_continues_for_all(&[], false, 0, false));

    // 1 generated out of 4: in_flight=0 -> 1+0+1=2 < 4 (true); in_flight=1 -> 1+1+1=3 < 4 (true);
    // in_flight=2 -> 1+2+1=4 < 4 (false, retires right after planned step).
    let mut active = vec![make_seq(&slot_pool, 4, 1, 4)];
    assert!(decode_continues_for_all(&active, false, 0, false));
    assert!(decode_continues_for_all(&active, false, 1, false));
    assert!(!decode_continues_for_all(&active, false, 2, false));

    // While prefill step is still in flight (`computed_prompt_tokens < prompt_len`),
    // APC blocks pre-promotion decode overlap, then re-enables steady-state overlap afterward.
    active[0].computed_prompt_tokens = 2;
    assert!(decode_continues_for_all(&active, false, 0, false));
    assert!(!decode_continues_for_all(&active, false, 0, true));
    active[0].computed_prompt_tokens = 4;
    assert!(decode_continues_for_all(&active, false, 0, true));

    // An admissible waiting request blocks overlap so prefill interleaving is not starved.
    assert!(!decode_continues_for_all(&active, true, 0, false));
    drop(active);

    // Partial prefill sequence in `active` blocks decode-only pre-publishing.
    let partial = vec![make_seq(&slot_pool, 2, 0, 4)];
    assert!(!decode_continues_for_all(&partial, false, 0, false));
}

#[test]
fn whole_request_kv_demand_excludes_unwritten_final_token() {
    // 512 prompt + 256 output: the 256th token is sampled but never written to KV.
    assert_eq!(request_kv_page_demand(512, 256, 16), 48);
    assert_eq!(request_kv_page_demand(512, 257, 16), 48);
    assert_eq!(request_kv_page_demand(512, 258, 16), 49);
    // Single-token output only needs the prompt pages.
    assert_eq!(request_kv_page_demand(17, 1, 16), 2);
    assert_eq!(request_kv_page_demand(16, 1, 16), 1);
    assert_eq!(request_kv_page_demand(512, 128, 128), 5);
    // Saturating arithmetic never wraps extreme usize lengths to zero.
    assert!(request_kv_page_demand(2, usize::MAX, 16) > 0);
}

#[test]
fn admission_reserves_whole_request_against_earlier_promises() {
    let slot_pool = SlotPool::new(2);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 10);
    let mut shadow_pt = vec![-1i32; 2 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let now = Instant::now();
    // Admitted with a 6-page promise; step through 2 prefill chunks (16 -> 32) then decode.
    let mut seq = ActiveSequence {
        request_id: 0,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![1; 32],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 16,
        last_token: 1,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 65,
        reserved_pages: request_kv_page_demand(32, 65, 16),
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };
    assert_eq!(seq.reserved_pages, 6);
    seq.ensure_kv_pages(16, 16, 8, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("first prefill chunk");
    let mut active = vec![seq];
    assert_eq!(kv_pool.available(), 9);
    assert_eq!(outstanding_reserved_pages(&active), 5);
    assert!(kv_demand_fits(kv_pool.available(), 5, 4));
    assert!(!kv_demand_fits(kv_pool.available(), 5, 5));

    active[0].prefilled_tokens = 32;
    active[0].current_seq_len = 32;
    active[0]
        .ensure_kv_pages(32, 16, 8, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("second prefill chunk");
    assert_eq!(kv_pool.available(), 8);
    assert_eq!(outstanding_reserved_pages(&active), 4);
    // 8 free pages minus 4 promised: a 4-page request fits, a 5-page one waits even
    // though its first chunk alone would fit.
    assert!(kv_demand_fits(kv_pool.available(), 4, 4));
    assert!(!kv_demand_fits(kv_pool.available(), 4, 5));

    // Growing within the promise never changes the unreserved headroom.
    active[0]
        .ensure_kv_pages(96, 16, 8, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("decode growth inside reservation");
    assert_eq!(kv_pool.available(), 4);
    assert_eq!(outstanding_reserved_pages(&active), 0);
    assert!(kv_demand_fits(kv_pool.available(), 0, 4));
    drop(active);
    assert_eq!(kv_pool.available(), 10);
}

#[test]
fn validate_request_kv_demand_rejects_empty_overflow_and_over_capacity() {
    // Exact boundary equality (8 pages == max_pages_per_seq == kv_capacity) is accepted.
    validate_request_kv_demand_with_limits([(64, 65)].into_iter(), 16, 8, 8)
        .expect("exact max_pages_per_seq and kv_capacity boundary fits");

    // Demand exceeding max_pages_per_seq is rejected even when kv_capacity is larger.
    let err_seq = validate_request_kv_demand_with_limits([(64, 66)].into_iter(), 16, 8, 64)
        .expect_err("exceeds max_pages_per_seq");
    assert!(err_seq.to_string().contains("max_pages_per_seq=8"));

    // Demand exceeding kv_capacity is rejected even when max_pages_per_seq is larger.
    let err_cap = validate_request_kv_demand_with_limits([(64, 66)].into_iter(), 16, 64, 8)
        .expect_err("exceeds num_kv_pages");
    assert!(err_cap.to_string().contains("num_kv_pages=8"));

    // Empty prompt anywhere in the batch is rejected pre-flight before poisoning the engine.
    let err_empty =
        validate_request_kv_demand_with_limits([(16, 4), (0, 4)].into_iter(), 16, 64, 64)
            .expect_err("empty prompt rejected");
    assert!(err_empty.to_string().contains("positive"));

    // Overflowing token sum is rejected instead of wrapping in release mode.
    let err_ovf = validate_request_kv_demand_with_limits([(2, usize::MAX)].into_iter(), 16, 64, 64)
        .expect_err("usize overflow rejected");
    assert!(err_ovf.to_string().contains("overflows"));
}

#[test]
fn inadmissible_waiting_request_keeps_overlap_open_until_retirement() {
    let slot_pool = SlotPool::new(2);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let mut shadow_pt = vec![-1i32; 2 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let now = Instant::now();

    let mut make_active = |request_id: usize| {
        let mut seq = ActiveSequence {
            request_id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; 16],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 16,
            computed_prompt_tokens: 16,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 16,
            last_token: 1,
            generated_tokens: vec![99],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 33, // demand = ceil((16 + 32) / 16) = 3 pages
            reserved_pages: request_kv_page_demand(16, 33, 16),
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        };
        seq.ensure_kv_pages(17, 16, 8, &kv_pool, &mut shadow_pt, &mut dirty)
            .expect("initial kv pages");
        seq
    };

    // Active seq 0 promises 3 pages (2 allocated, 1 outstanding); 5 unreserved pages remain.
    let mut active = vec![make_active(0)];
    let mut waiting = VecDeque::new();
    waiting.push_back(PendingRequest {
        request_id: 1,
        prompt_tokens: vec![1; 32],
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 65, // demand = 6 pages > 5 unreserved pages
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    });

    // Waiting request cannot fit yet -> waiting_admissible is false -> decode overlap stays on.
    let admissible_under_pressure =
        front_request_admissible_in_pools(&active, &waiting, &slot_pool, &kv_pool, None, 2, 16);
    assert!(!admissible_under_pressure);
    assert!(decode_continues_for_all(
        &active,
        admissible_under_pressure,
        0,
        false
    ));

    // Slot exhaustion also keeps waiting_admissible false even when KV pages fit.
    waiting[0].target_output_len = 17; // demand = ceil((32 + 16) / 16) = 3 pages <= 5
    active.push(make_active(2)); // consumes the 2nd slot; 8 - 6 = 2 unreserved pages
    assert_eq!(slot_pool.available(), 0);
    assert!(!front_request_admissible_in_pools(
        &active, &waiting, &slot_pool, &kv_pool, None, 2, 16
    ));

    // Retiring seq 2 frees both its slot and its 3-page reservation (5 unreserved >= 3 demand),
    // flipping waiting_admissible to true and halting decode overlap so prefill can interleave.
    active.pop();
    let admissible_after_retire =
        front_request_admissible_in_pools(&active, &waiting, &slot_pool, &kv_pool, None, 2, 16);
    assert!(admissible_after_retire);
    assert!(!decode_continues_for_all(
        &active,
        admissible_after_retire,
        0,
        false
    ));
}

#[test]
fn apc_admission_reservation_protects_evictable_headroom_and_shares_pinned_prefixes() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 6);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("tree");
    let mut shadow_pt = vec![-1i32; 4 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let now = Instant::now();

    // Populate a 2-page cached prefix [7; 32] (unpinned, evictable_kv_pages = 2, free = 4).
    let cached_prompt = vec![7i32; 32];
    let p0 = kv_pool.allocate(1).expect("p0");
    let p1 = kv_pool.allocate(1).expect("p1");
    let warm_lease = tree
        .extend_prefix(
            tree.match_prefix_bounded(&[], 0),
            &cached_prompt,
            vec![p0, p1],
        )
        .expect("insert warm prefix");
    drop(warm_lease);
    assert_eq!(kv_pool.available(), 4);
    assert_eq!(tree.evictable_kv_pages(), 2);

    // Seq A (disjoint prompt, 16 tok + 65 out => demand 5 pages) allocates 1 page so far,
    // leaving 4 outstanding reserved pages. Reclaimable = 4 free + 2 evictable = 6 >= 5!
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut seq_a = admit_request_into_sequence(
        PendingRequest {
            request_id: 1,
            prompt_tokens: vec![9; 16],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 65,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
        slot_pool.allocate().expect("slot a"),
        5,
        8,
        Some(&mut tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("admit seq a");
    let mut evictions = 0u64;
    seq_a
        .ensure_kv_pages_with_cache(
            16,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("seq a first page");
    let mut active = vec![seq_a];
    assert_eq!(kv_pool.available(), 3);
    assert_eq!(tree.evictable_kv_pages(), 2);
    assert_eq!(outstanding_reserved_pages(&active), 4);

    // Candidate B hits the 2 unpinned cached pages (32 + 16 + 1 out => demand 3 pages,
    // matched 2 pages, extra_demand 1 page). Pinning those 2 unpinned pages would drop
    // reclaimable headroom from 5 to 3 < 4 outstanding reserved + 1 extra = 5 -> MUST WAIT!
    let mut prompt_b = cached_prompt.clone();
    prompt_b.extend_from_slice(&[8; 16]);
    let mut waiting = VecDeque::new();
    waiting.push_back(PendingRequest {
        request_id: 2,
        prompt_tokens: prompt_b.clone(),
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 1,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    });
    assert!(!front_request_admissible_in_pools(
        &active,
        &waiting,
        &slot_pool,
        &kv_pool,
        Some(&tree),
        4,
        16,
    ));

    // Seq A grows across its remaining 4 reserved pages (total 5 pages = 80 tokens), evicting
    // 1 of the 2 unpinned cached nodes on demand while leaving the root node cached; then a
    // 6th page (96 tokens) evicts the remaining cached root node!
    active[0]
        .ensure_kv_pages_with_cache(
            80,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("seq a full decode growth");
    assert_eq!(evictions, 1);
    assert_eq!(kv_pool.available(), 0);
    assert_eq!(tree.cached_kv_pages(), 1);
    active[0]
        .ensure_kv_pages_with_cache(
            96,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("seq a sixth page evicts remaining root");
    assert_eq!(evictions, 2);
    assert_eq!(kv_pool.available(), 0);
    assert_eq!(tree.cached_kv_pages(), 0);
    active.clear();
    assert_eq!(kv_pool.available(), 6);

    // Now admit two concurrent requests sharing a pinned prefix: the 2nd sees newly_pinned = 0!
    let p0 = kv_pool.allocate(1).expect("p0");
    let p1 = kv_pool.allocate(1).expect("p1");
    let warm2 = tree
        .extend_prefix(
            tree.match_prefix_bounded(&[], 0),
            &cached_prompt,
            vec![p0, p1],
        )
        .expect("reinsert prefix");
    drop(warm2);
    let req_b1 = waiting.pop_front().expect("b1");
    let (demand_b1, cached_b1, extra_b1, reclaimable_b1) =
        peek_request_admission(&req_b1.prompt_tokens, 1, 16, &kv_pool, Some(&tree));
    assert_eq!(
        (demand_b1, cached_b1, extra_b1, reclaimable_b1),
        (3, 32, 1, 4)
    );
    let mut seq_b1 = admit_request_into_sequence(
        req_b1,
        slot_pool.allocate().expect("slot b1"),
        demand_b1,
        8,
        Some(&mut tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("admit b1");
    seq_b1
        .ensure_kv_pages_with_cache(
            48,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("b1 suffix page");
    active.push(seq_b1);
    assert_eq!(outstanding_reserved_pages(&active), 0);
    // Cached 2 pages are already pinned by b1 (`newly_pinned_pages == 0`), 3 pages remain free,
    // and b2 only needs 1 extra suffix page -> admissible concurrently!
    waiting.push_back(PendingRequest {
        request_id: 3,
        prompt_tokens: prompt_b,
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 17, // demand = ceil((48 + 16)/16) = 4, matched = 2, extra = 2 <= 3
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    });
    assert!(front_request_admissible_in_pools(
        &active,
        &waiting,
        &slot_pool,
        &kv_pool,
        Some(&tree),
        4,
        16,
    ));
}

#[test]
fn duplicate_cold_promotion_canonicalizes_pages_and_hybrid_checkpoints_roundtrip() {
    // 1) Duplicate cold promotion (across two incremental chunks 0..16 then 16..40)
    //    canonicalizes the 2nd sequence's page_ids + shadow_pt and returns duplicate pages.
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("tree");
    let mut shadow_pt = vec![-1i32; 4 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let now = Instant::now();
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;

    let shared_prompt = vec![42i32; 40]; // 2 full 16-token nodes + 8-token tail (3 pages)
    let mut active = Vec::new();
    for request_id in 0..2 {
        let mut seq = admit_request_into_sequence(
            PendingRequest {
                request_id,
                prompt_tokens: shared_prompt.clone(),
                cache_key_tokens: None,
                multimodal: None,
                target_output_len: 8,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: now,
                submit_time: now,
            },
            slot_pool.allocate().expect("slot"),
            3,
            8,
            Some(&mut tree),
            false,
            &mut queries,
            &mut hits,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("admit cold");
        seq.prefilled_tokens = 16;
        seq.current_seq_len = 16;
        seq.ensure_kv_pages_with_cache(
            16,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("alloc chunk 1 page");
        active.push(seq);
    }
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        false,
        false,
        1,
        8,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote chunk 1");
    assert_eq!(kv_pool.available(), 15); // 1 canonical page shared across both sequences!

    for seq in &mut active {
        seq.prefilled_tokens = 40;
        seq.current_seq_len = 40;
        seq.ensure_kv_pages_with_cache(
            40,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("alloc chunk 2 pages");
    }
    assert_eq!(kv_pool.available(), 11); // 15 - 4 = 11
    dirty = EMPTY_DIRTY_PT_SLOTS;
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        false,
        false,
        1,
        8,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote duplicate batch chunk 2");
    // Duplicate 2nd prefix page from active[1] was freed immediately back to kv_pool!
    assert_eq!(kv_pool.available(), 12);
    assert_eq!(active[0].page_ids[..2], active[1].page_ids[..2]);
    let slot1 = active[1].slot_lease.id() as usize;
    assert_eq!(
        &shadow_pt[slot1 * 8..slot1 * 8 + 2],
        &active[0].page_ids[..2]
    );
    assert!(dirty.is_dirty(0, slot1));
    active.clear();
    assert_eq!(kv_pool.available(), 14); // 2 prefix pages stay cached in `tree`
    assert_eq!(tree.evictable_kv_pages(), 2);

    // 2) Hybrid recurrent checkpointing (`pages_per_node = 4`, `16` tok/page -> `64` tok/node):
    let kv_hybrid = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, 4);
    let mut hybrid_tree = PrefixTree::with_pages_per_node(64, 4).expect("hybrid tree");
    let mut hybrid_pt = vec![-1i32; 4 * 16];
    let mut hybrid_dirty = EMPTY_DIRTY_PT_SLOTS;
    let hybrid_prompt: Vec<i32> = (0..140).map(|i| 300 + i).collect(); // 2 full 64-tok nodes + 12 tail
    let mut h_seq = admit_request_into_sequence(
        PendingRequest {
            request_id: 10,
            prompt_tokens: hybrid_prompt.clone(),
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
        slot_pool.allocate().expect("h slot"),
        9,
        16,
        Some(&mut hybrid_tree),
        true,
        &mut queries,
        &mut hits,
        &mut hybrid_pt,
        &mut hybrid_dirty,
    )
    .expect("admit hybrid cold");
    assert_eq!(h_seq.restore_checkpoint_id, -1);
    h_seq.prefilled_tokens = 140;
    h_seq.current_seq_len = 140;
    h_seq
        .ensure_kv_pages_with_cache(
            140,
            16,
            16,
            &kv_hybrid,
            Some(&mut hybrid_tree),
            &mut evictions,
            None,
            &mut hybrid_pt,
            &mut hybrid_dirty,
        )
        .expect("alloc 9 hybrid pages");
    let ckpt_64 = ckpt_pool.allocate(1).expect("ckpt 64");
    let ckpt_128 = ckpt_pool.allocate(1).expect("ckpt 128");
    let expected_ckpt_128_id = ckpt_128.ids()[0];
    h_seq.pending_checkpoints.push((64, ckpt_64));
    h_seq.pending_checkpoints.push((128, ckpt_128));
    let mut h_active = vec![h_seq];
    promote_completed_prefixes_in_batch(
        &mut h_active,
        Some(&mut hybrid_tree),
        true,
        false,
        4,
        16,
        None,
        &mut hybrid_pt,
        &mut hybrid_dirty,
    )
    .expect("promote hybrid");
    assert!(h_active[0].pending_checkpoints.is_empty());
    assert_eq!(h_active[0].kv_leases.len(), 1); // 9 - 8 promoted = 1 tail page
    h_active.clear();
    assert_eq!(kv_hybrid.available(), 8); // 8 pages cached in 2 nodes
    assert_eq!(ckpt_pool.available(), 2); // 2 recurrent checkpoints cached in 2 nodes

    // Warm hit on the same 140-token prompt reuses 128 tokens (8 KV pages) and restores
    // `expected_ckpt_128_id` for the remaining 12-token suffix chunk!
    let h_warm = admit_request_into_sequence(
        PendingRequest {
            request_id: 11,
            prompt_tokens: hybrid_prompt,
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
        slot_pool.allocate().expect("h warm slot"),
        9,
        16,
        Some(&mut hybrid_tree),
        true,
        &mut queries,
        &mut hits,
        &mut hybrid_pt,
        &mut hybrid_dirty,
    )
    .expect("admit hybrid warm");
    assert_eq!(h_warm.cached_prefix_tokens, 128);
    assert_eq!(h_warm.prefilled_tokens, 128);
    assert_eq!(h_warm.page_ids.len(), 8);
    assert_eq!(h_warm.restore_checkpoint_id, expected_ckpt_128_id);
    drop(h_warm);
    assert_eq!(hybrid_tree.evict_lru(2), 2);
    assert_eq!(kv_hybrid.available(), 16);
    assert_eq!(ckpt_pool.available(), 4);
}

#[test]
fn rewind_rejected_suffix_pages_reclaims_exclusive_pages_after_prefix_promotion() {
    let slot_pool = SlotPool::new(2);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("prefix tree");
    let mut shadow_pt = vec![99i32; 2 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    let now = Instant::now();

    // Cold 30-token prompt: 1 full 16-token prefix node + 14-token tail (2 KV pages total).
    let prompt: Vec<i32> = (0..30).map(|i| 500 + i).collect();
    let mut seq = admit_request_into_sequence(
        PendingRequest {
            request_id: 21,
            prompt_tokens: prompt,
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 16,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
        slot_pool.allocate().expect("slot"),
        4,
        8,
        Some(&mut tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("admit cold sequence");
    assert_eq!(seq.cached_prefix_tokens, 0);

    seq.prefilled_tokens = 30;
    seq.current_seq_len = 30;
    seq.ensure_kv_pages_with_cache(
        30,
        16,
        8,
        &kv_pool,
        Some(&mut tree),
        &mut evictions,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("alloc 2 prompt pages");
    assert_eq!(kv_pool.available(), 6);

    let mut active = vec![seq];
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        false,
        false,
        1,
        8,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote 16-token prefix node");
    // Node 0 moved from `kv_leases` into `prefix_lease`, while `cached_prefix_tokens` stays 0.
    assert_eq!(active[0].cached_prefix_tokens, 0);
    assert_eq!(
        active[0].prefix_lease.as_ref().unwrap().block_ids().len(),
        1
    );
    assert_eq!(active[0].kv_leases.len(), 1);
    assert_eq!(active[0].page_ids.len(), 2);

    // Speculative verify stages 5 tokens (1 anchor + 4 drafts) up to seq_len = 35 -> 3 pages.
    active[0]
        .ensure_kv_pages_with_cache(
            35,
            16,
            8,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("alloc 3rd page for cross-boundary draft");
    assert_eq!(kv_pool.available(), 5);
    assert_eq!(active[0].kv_leases.len(), 2);
    assert_eq!(active[0].page_ids.len(), 3);

    // Reject drafts back to verified_len = 31 (still within 2 pages: `31.div_ceil(16) == 2`).
    dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 8, 99);
    rewind_rejected_suffix_pages(&mut active[0], 31, None, &mut page_table).expect("rewind");
    let prefix_pages = active[0].prefix_lease.as_ref().unwrap().block_ids().len();
    assert_eq!(active[0].page_ids.len(), 2);
    assert_eq!(active[0].kv_leases.len(), 1);
    assert_eq!(
        active[0].page_ids.len(),
        prefix_pages + active[0].kv_leases.len()
    );
    // The rejected 3rd page must be returned to `kv_pool` immediately, not leaked until EOS.
    assert_eq!(kv_pool.available(), 6);
    let slot = active[0].slot_lease.id() as usize;
    assert_eq!(shadow_pt[slot * 8 + 2], 99);
    assert!(dirty.is_dirty(0, slot));
}

#[test]
fn promote_completed_prefixes_holds_incomplete_mtp_chunk_boundary_until_next_chunk() {
    let slot_pool = SlotPool::new(2);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, 4);
    let mut tree = PrefixTree::with_pages_per_node(64, 4).expect("hybrid tree");
    let mut shadow_pt = vec![-1i32; 2 * 16];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    let now = Instant::now();

    let prompt: Vec<i32> = (0..128).map(|i| 900 + i).collect();
    let mut seq = admit_request_into_sequence(
        PendingRequest {
            request_id: 31,
            prompt_tokens: prompt,
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
        slot_pool.allocate().expect("slot"),
        8,
        16,
        Some(&mut tree),
        true,
        &mut queries,
        &mut hits,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("admit mtp sequence");

    // Chunk 1 computes `0..64` (`prefilled_tokens < prompt_tokens.len()`): MTP KV at pos 63
    // is deferred until Chunk 2 provides `prompt[64]`, so node 0 must NOT be promoted yet.
    seq.prefilled_tokens = 64;
    seq.current_seq_len = 64;
    seq.ensure_kv_pages_with_cache(
        64,
        16,
        16,
        &kv_pool,
        Some(&mut tree),
        &mut evictions,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("alloc chunk 1 pages");
    seq.pending_checkpoints
        .push((64, ckpt_pool.allocate(1).expect("ckpt 64")));
    let mut active = vec![seq];
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        true,
        true,
        4,
        16,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("hold incomplete mtp chunk");
    assert_eq!(active[0].prefix_lease.as_ref().unwrap().matched_nodes(), 0);
    assert_eq!(active[0].kv_leases.len(), 4);
    assert_eq!(active[0].pending_checkpoints.len(), 1);

    // Chunk 2 completes `64..128` (`prefilled_tokens == prompt_tokens.len()`): both nodes
    // (`0..64` and `64..128`) now have complete MTP KV and promote cleanly.
    active[0].prefilled_tokens = 128;
    active[0].current_seq_len = 128;
    active[0]
        .ensure_kv_pages_with_cache(
            128,
            16,
            16,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            None,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("alloc chunk 2 pages");
    active[0]
        .pending_checkpoints
        .push((128, ckpt_pool.allocate(1).expect("ckpt 128")));
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        true,
        true,
        4,
        16,
        None,
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote completed mtp prompt");
    assert_eq!(active[0].prefix_lease.as_ref().unwrap().matched_nodes(), 2);
    assert!(active[0].kv_leases.is_empty());
    assert!(active[0].pending_checkpoints.is_empty());
}

#[test]
fn provenance_collects_xengine_env_overrides_and_redacts_secrets() {
    let overrides = collect_xengine_env_overrides([
        ("PATH", "/usr/bin"),
        ("XENGINE_P2P_MODE", "auto"),
        ("XENGINE_NUM_SPEC_TOKENS", "5"),
        ("XENGINE_REQUIRE_SM120_EXP", "1"),
        ("XENGINE_API_KEY", "sk-live-secret"),
        ("XENGINE_SECRET_KEY", "sk-secondary"),
        ("XENGINE_PASSWORD", "pw-123"),
        ("XENGINE_CUSTOM_TOKEN", "tok-123"),
    ]);
    assert_eq!(overrides.len(), 7);
    assert_eq!(
        overrides.get("XENGINE_P2P_MODE").map(String::as_str),
        Some("auto")
    );
    assert_eq!(
        overrides.get("XENGINE_NUM_SPEC_TOKENS").map(String::as_str),
        Some("5")
    );
    for secret_key in [
        "XENGINE_API_KEY",
        "XENGINE_SECRET_KEY",
        "XENGINE_PASSWORD",
        "XENGINE_CUSTOM_TOKEN",
    ] {
        assert_eq!(
            overrides.get(secret_key).map(String::as_str),
            Some("[REDACTED]"),
            "{secret_key} must be redacted"
        );
    }

    let prov = BenchmarkProvenance {
        git_commit: "deadbeef".to_owned(),
        nvidia_driver_version: "595.99.02".to_owned(),
        gpu_graphics_clocks_mhz: vec![2400],
        gpu_mem_clocks_mhz: vec![14000],
        seed: 42,
        repeats: 3,
        warmup_prompts: 16,
        max_step_tokens: 4096,
        max_prefill_chunk: 2048,
        env_overrides: overrides,
    };
    let json = prov.to_json();
    assert!(json.contains("\"env_overrides\": {"));
    assert!(json.contains("\"XENGINE_P2P_MODE\": \"auto\""));
    assert!(json.contains("\"XENGINE_API_KEY\": \"[REDACTED]\""));
    assert!(!json.contains("sk-live-secret"));
}

#[test]
fn sampling_params_step_seed_is_deterministic_and_suppresses_spec_drafts() {
    let greedy = SamplingParams::default();
    assert!(!greedy.is_stochastic());
    let stochastic = SamplingParams {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 40,
        seed: 42,
        ..SamplingParams::default()
    };
    assert!(stochastic.is_stochastic());
    assert!(!stochastic.has_penalty());
    assert!(stochastic.needs_sampler());
    let penalized_greedy = SamplingParams {
        presence_penalty: 0.5,
        ..SamplingParams::default()
    };
    assert!(!penalized_greedy.is_stochastic());
    assert!(penalized_greedy.has_penalty());
    assert!(penalized_greedy.needs_sampler());
    assert_eq!(stochastic.step_seed(0), stochastic.step_seed(0));
    assert_ne!(stochastic.step_seed(0), stochastic.step_seed(1));
    assert_ne!(stochastic.step_seed(1), stochastic.step_seed(2));

    let slot_pool = SlotPool::new(2);
    let now = Instant::now();
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![1, 2, 3],
        prefilled_tokens: 3,
        computed_prompt_tokens: 3,
        cache_key_tokens: None,
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 3,
        last_token: 3,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: vec![10, 11],
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: stochastic,
        constraint: None,
        target_output_len: 8,
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };
    let spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        ..SpeculativeConfig::default()
    };
    seq.refresh_draft_tokens(&[100, 101, 102], &spec);
    assert!(
        seq.pending_draft_tokens.is_empty(),
        "stochastic requests must suppress speculative draft submission when disabled"
    );

    let spec_stochastic = SpeculativeConfig {
        allow_stochastic_verify: true,
        ..spec.clone()
    };
    seq.refresh_draft_tokens(&[100, 101, 102], &spec_stochastic);
    assert_eq!(
        seq.pending_draft_tokens,
        vec![100, 101, 102],
        "stochastic requests without penalties/constraints must preserve drafts when enabled"
    );
    seq.sampling.presence_penalty = 0.5;
    seq.refresh_draft_tokens(&[100, 101, 102], &spec_stochastic);
    assert!(
        seq.pending_draft_tokens.is_empty(),
        "penalties must still suppress speculative draft submission"
    );

    seq.sampling = greedy;
    seq.refresh_draft_tokens(&[100, 101, 102], &spec);
    assert_eq!(seq.pending_draft_tokens, vec![100, 101, 102]);

    // `-2` device-resident draft sentinel is preserved while `-1` padding is filtered out
    seq.refresh_draft_tokens(&[-2, -2, -1], &spec);
    assert_eq!(seq.pending_draft_tokens, vec![-2, -2]);
}

#[test]
fn srpt_prefers_shorter_and_apc_hit_requests_over_cold_long_prompt() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 64);
    let tree = PrefixTree::with_pages_per_node(16, 1).expect("prefix tree");

    // Populate APC with a 48-token prefix (3 blocks of 16).
    let shared_prefix: Vec<i32> = (100..148).collect();
    let leases: Vec<BlockLease> = (0..3).map(|_| kv_pool.allocate(1).expect("page")).collect();
    let empty_lease = tree.match_prefix(&shared_prefix);
    let _pinned = tree
        .extend_prefix(empty_lease, &shared_prefix, leases)
        .expect("extend prefix");

    let now = Instant::now();
    // Request 1: cold 64-token prompt (64 uncached).
    let cold_long = PendingRequest {
        request_id: 1,
        prompt_tokens: (1..=64).collect(),
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };
    // Request 2: cold 32-token prompt (32 uncached).
    let cold_mid = PendingRequest {
        request_id: 2,
        prompt_tokens: (1000..1032).collect(),
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };
    // Request 3: 56-token prompt hitting 48 cached tokens -> only 8 uncached tokens!
    let mut apc_hit_prompt = shared_prefix.clone();
    apc_hit_prompt.extend(500..508);
    let apc_hit = PendingRequest {
        request_id: 3,
        prompt_tokens: apc_hit_prompt,
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: now,
        submit_time: now,
    };

    let waiting = VecDeque::from([cold_long, cold_mid, apc_hit]);
    let policy = PrefillSchedulingPolicy::default();

    // SRPT must pick request 3 (index 2, 8 uncached tokens) even though its raw prompt (56)
    // is longer than request 2 (32).
    let sel = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_pool,
        Some(&tree),
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    )
    .expect("candidate");
    assert_eq!(sel.index, 2);
    assert_eq!(sel.cached_tokens, 48);

    // FIFO policy still picks index 0.
    let sel_fifo = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_pool,
        Some(&tree),
        4,
        16,
        0,
        1,
        PrefillSchedulingPolicy::fifo(),
        false,
        now,
        None,
    )
    .expect("fifo candidate");
    assert_eq!(sel_fifo.index, 0);
}

#[test]
fn srpt_tie_breaks_equal_uncached_lengths_in_fifo_order() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 32);
    let t0 = Instant::now();
    let t1 = t0 + std::time::Duration::from_millis(5);
    let waiting = VecDeque::from([
        PendingRequest {
            request_id: 10,
            prompt_tokens: vec![1; 32],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t0,
            submit_time: t0,
        },
        PendingRequest {
            request_id: 11,
            prompt_tokens: vec![2; 32],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 4,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t1,
            submit_time: t1,
        },
    ]);
    let sel = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_pool,
        None,
        4,
        16,
        0,
        1,
        PrefillSchedulingPolicy::default(),
        false,
        t1,
        None,
    )
    .expect("candidate");
    assert_eq!(sel.index, 0);
}

#[test]
fn starvation_cap_promotes_aged_request_and_holds_kv_until_it_fits() {
    let slot_pool = SlotPool::new(4);
    let now = Instant::now();
    let aged_submit = now - std::time::Duration::from_secs(65);
    let waiting = VecDeque::from([
        // Aged long request: needs 4 pages (64 tokens / 16).
        PendingRequest {
            request_id: 1,
            prompt_tokens: vec![1; 64],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: aged_submit,
            submit_time: aged_submit,
        },
        // Fresh short request: needs 1 page (8 tokens / 16).
        PendingRequest {
            request_id: 2,
            prompt_tokens: vec![2; 8],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: now,
            submit_time: now,
        },
    ]);
    let policy = PrefillSchedulingPolicy {
        srpt_enabled: true,
        starvation_cap_ms: 60_000,
        ..PrefillSchedulingPolicy::default()
    };

    // Case A: KV pool has 8 pages -> aged request fits and preempts the shorter request.
    let kv_plenty = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let sel = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_plenty,
        None,
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    )
    .expect("starved candidate");
    assert_eq!(sel.index, 0, "aged request must preempt SRPT");

    // Case B: KV pool has only 2 pages -> aged request (needs 4) cannot fit yet.
    // Admission must hold (return None) rather than letting the short request starve it further.
    let kv_tight = BlockPool::new(CacheGroupKind::GlobalAndIndex, 2);
    let held = select_next_waiting_candidate(
        &[],
        &waiting,
        &slot_pool,
        &kv_tight,
        None,
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    );
    assert!(
        held.is_none(),
        "must hold admission while starved request waits for KV pages to drain"
    );

    // Case C: If the long request is NOT starved yet, the shorter request that fits in 2 pages
    // can bypass KV head-of-line blocking.
    let mut fresh_waiting = waiting;
    fresh_waiting[0].submit_time = now;
    let bypass = select_next_waiting_candidate(
        &[],
        &fresh_waiting,
        &slot_pool,
        &kv_tight,
        None,
        4,
        16,
        0,
        1,
        policy,
        false,
        now,
        None,
    )
    .expect("short request bypass");
    assert_eq!(bypass.index, 1);

    // Case D: 10% Loading Area reserve (e.g., 2 pages reserved out of 2 free pages) prevents
    // regular admission from consuming the DRAM reload reserve.
    let blocked_by_loading_area = select_next_waiting_candidate(
        &[],
        &fresh_waiting,
        &slot_pool,
        &kv_tight,
        None,
        4,
        16,
        2,
        1,
        policy,
        false,
        now,
        None,
    );
    assert!(
        blocked_by_loading_area.is_none(),
        "regular admission must never consume the reserved HBM Loading Area"
    );
}

#[test]
fn dynamic_mixed_step_budget_ramps_linearly_between_backlog_thresholds() {
    let policy = PrefillSchedulingPolicy {
        srpt_enabled: true,
        starvation_cap_ms: 60_000,
        dynamic_budget_enabled: true,
        backlog_low_tokens: 2000,
        backlog_high_tokens: 10000,
        max_consecutive_prefills: 1,
        ..PrefillSchedulingPolicy::default()
    };
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 0, policy),
        2048
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 2000, policy),
        2048
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 6000, policy),
        3072
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 10000, policy),
        4096
    );
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 50000, policy),
        4096
    );

    let fixed = PrefillSchedulingPolicy::fifo();
    assert_eq!(
        compute_dynamic_mixed_step_budget(2048, 4096, 50000, fixed),
        2048
    );
}

#[test]
fn ordered_partial_prefill_indices_uses_srpt_with_starvation_promotion() {
    let slot_pool = SlotPool::new(4);
    let now = Instant::now();
    let mk_seq =
        |request_id: usize, prompt_len: usize, prefilled: usize, submit: Instant| ActiveSequence {
            request_id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; prompt_len],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: prefilled,
            computed_prompt_tokens: prefilled,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: prefilled,
            last_token: 1,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 4,
            reserved_pages: 1,
            permit_time: submit,
            submit_time: submit,
            first_token_time: None,
            last_token_time: None,
        };
    let active = vec![
        mk_seq(1, 1000, 100, now), // 900 remaining
        mk_seq(2, 500, 300, now),  // 200 remaining
        mk_seq(3, 4000, 100, now - std::time::Duration::from_secs(70)), // 3900 remaining, STARVED
        mk_seq(4, 128, 128, now),  // prompt-complete (excluded)
    ];
    let order = ordered_partial_prefill_indices(&active, PrefillSchedulingPolicy::default(), now);
    assert_eq!(order, vec![2, 1, 0]);
}

#[test]
fn kpool_chunk_align_keeps_non_final_chunks_multiple_of_4_and_allows_unaligned_tail() {
    // Non-final chunk with odd mixed budget (19 tokens) rounds down to 16 (multiple of 4).
    assert_eq!(
        prefill_chunk_range_aligned(50, 0, 19, 2048, 4),
        Some((0, 16))
    );
    // Subsequent chunk with budget 19 advances to 32 (still multiple of 4).
    assert_eq!(
        prefill_chunk_range_aligned(50, 16, 19, 2048, 4),
        Some((16, 32))
    );
    // Final chunk reaches prompt_len=50 exactly even though 50 % 4 != 0.
    assert_eq!(
        prefill_chunk_range_aligned(50, 32, 19, 2048, 4),
        Some((32, 50))
    );
    // Tiny leftover mixed budget (< 4) for a non-final chunk defers rather than splitting a kpool group.
    assert_eq!(prefill_chunk_range_aligned(50, 16, 3, 2048, 4), None);
}

#[test]
fn pp_1f1b_cohorts_ready_requires_four_prompt_complete_sequences_with_headroom() {
    let slot_pool = SlotPool::new(8);
    let now = std::time::Instant::now();
    let mk =
        |prompt_len: usize, prefilled: usize, generated: usize, target_out: usize| ActiveSequence {
            request_id: 1,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; prompt_len],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: prefilled,
            computed_prompt_tokens: prefilled,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: prefilled + generated,
            last_token: 1,
            generated_tokens: vec![2; generated],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: target_out,
            reserved_pages: 1,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        };

    let ready = vec![
        mk(16, 16, 0, 4),
        mk(16, 16, 1, 4),
        mk(16, 16, 2, 4),
        mk(16, 16, 0, 4),
    ];
    assert!(pp_1f1b_cohorts_ready(&ready, 2, 128, false));
    assert!(pp_1f1b_cohorts_ready(&ready, 2, 128, true));
    assert!(!pp_1f1b_cohorts_ready(&ready[..3], 2, 128, false));

    let near_eos = vec![
        mk(16, 16, 3, 4),
        mk(16, 16, 0, 4),
        mk(16, 16, 0, 4),
        mk(16, 16, 0, 4),
    ];
    assert!(!pp_1f1b_cohorts_ready(&near_eos, 2, 128, false));
}

#[test]
fn adaptive_pure_prefill_chunk_bursts_only_without_active_decodes_and_preserves_small_caps() {
    assert_eq!(effective_prefill_chunk_cap(0, 1, 2048, 8192), 8192);
    assert_eq!(effective_prefill_chunk_cap(0, 1, 2048, 4096), 4096);
    assert_eq!(effective_prefill_chunk_cap(0, 2, 2048, 4096), 2048);
    assert_eq!(effective_prefill_chunk_cap(1, 1, 2048, 8192), 2048);
    assert_eq!(effective_prefill_chunk_cap(0, 1, 24, 8192), 24);
    assert_eq!(
        effective_prefill_chunk_cap(0, 1, usize::MAX, 8192),
        usize::MAX
    );
}

struct DummyConstraint;

impl TokenConstraint for DummyConstraint {
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        if let Some(first) = bitmask.first_mut() {
            *first = 1;
        }
        true
    }

    fn advance(&mut self, _token_id: u32) {}
}

#[test]
fn decode_mask_scratch_resets_sparse_rows_and_preserves_unmasked_rows() {
    struct Declined;
    impl TokenConstraint for Declined {
        fn fill_allowed_mask(&self, bits: &mut [u32]) -> bool {
            bits.fill(u32::MAX);
            false
        }
        fn advance(&mut self, _: u32) {}
    }

    let layout = xe_shm::ShmLayout::compute(xe_wire::ShmGeometry {
        world_size: 1,
        max_seqs: 2,
        max_step_tokens: 2,
        max_decoder_rows: 2,
        max_pages_per_seq: 1,
        page_block_tokens: 64,
        spec_verify_width: 1,
    })
    .unwrap();
    let name = format!("xe_decode_mask_{}", std::process::id());
    let mut arena = xe_shm::SharedMemoryArena::create(&name, layout.total_bytes).unwrap();
    arena.unlink_now().unwrap();
    arena.initialize(&layout).unwrap();
    let mut scratch = Vec::new();
    for slot in [0, 1, 0] {
        let mut plan = arena.plan_slot_mut(&layout, slot).unwrap();
        plan.logit_mask_bits_mut().unwrap().fill(42);
        assert!(!stage_decode_mask(&mut plan, 0, &Declined, &mut scratch).unwrap());
        assert!(stage_decode_mask(&mut plan, 1, &DummyConstraint, &mut scratch).unwrap());
        let bits = plan.logit_mask_bits_mut().unwrap();
        assert!(bits[..LOGIT_MASK_WORDS].iter().all(|&b| b == 42));
        assert_eq!(bits[LOGIT_MASK_WORDS], 1);
        assert!(bits[LOGIT_MASK_WORDS + 1..].iter().all(|&b| b == 0));
    }
}

#[test]
fn token_constraint_disables_decode_overlap_and_pp_1f1b_pipelining() {
    let slot_pool = SlotPool::new(8);
    let now = Instant::now();
    let mk = |constrained: bool| ActiveSequence {
        request_id: 1,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![1; 16],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 16,
        last_token: 1,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        target_output_len: 8,
        sampling: SamplingParams::default(),
        constraint: constrained.then(|| Box::new(DummyConstraint) as Box<dyn TokenConstraint>),
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };

    let unconstrained = vec![mk(false), mk(false), mk(false), mk(false)];
    assert!(decode_continues_for_all(&unconstrained, false, 0, false));
    assert!(pp_1f1b_cohorts_ready(&unconstrained, 2, 128, false));

    let mixed_constrained = vec![mk(false), mk(true), mk(false), mk(false)];
    assert!(!decode_continues_for_all(
        &mixed_constrained,
        false,
        0,
        false
    ));
    assert!(!pp_1f1b_cohorts_ready(&mixed_constrained, 2, 128, false));
}

#[test]
fn optimistic_admission_and_lifo_decode_preemption_preserves_tokens_constraint_and_ledger_conservation()
 {
    let page_block = 16usize;
    let max_pages_per_seq = 16usize;
    let kv_capacity = 6usize;
    let dummy_page = kv_capacity as i32;

    // Conservative reserves full worst-case `(16 + 127) / 16 = 9` pages; optimistic reserves
    // only `prompt_pages + 1 headroom page = 2` pages so multiple high-max_tokens agents admit.
    assert_eq!(request_kv_admission_demand(16, 128, page_block, false), 9);
    assert_eq!(request_kv_admission_demand(16, 128, page_block, true), 2);

    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; 4 * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut slot_to_active = vec![usize::MAX; 4];
    let t0 = Instant::now();

    let mut waiting = VecDeque::from([
        PendingRequest {
            request_id: 101,
            prompt_tokens: vec![10; 16],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t0,
            submit_time: t0,
        },
        PendingRequest {
            request_id: 102,
            prompt_tokens: vec![20; 16],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: None,
            permit_time: t0 + std::time::Duration::from_millis(5),
            submit_time: t0 + std::time::Duration::from_millis(5),
        },
        PendingRequest {
            request_id: 103,
            prompt_tokens: vec![30; 16],
            cache_key_tokens: None,
            multimodal: None,
            target_output_len: 128,
            sampling: SamplingParams::default(),
            constraint: Some(Box::new(DummyConstraint) as Box<dyn TokenConstraint>),
            permit_time: t0 + std::time::Duration::from_millis(10),
            submit_time: t0 + std::time::Duration::from_millis(10),
        },
    ]);

    // Conservative mode admits 0 requests into a 6-page pool; optimistic admits all 3!
    assert!(
        select_next_waiting_candidate(
            &[],
            &waiting,
            &slot_pool,
            &kv_pool,
            None,
            4,
            page_block,
            0,
            1,
            PrefillSchedulingPolicy::fifo(),
            false,
            t0,
            None,
        )
        .is_none()
    );

    let mut active = Vec::new();
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    while let Some(sel) = select_next_waiting_candidate(
        &active,
        &waiting,
        &slot_pool,
        &kv_pool,
        None,
        4,
        page_block,
        0,
        1,
        PrefillSchedulingPolicy::fifo(),
        true,
        t0,
        None,
    ) {
        let req = waiting.remove(sel.index).expect("selected waiting");
        let slot_lease = slot_pool.allocate().expect("slot");
        let slot_id = slot_lease.id() as usize;
        let mut seq = admit_request_into_sequence(
            req,
            slot_lease,
            sel.demand_pages,
            max_pages_per_seq,
            None,
            false,
            &mut queries,
            &mut hits,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("admit optimistic");
        seq.prefilled_tokens = seq.prompt_tokens.len();
        seq.current_seq_len = 32; // grew to 2 pages each -> 6 / 6 pages occupied!
        seq.generated_tokens = vec![1000 + seq.request_id as i32; 16];
        seq.last_token = *seq.generated_tokens.last().unwrap();
        seq.ensure_kv_pages_with_cache(
            seq.current_seq_len,
            page_block,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("allocate 2 pages");
        slot_to_active[slot_id] = active.len();
        active.push(seq);
    }

    assert_eq!(active.len(), 3);
    assert_eq!(kv_pool.available(), 0);
    ledger.verify_full_conservation().expect("ledger full");
    let counts_full = ledger.counts();
    assert_eq!((counts_full.free, counts_full.private), (0, 6));

    // All 3 sequences are at len=32 (page boundary); next decode step needs 3 extra pages.
    assert_eq!(decode_extra_kv_pages_needed(&active, page_block, 1), 3);
    // LIFO selects newest request (103, index 2).
    let victim_idx = select_preemption_victim(&active).expect("lifo victim");
    assert_eq!(active[victim_idx].request_id, 103);
    let victim_slot = active[victim_idx].slot_lease.id() as usize;

    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block,
        max_pages_per_seq,
        dummy_page,
    );
    let preempted_id = preempt_active_sequence_for_recompute(
        victim_idx,
        &mut active,
        &mut slot_to_active,
        &mut waiting,
        &mut page_table,
        Some(&mut ledger),
    )
    .expect("preempt victim");
    assert_eq!(preempted_id, 103);
    assert_eq!(active.len(), 2);
    assert_eq!(kv_pool.available(), 2);
    assert_eq!(slot_to_active[victim_slot], usize::MAX);
    assert!(
        shadow_pt[victim_slot * max_pages_per_seq..(victim_slot + 1) * max_pages_per_seq]
            .iter()
            .all(|&p| p == dummy_page)
    );
    ledger
        .verify_full_conservation()
        .expect("ledger after preempt");
    let counts_after = ledger.counts();
    assert_eq!((counts_after.free, counts_after.private), (2, 4));

    // Preempted victim sits at the front of `waiting` with original prompt + generated tokens,
    // exact remaining target_output_len (128 - 16 = 112), and intact structured constraint.
    let resumed = waiting.front().expect("requeued victim");
    assert_eq!(resumed.request_id, 103);
    assert_eq!(resumed.prompt_tokens.len(), 32);
    assert_eq!(&resumed.prompt_tokens[..16], &[30; 16]);
    assert_eq!(&resumed.prompt_tokens[16..], &[1103; 16]);
    assert_eq!(resumed.target_output_len, 112);
    assert!(
        resumed.constraint.is_some(),
        "preemption must preserve structured decoding constraint state"
    );

    // Remaining 2 sequences now fit (`decode_extra_kv_pages_needed == 2 <= kv_pool.available() == 2`).
    assert_eq!(decode_extra_kv_pages_needed(&active, page_block, 1), 2);
    // Single surviving sequence is never preempted (starvation-free progress).
    assert_eq!(select_preemption_victim(&active[..1]), None);
}

#[test]
fn xe_ledger_wired_alloc_promote_dedup_evict_fence_drain_and_quarantine() {
    let page_block = 16usize;
    let max_pages_per_seq = 8usize;
    let kv_capacity = 8usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("prefix tree");
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; 4 * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    let now = Instant::now();

    // Two concurrent cold sequences with identical 30-token prompts (1 full 16-tok node + 14 tail).
    let prompt: Vec<i32> = (0..30).map(|i| 700 + i).collect();
    let mut active = Vec::new();
    for req_id in [1usize, 2usize] {
        let mut seq = admit_request_into_sequence(
            PendingRequest {
                request_id: req_id,
                prompt_tokens: prompt.clone(),
                cache_key_tokens: None,
                multimodal: None,
                target_output_len: 16,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: now,
                submit_time: now,
            },
            slot_pool.allocate().expect("slot"),
            4,
            max_pages_per_seq,
            Some(&mut tree),
            false,
            &mut queries,
            &mut hits,
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("admit");
        seq.prefilled_tokens = 30;
        seq.current_seq_len = 30;
        seq.ensure_kv_pages_with_cache(
            30,
            page_block,
            max_pages_per_seq,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("alloc 2 pages");
        active.push(seq);
    }
    ledger.verify_full_conservation().expect("after alloc");
    let c1 = ledger.counts();
    assert_eq!((c1.free, c1.private, c1.shared), (4, 4, 0));

    // Bind seq 1's suffix page to an in-flight GPU step fence, then rewind it while fenced:
    // XeLedger must hold it in `Draining` until `mark_gpu_done` + `finish_slot` completes!
    let tok0 = ledger.acquire_slot().expect("acquire slot 0");
    let fenced_pid = active[0].page_ids[1];
    ledger
        .bind_private_to_fence(fenced_pid, 1, tok0)
        .expect("bind fence");
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block,
        max_pages_per_seq,
        dummy_page,
    );
    rewind_rejected_suffix_pages(&mut active[0], 16, Some(&mut ledger), &mut page_table)
        .expect("rewind fenced suffix");
    ledger.verify_full_conservation().expect("while draining");
    let c_drain = ledger.counts();
    assert_eq!(c_drain.draining, 1);
    assert_eq!(c_drain.free, 4);
    ledger.mark_gpu_done(tok0).expect("mark gpu done");
    let drained = ledger.finish_slot(tok0).expect("finish slot");
    assert_eq!(drained.len(), 1);
    ledger.verify_full_conservation().expect("after drain");
    let c_post_drain = ledger.counts();
    assert_eq!((c_post_drain.free, c_post_drain.draining), (5, 0));

    // Re-allocate seq 1's tail page and promote completed 16-tok prefix across both sequences:
    // canonical node 0 becomes Shared (1 page), duplicate node 0 from seq 2 returns to Free!
    active[0]
        .ensure_kv_pages_with_cache(
            30,
            page_block,
            max_pages_per_seq,
            &kv_pool,
            Some(&mut tree),
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("realloc tail");
    promote_completed_prefixes_in_batch(
        &mut active,
        Some(&mut tree),
        false,
        false,
        1,
        max_pages_per_seq,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote + dedup");
    ledger.verify_full_conservation().expect("after promote");
    let c_prom = ledger.counts();
    assert_eq!((c_prom.free, c_prom.private, c_prom.shared), (5, 2, 1));

    // Simulate a worker fault while seq 1's private tail page is in flight on slot 1:
    // `quarantine_inflight_pages` must quarantine it cleanly without breaking conservation.
    let tok1 = ledger.acquire_slot().expect("acquire slot 1");
    let tail_pid = active[0].kv_leases[0].ids()[0];
    ledger
        .bind_private_to_fence(tail_pid, 1, tok1)
        .expect("bind tail");
    let quarantined = ledger.quarantine_inflight_pages(xe_kv::QuarantineReason::HardwareFault);
    assert_eq!(quarantined, 1);
    ledger.verify_full_conservation().expect("after quarantine");
    let c_fault = ledger.counts();
    assert_eq!(c_fault.quarantined, 1);

    // Cancel remaining private page of seq 2 and evict shared APC page -> zero leaked private/shared.
    let seq2_tail = active[1].kv_leases[0].ids()[0];
    ledger
        .cancel_private_page(seq2_tail, 2)
        .expect("cancel seq2 tail");
    active.clear();
    for victim in tree.evict_lru_victims(usize::MAX) {
        for &pid in victim.lease.ids() {
            ledger.release_shared_ref(pid).expect("evict shared");
        }
    }
    ledger.verify_full_conservation().expect("final");
    let c_final = ledger.counts();
    assert_eq!(
        (
            c_final.free,
            c_final.private,
            c_final.shared,
            c_final.draining,
            c_final.quarantined
        ),
        (7, 0, 0, 0, 1)
    );
}

#[test]
fn xe_scheduler_emit_ledger_verification_traces() {
    use xe_kv::{KvPageState, QuarantineReason, XeLedger};

    let page_block_tokens = 16usize;
    let max_pages_per_seq = 8usize;
    let kv_cap = 8usize;

    // Trace 1: Real xe-scheduler admission + KV page allocation + double-buffer overlap +
    // mid-step cancellation -> Draining -> finish_slot -> Free (no premature reuse).
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_cap);
    let mut shadow_pt = vec![-1i32; 4 * max_pages_per_seq];
    let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;
    let mut t1 = XeLedger::new(kv_cap, 2, false)
        .expect("ledger")
        .with_tracing("sched_cancel_inflight_draining");

    let req1 = PendingRequest {
        request_id: 101,
        prompt_tokens: (0..32).collect(),
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let mut seq1 = admit_request_into_sequence(
        req1,
        slot_pool.allocate().expect("slot"),
        2,
        max_pages_per_seq,
        None,
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt,
        &mut dirty_pt_slots,
    )
    .expect("admit req1");
    t1.validate_restore_slot(seq1.restore_checkpoint_id)
        .expect("restore_slot=-1 valid with APC off");
    seq1.ensure_kv_pages_with_cache(
        32,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool,
        None,
        &mut evictions,
        None,
        &mut shadow_pt,
        &mut dirty_pt_slots,
    )
    .expect("alloc 2 pages");
    let slot0 = t1.acquire_slot().expect("slot0");
    let req1_pages = seq1.page_ids.clone();
    assert_eq!(req1_pages.len(), 2);
    for &pid in &req1_pages {
        t1.allocate_private_page(pid, seq1.request_id as u64)
            .expect("register scheduler page");
        t1.bind_private_to_fence(pid, seq1.request_id as u64, slot0)
            .expect("bind page to slot0");
    }
    // Cancel seq1 while slot0 is in-flight -> pages MUST drain, not free immediately.
    for &pid in &req1_pages {
        let st = t1
            .cancel_private_page(pid, seq1.request_id as u64)
            .expect("cancel inflight");
        assert_eq!(st, KvPageState::Draining { fence: slot0 });
    }
    let slot1 = t1.acquire_slot().expect("overlap slot1");
    t1.mark_gpu_done(slot0).expect("slot0 gpu done");
    let drained = t1.finish_slot(slot0).expect("finish slot0");
    assert_eq!(drained.len(), req1_pages.len());
    drop(seq1);
    assert_eq!(kv_pool.available(), kv_cap);
    t1.mark_gpu_done(slot1).expect("slot1 gpu done");
    t1.finish_slot(slot1).expect("finish slot1");

    // Trace 2: Real xe-scheduler PrefixTree promotion (`promote_completed_prefixes_in_batch`) +
    // second request prefix reuse (`admit_request_into_sequence`) + eviction after release.
    let kv_pool2 = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_cap);
    let mut prefix_tree = PrefixTree::new(page_block_tokens as u32).expect("prefix_tree");
    let mut shadow_pt2 = vec![-1i32; 4 * max_pages_per_seq];
    let mut dirty2 = EMPTY_DIRTY_PT_SLOTS;
    let mut t2 = XeLedger::new(kv_cap, 2, true)
        .expect("ledger")
        .with_tracing("sched_apc_shared_promote_and_evict");

    let shared_prompt: Vec<i32> = (100..132).collect();
    let req2 = PendingRequest {
        request_id: 201,
        prompt_tokens: shared_prompt.clone(),
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let mut seq2 = admit_request_into_sequence(
        req2,
        slot_pool.allocate().expect("slot"),
        3,
        max_pages_per_seq,
        Some(&mut prefix_tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("admit req2");
    t2.validate_restore_slot(seq2.restore_checkpoint_id)
        .expect("restore_slot valid");
    seq2.ensure_kv_pages_with_cache(
        32,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool2,
        Some(&mut prefix_tree),
        &mut evictions,
        None,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("alloc req2 pages");
    let req2_pages = seq2.page_ids.clone();
    for &pid in &req2_pages {
        t2.allocate_private_page(pid, seq2.request_id as u64)
            .expect("alloc page in ledger");
    }
    // Simulate completed prefill step on slot0, then promote completed prefix nodes.
    let s2_tok = t2.acquire_slot().expect("s2_tok");
    for &pid in &req2_pages {
        t2.bind_private_to_fence(pid, seq2.request_id as u64, s2_tok)
            .expect("bind");
    }
    t2.mark_gpu_done(s2_tok).expect("gpu done");
    t2.finish_slot(s2_tok).expect("finish");
    seq2.prefilled_tokens = 32;
    let mut active2 = vec![seq2];
    promote_completed_prefixes_in_batch(
        &mut active2,
        Some(&mut prefix_tree),
        false,
        false,
        1,
        max_pages_per_seq,
        None,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("promote completed prefix");
    for &pid in &req2_pages {
        t2.promote_to_shared(pid, 201).expect("promote to shared");
    }
    // Admit second request sharing the first 16 tokens -> hits real PrefixTree!
    let mut prompt3 = shared_prompt[..16].to_vec();
    prompt3.extend(200..216);
    let req3 = PendingRequest {
        request_id: 202,
        prompt_tokens: prompt3,
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let seq3 = admit_request_into_sequence(
        req3,
        slot_pool.allocate().expect("slot"),
        3,
        max_pages_per_seq,
        Some(&mut prefix_tree),
        false,
        &mut queries,
        &mut hits,
        &mut shadow_pt2,
        &mut dirty2,
    )
    .expect("admit req3");
    assert_eq!(seq3.cached_prefix_tokens, 16);
    let reused_pages = seq3.page_ids.clone();
    assert_eq!(reused_pages.len(), 1);
    t2.acquire_shared_reader(reused_pages[0])
        .expect("pin shared reader");
    t2.release_shared_reader(reused_pages[0])
        .expect("release shared reader");
    drop(seq3);
    active2.clear();
    // Evict unpinned prefix leaves via real allocate_kv_pages_with_eviction -> release shared refs.
    let evicted = prefix_tree.evict_lru(req2_pages.len());
    assert_eq!(evicted, req2_pages.len());
    for &pid in &req2_pages {
        t2.release_shared_ref(pid).expect("reclaim evicted shared");
    }
    assert_eq!(t2.counts().free, kv_cap);
    assert_eq!(kv_pool2.available(), kv_cap);

    // Trace 3: Real scheduler step timeout -> Quarantine permanently fences page.
    let mut t3 = XeLedger::new(kv_cap, 2, true)
        .expect("ledger")
        .with_tracing("sched_timeout_quarantine_fence");
    let q_tok = t3.acquire_slot().expect("q_tok");
    let q_pid = t3.allocate_private(301, 1).expect("q_pid")[0];
    t3.bind_private_to_fence(q_pid, 301, q_tok).expect("bind");
    t3.quarantine_page(q_pid, QuarantineReason::TimeoutUnverified)
        .expect("quarantine");
    t3.mark_gpu_done(q_tok).expect("done");
    t3.finish_slot(q_tok).expect("finish");
    assert_eq!(
        t3.page_state(q_pid).expect("state"),
        KvPageState::Quarantined {
            reason: QuarantineReason::TimeoutUnverified
        }
    );

    for ev in t1
        .trace_events()
        .iter()
        .chain(t2.trace_events().iter())
        .chain(t3.trace_events().iter())
    {
        println!("{}", ev.to_prefixed_json());
    }
}

#[test]
fn chunk_share_cap_respects_floor_alignment_and_cumulative_allowance() {
    // Normal chunk 8192, initial uncached 65536 (10% allowance = 6554), waiting short = 2048.
    let cap1 = compute_chunk_share_cap(8192, 65_536, 0, 2048, 0.5, 0.1, 4);
    assert_eq!(cap1, 6144);
    assert_eq!(cap1 % 4, 0);

    // Waiting short = 8000 exceeds 50% share floor -> chunk retains at least 4096.
    let cap2 = compute_chunk_share_cap(8192, 65_536, 0, 8000, 0.5, 0.1, 4);
    assert_eq!(cap2, 4096);

    // Near allowance exhaustion (already ceded 6000 of 6554 -> 554 left) -> cedes at most 554 (aligned).
    let cap3 = compute_chunk_share_cap(8192, 65_536, 6000, 4096, 0.5, 0.1, 4);
    assert!((8192 - 554..=8192).contains(&cap3));
    assert_eq!(cap3 % 4, 0);

    // Allowance exhausted -> reclaims full pass!
    let cap4 = compute_chunk_share_cap(8192, 65_536, 6554, 4096, 0.5, 0.1, 4);
    assert_eq!(cap4, 8192);

    // Disabled chunk sharing (ratio=0.0) -> always full pass.
    assert_eq!(
        compute_chunk_share_cap(8192, 65_536, 0, 2048, 0.0, 0.1, 4),
        8192
    );
}

#[test]
fn pbt_prefill_chunk_range_aligned_conservation_and_shrink() {
    fn check(
        prompt_len: usize,
        token_budget: usize,
        max_prefill_chunk: usize,
        align: usize,
    ) -> std::result::Result<(), String> {
        let mut cursor = 0usize;
        let mut steps = 0usize;
        let effective_cap = token_budget.min(max_prefill_chunk);
        while cursor < prompt_len {
            let range = prefill_chunk_range_aligned(
                prompt_len,
                cursor,
                token_budget,
                max_prefill_chunk,
                align,
            );
            if effective_cap == 0 {
                if range.is_some() {
                    return Err("zero budget/cap returned Some".to_owned());
                }
                return Ok(());
            }
            // When remaining > effective_cap and effective_cap < align, aligned_end may equal cursor (None).
            let Some((start, end)) = range else {
                if prompt_len - cursor <= effective_cap {
                    return Err(format!(
                        "final chunk (rem={}) unexpectedly returned None",
                        prompt_len - cursor
                    ));
                }
                if align <= 1 || effective_cap >= align {
                    return Err(format!(
                        "returned None despite align={align} <= effective_cap={effective_cap}"
                    ));
                }
                return Ok(());
            };
            if start != cursor || end <= start || end > prompt_len {
                return Err(format!(
                    "invalid range ({start},{end}) at cursor={cursor}, prompt_len={prompt_len}"
                ));
            }
            if end - start > effective_cap {
                return Err(format!(
                    "chunk {} exceeds effective_cap={effective_cap}",
                    end - start
                ));
            }
            if end < prompt_len && align > 1 && end % align != 0 {
                return Err(format!(
                    "non-final chunk end={end} not aligned to align={align}"
                ));
            }
            cursor = end;
            steps += 1;
            if steps > prompt_len + 1 {
                return Err("non-terminating chunk loop".to_owned());
            }
        }
        if prefill_chunk_range_aligned(
            prompt_len,
            prompt_len,
            token_budget,
            max_prefill_chunk,
            align,
        )
        .is_some()
        {
            return Err("completed prompt must return None".to_owned());
        }
        Ok(())
    }

    let mut seed: u64 = 0xC0DE_5EED_0001;
    let aligns = [1usize, 2, 4, 8, 16];
    for trial in 0..300usize {
        seed = splitmix64(seed);
        let prompt_len = (seed as usize) % 2049;
        seed = splitmix64(seed);
        let token_budget = (seed as usize) % 513;
        seed = splitmix64(seed);
        let max_prefill_chunk = (seed as usize) % 513;
        seed = splitmix64(seed);
        let align = aligns[(seed as usize) % aligns.len()];

        if let Err(err) = check(prompt_len, token_budget, max_prefill_chunk, align) {
            // Monotonic shrink on failure for minimal counterexample diagnostics.
            let (mut pl, mut tb, mut mc) = (prompt_len, token_budget, max_prefill_chunk);
            for _ in 0..32 {
                if pl > 1 && check(pl / 2, tb, mc, align).is_err() {
                    pl /= 2;
                } else if tb > 1 && check(pl, tb / 2, mc, align).is_err() {
                    tb /= 2;
                } else if mc > 1 && check(pl, tb, mc / 2, align).is_err() {
                    mc /= 2;
                } else {
                    break;
                }
            }
            panic!(
                "PBT trial {trial} failed: {err}; shrunk=(prompt_len={pl}, budget={tb}, max_chunk={mc}, align={align})"
            );
        }
    }
}

#[test]
fn pbt_select_graph_bucket_and_ced_rows_with_shrink() {
    use crate::compute_ced_decoder_rows;

    let max_b = *DECODE_GRAPH_BUCKETS.last().expect("non-empty buckets");
    let mut seed: u64 = 0xB0C4_E757_0002;
    for _ in 0..300usize {
        seed = splitmix64(seed);
        let rows = (seed as u32) % (max_b + 32);
        let b = select_graph_bucket(rows, &DECODE_GRAPH_BUCKETS);
        if rows == 0 || rows > max_b {
            assert_eq!(b, 0, "rows={rows} outside 1..={max_b} must map to eager 0");
        } else {
            assert!(b >= rows, "bucket {b} < rows {rows}");
            assert!(
                DECODE_GRAPH_BUCKETS.contains(&b),
                "bucket {b} not in DECODE_GRAPH_BUCKETS"
            );
            // Minimality: no strictly smaller bucket covers `rows`.
            for &cand in &DECODE_GRAPH_BUCKETS {
                if cand < b {
                    assert!(cand < rows, "smaller bucket {cand} already covered {rows}");
                }
            }
            // Idempotence: selecting on the chosen bucket returns the same bucket.
            assert_eq!(select_graph_bucket(b, &DECODE_GRAPH_BUCKETS), b);
            // Monotonicity on rows + 1 when still within max_b.
            if rows < max_b {
                assert!(select_graph_bucket(rows + 1, &DECODE_GRAPH_BUCKETS) >= b);
            }
        }

        // CED decoder row narrowing contract.
        seed = splitmix64(seed);
        let sched_toks = 1 + ((seed as u32) % 4096);
        let tail = 1 + (((seed >> 16) as u32) % 256);
        assert_eq!(compute_ced_decoder_rows(sched_toks, true, false, tail), 1);
        assert_eq!(
            compute_ced_decoder_rows(sched_toks, true, true, tail),
            sched_toks.min(tail)
        );
        assert_eq!(
            compute_ced_decoder_rows(sched_toks, false, false, tail),
            sched_toks
        );
        assert_eq!(
            compute_ced_decoder_rows(sched_toks, false, true, tail),
            sched_toks
        );
    }
}

#[test]
fn pbt_request_kv_page_demand_and_effective_prefill_cap_monotonicity() {
    let mut seed: u64 = 0xD3AD_BEEF_0003;
    for _ in 0..300usize {
        seed = splitmix64(seed);
        let prompt_len = 1 + ((seed as usize) % 4096);
        seed = splitmix64(seed);
        let target_out = 1 + ((seed as usize) % 512);
        let block_tok = [16usize, 64, 128][(seed as usize >> 16) % 3];

        let d0 = request_kv_page_demand(prompt_len, target_out, block_tok);
        let d_more_prompt = request_kv_page_demand(prompt_len + 1, target_out, block_tok);
        let d_more_out = request_kv_page_demand(prompt_len, target_out + 1, block_tok);
        assert!(d_more_prompt >= d0);
        assert!(d_more_out >= d0);
        assert_eq!(
            request_kv_page_demand(prompt_len, 1, block_tok),
            prompt_len.div_ceil(block_tok)
        );

        let dec_cnt = (seed as usize >> 24) % 4;
        let pend_pref = (seed as usize >> 28) % 4;
        let max_chunk = [512usize, 1024, 2048, 4096][(seed as usize >> 32) % 4];
        let max_step = [2048usize, 4096, 8192][(seed as usize >> 36) % 3];
        let eff = effective_prefill_chunk_cap(dec_cnt, pend_pref, max_chunk, max_step);
        assert!(eff >= max_chunk);
        if dec_cnt > 0 || pend_pref > 1 || max_chunk < 2048 {
            assert_eq!(eff, max_chunk);
        } else {
            assert_eq!(eff, max_chunk.max(max_step));
        }
    }
}

#[test]
fn multimodal_salted_apc_keys_prevent_cross_image_prefix_collision() {
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(4).expect("tree");
    let prompt_tokens = vec![10, 11, 248056, 248056, 248056, 248056, 12, 13, 14];
    let keys_img_a = vec![10, 11, -101, -102, -103, -104, 12, 13, 14];
    let keys_img_b = vec![10, 11, -201, -202, -203, -204, 12, 13, 14];

    let req_a = PendingRequest {
        request_id: 1,
        prompt_tokens: prompt_tokens.clone(),
        cache_key_tokens: Some(keys_img_a.clone()),
        multimodal: None,
        target_output_len: 1,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    assert_eq!(req_a.apc_key_tokens(), keys_img_a.as_slice());

    let p0 = pool.allocate(1).expect("p0");
    let p1 = pool.allocate(1).expect("p1");
    let empty_lease = tree.match_prefix(&[]);
    let _lease = tree
        .extend_prefix(empty_lease, &keys_img_a[..8], vec![p0, p1])
        .expect("extend prefix");

    // Identical image keys hit all 8 cached prefix tokens (2 pages of 4).
    assert_eq!(tree.peek_prefix_bounded(&keys_img_a, 8), (2, 0));
    assert_eq!(tree.match_prefix(&keys_img_a).matched_tokens(), 8);
    // Different image with identical placeholder token_ids MUST NOT match the cached image pages!
    assert_eq!(tree.peek_prefix_bounded(&keys_img_b, 8), (0, 0));
    assert_eq!(tree.match_prefix(&keys_img_b).matched_tokens(), 0);
}

#[test]
fn speculative_config_batch_bypass_and_dspark_ctx_guard() {
    let dspark_adaptive = SpeculativeConfig {
        method: SpeculativeMethod::Dspark,
        num_speculative_tokens: 5,
        max_spec_batch_size: 12,
        allow_stochastic_verify: true,
        ..SpeculativeConfig::default()
    };
    assert!(!dspark_adaptive.is_batch_bypassed(1));
    assert!(!dspark_adaptive.is_batch_bypassed(12));
    assert!(dspark_adaptive.is_batch_bypassed(13));
    assert!(dspark_adaptive.is_batch_bypassed(32));

    let unlimited = SpeculativeConfig {
        method: SpeculativeMethod::Dspark,
        num_speculative_tokens: 5,
        max_spec_batch_size: 0,
        ..SpeculativeConfig::default()
    };
    assert!(!unlimited.is_batch_bypassed(128));

    let slot_pool = SlotPool::new(2);
    let now = Instant::now();
    let mut seq = ActiveSequence {
        request_id: 7,
        slot_lease: slot_pool.allocate().expect("slot"),
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: vec![0],
        prompt_tokens: vec![1, 2, 3, 4],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 4,
        computed_prompt_tokens: 4,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 4,
        last_token: 4,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            seed: 42,
            ..SamplingParams::default()
        },
        constraint: None,
        target_output_len: 16,
        reserved_pages: 1,
        permit_time: now,
        submit_time: now,
        first_token_time: None,
        last_token_time: None,
    };

    // Lossless stochastic DSpark accepts drafts when no penalties/constraints are active.
    seq.refresh_draft_tokens(&[11, 12, 13, 14, 15], &dspark_adaptive);
    assert_eq!(seq.pending_draft_tokens, vec![11, 12, 13, 14, 15]);

    // Presence/frequency penalties suppress speculative draft submission.
    seq.sampling.presence_penalty = 0.5;
    seq.refresh_draft_tokens(&[11, 12, 13, 14, 15], &dspark_adaptive);
    assert!(seq.pending_draft_tokens.is_empty());

    // Once DSpark context KV is invalidated by a bypassed high-concurrency step,
    // drafts stay suppressed so stale context KV is never attended.
    seq.sampling.presence_penalty = 0.0;
    seq.dspark_ctx_valid = false;
    seq.refresh_draft_tokens(&[11, 12, 13, 14, 15], &dspark_adaptive);
    assert!(seq.pending_draft_tokens.is_empty());
}

#[test]
fn slot_pool_dp_filter_balances_and_routes_to_fitting_dp_group() {
    let pool = SlotPool::new(8);
    assert_eq!(pool.available_by_dp(2), [4, 4, 0, 0]);

    // Default unconstrained allocation alternates DP0 (even) and DP1 (odd).
    let s0 = pool.allocate_with_dp_filter(2, |_| true).expect("s0");
    let s1 = pool.allocate_with_dp_filter(2, |_| true).expect("s1");
    assert_eq!(s0.id() % 2, 0);
    assert_eq!(s1.id() % 2, 1);

    // When DP0's per-step token budget is full (`allow_dp(0) == false`), allocation
    // skips remaining free even slots and assigns an odd DP1 slot instead of stalling.
    let s2 = pool
        .allocate_with_dp_filter(2, |d| d == 1)
        .expect("s2 on dp1");
    assert_eq!(s2.id() % 2, 1);
    assert_eq!(pool.available_by_dp(2), [3, 2, 0, 0]);
    drop((s0, s1, s2));
    assert_eq!(pool.available_by_dp(2), [4, 4, 0, 0]);
}

#[test]
fn dirty_pt_slots_coalesces_column_ranges_and_syncs_only_dirty_slice() {
    let mut dst0 = vec![-1i32; 4 * 8];
    let mut dst1 = vec![-1i32; 4 * 8];
    let mut shadow_pt = vec![99i32; 4 * 8];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;

    // Row 1 updates column 5, then columns [3..5) -> coalesced range [3, 6).
    shadow_pt[8 + 5] = 50;
    mark_dirty_pt_range(&mut dirty, 1, 5, 6);
    shadow_pt[8 + 3] = 30;
    shadow_pt[8 + 4] = 40;
    mark_dirty_pt_range(&mut dirty, 1, 3, 5);
    assert_eq!(dirty.range(0, 1), Some((3, 6)));
    assert_eq!(dirty.range(1, 1), Some((3, 6)));

    // Syncing step 0 copies ONLY columns [3..6) of row 1 into slot 0, leaving untouched
    // sentinel columns (-1) and slot 1 pending.
    sync_dirty_page_table_slice(&mut dst0, 0, 8, &shadow_pt, &mut dirty);
    assert_eq!(&dst0[8..16], &[-1, -1, -1, 30, 40, 50, -1, -1]);
    assert!(!dirty.is_dirty(0, 1));
    assert_eq!(dirty.range(1, 1), Some((3, 6)));

    // Syncing step 1 copies the pending range into slot 1 and clears it completely.
    sync_dirty_page_table_slice(&mut dst1, 1, 8, &shadow_pt, &mut dirty);
    assert_eq!(&dst1[8..16], &[-1, -1, -1, 30, 40, 50, -1, -1]);
    assert_eq!(dirty, EMPTY_DIRTY_PT_SLOTS);
}

#[test]
fn bind_step_pages_fenced_deduplicates_shared_prefix_leaves_while_keeping_pages_pinned() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(16).expect("tree");
    let mut ledger = XeLedger::new(16, 2, true).expect("ledger");

    // Populate 3 shared prefix nodes (3 physical pages) and promote them in ledger.
    let prefix_tokens: Vec<i32> = (0..48).collect();
    let shared_leases: Vec<BlockLease> = (0..3)
        .map(|_| {
            let l = kv_pool.allocate(1).expect("page");
            ledger
                .sync_allocate_private(1, l.ids())
                .expect("alloc private");
            ledger.promote_to_shared(l.ids()[0], 1).expect("promote");
            l
        })
        .collect();
    let seed_lease = tree
        .extend_prefix(tree.match_prefix(&[]), &prefix_tokens, shared_leases)
        .expect("seed prefix");
    let shared_ids = seed_lease.block_ids().to_vec();
    drop(seed_lease);

    // Admit 3 concurrent sequences matching the exact same shared prefix leaf plus 1 private page each.
    let mut active = Vec::new();
    let now = Instant::now();
    for i in 0..3usize {
        let req_id = 10 + i;
        let p_lease = tree.match_prefix(&prefix_tokens);
        assert_eq!(p_lease.block_ids(), shared_ids.as_slice());
        assert!(!p_lease.has_retained_blocks());
        let priv_lease = kv_pool.allocate(1).expect("private page");
        ledger
            .sync_allocate_private(req_id as u64, priv_lease.ids())
            .expect("sync private");
        let mut page_ids = shared_ids.clone();
        page_ids.extend_from_slice(priv_lease.ids());
        active.push(ActiveSequence {
            request_id: req_id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: Some(p_lease),
            kv_leases: vec![priv_lease],
            page_ids,
            prompt_tokens: prefix_tokens.clone(),
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 48,
            computed_prompt_tokens: 48,
            cached_prefix_tokens: 48,
            initial_uncached_prompt_tokens: 0,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 49,
            last_token: 1,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 4,
            reserved_pages: 1,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        });
    }

    let token = ledger.acquire_slot().expect("slot fence");
    let mut shared_readers = Vec::new();
    let mut seen_leaves = Vec::new();
    bind_step_pages_fenced(
        &mut ledger,
        &active,
        token,
        &mut shared_readers,
        &mut seen_leaves,
    )
    .expect("bind fenced step");

    // Deduplication records each shared page exactly once for the step (3, not 3 * 3 = 9),
    // while every shared page is protected by `inflight_readers == 1` and every private page is fenced.
    assert_eq!(shared_readers, shared_ids);
    for &pid in &shared_ids {
        assert_eq!(
            ledger.page_state(pid).expect("state"),
            xe_kv::KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 1,
            }
        );
    }
    for seq in &active {
        let priv_pid = seq.kv_leases[0].ids()[0];
        assert_eq!(
            ledger.page_state(priv_pid).expect("priv state"),
            xe_kv::KvPageState::Private {
                owner_req: seq.request_id as u64,
                inflight_fence: Some(token),
            }
        );
    }

    // Releasing the step restores `inflight_readers == 0` and clears all private fences.
    ledger
        .release_shared_readers_batch(&shared_readers)
        .expect("release shared");
    ledger.mark_gpu_done(token).expect("gpu done");
    let drained = ledger.finish_slot(token).expect("finish");
    assert!(drained.is_empty());
    for &pid in &shared_ids {
        assert_eq!(
            ledger.page_state(pid).expect("state"),
            xe_kv::KvPageState::Shared {
                ref_count: 1,
                inflight_readers: 0,
            }
        );
    }
    ledger.verify_full_conservation().expect("conservation");
}
