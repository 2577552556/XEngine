// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

#[test]
fn speculative_mixed_plans_exclude_prefill_only_and_completed_steps() {
    let metrics = OnlineMetrics::default();
    for had_decodes in [false, true] {
        let outcome = MixedStepOutcome::MixedOrPrefill {
            had_decodes,
            had_chunk: false,
        };
        record_spec_mixed_plan(&metrics, &outcome);
    }
    record_spec_mixed_plan(&metrics, &MixedStepOutcome::PureDecodeFallback);
    assert_eq!(metrics.spec_mixed_staged.load(Ordering::Relaxed), 1);
    assert_eq!(
        metrics.spec_mixed_decode_fallback.load(Ordering::Relaxed),
        1
    );
    assert_eq!(metrics.step_mixed_count.load(Ordering::Relaxed), 0);
}

#[test]
fn random_50_percent_cancellation_across_prefill_and_decode_leaks_zero_slots_or_kv_pages() {
    let max_seqs = 8usize;
    let max_pages_per_seq = 8usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 48usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(0));
    let metrics = OnlineMetrics::default();

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 1,
        max_waiting: 64,
        pre_staged: Some(7),
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for step in 0..160u64 {
        // Submit 1..=3 synthetic requests each step.
        rng = splitmix64(rng);
        let arrivals = (rng % 3) + 1;
        for _ in 0..arrivals {
            let id = online.next_request_id;
            online.next_request_id += 1;
            rng = splitmix64(rng);
            let prompt_len = 8 + (rng as usize % 32);
            let target_out = 4 + (rng as usize % 20);
            pending.fetch_add(1, Ordering::Relaxed);
            online.meta.insert(
                id,
                OnlineSequenceMeta {
                    sink: Arc::new(|_| {}),
                    first_token: FirstToken::Waiting,
                    last_token_time: None,
                },
            );
            online.waiting.push_back(PendingRequest {
                request_id: id as usize,
                prompt_tokens: vec![11; prompt_len],
                cache_key_tokens: None,
                multimodal: None,
                target_output_len: target_out,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: Instant::now(),
                submit_time: Instant::now(),
            });
        }

        // Admit admissible waiting requests into `active` (whole-request KV reservation).
        while front_request_admissible_in_pools(
            &online.active,
            &online.waiting,
            &slot_pool,
            &kv_pool,
            None,
            max_seqs,
            page_block_tokens,
        ) {
            let req = online.waiting.pop_front().expect("front");
            let slot_lease = slot_pool.allocate().expect("slot");
            let slot_id = slot_lease.id() as usize;
            let demand = request_kv_page_demand(
                req.prompt_tokens.len(),
                req.target_output_len,
                page_block_tokens,
            );
            let mut seq = ActiveSequence {
                request_id: req.request_id,
                slot_lease,
                prefix_lease: None,
                kv_leases: Vec::new(),
                page_ids: Vec::new(),
                prefilled_tokens: req.prompt_tokens.len() / 2,
                cache_key_tokens: None,
                multimodal: None,
                computed_prompt_tokens: req.prompt_tokens.len() / 2,
                cached_prefix_tokens: 0,
                initial_uncached_prompt_tokens: 0,
                chunk_share_ceded_tokens: 0,
                restore_checkpoint_id: -1,
                pending_checkpoints: Vec::new(),
                checkpoint_alloc_stopped: false,
                current_seq_len: req.prompt_tokens.len() / 2,
                last_token: 11,
                prompt_tokens: req.prompt_tokens,
                generated_tokens: Vec::new(),
                generated_top2: Vec::new(),
                ngram_index: None,
                pending_draft_tokens: Vec::new(),
                dspark_ctx_valid: true,
                staged_verify: None,
                sampling: SamplingParams::default(),
                constraint: None,
                target_output_len: req.target_output_len,
                reserved_pages: demand,
                permit_time: req.permit_time,
                submit_time: req.submit_time,
                first_token_time: None,
                last_token_time: None,
            };
            let init_len = seq.current_seq_len.max(1);
            seq.ensure_kv_pages(
                init_len,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("initial pages");
            online.slot_to_active[slot_id] = online.active.len();
            online.active.push(seq);
        }

        // Advance active prefill / decode sequences by one step.
        for seq in &mut online.active {
            if seq.prefilled_tokens < seq.prompt_tokens.len() {
                seq.prefilled_tokens = seq.prompt_tokens.len();
                seq.current_seq_len = seq.prompt_tokens.len();
            } else {
                seq.current_seq_len += 1;
            }
            seq.ensure_kv_pages(
                seq.current_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("step kv growth");
            seq.generated_tokens.push(42);
            seq.last_token = 42;
        }
        online.pre_staged = Some(step + 100);

        // Randomly cancel ~50% of active and waiting requests at the step boundary.
        for req in &online.waiting {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                online.cancelled.insert(req.request_id as u64);
            }
        }
        for seq in &online.active {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                if rng & 2 == 0 {
                    online.cancelled.insert(seq.request_id as u64);
                } else {
                    online.completed_stops.insert(seq.request_id as u64);
                }
            }
        }

        let had_active_cancel = online.active.iter().any(|seq| {
            let id = seq.request_id as u64;
            online.cancelled.contains(&id) || online.completed_stops.contains(&id)
        });
        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim");
        if had_active_cancel {
            assert!(
                online.pre_staged.is_none(),
                "active cancellation must invalidate pre_staged plan"
            );
        }

        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire");
    }

    // Cancel everything left and verify 100% of slots, KV pages, and page-table cells return.
    for req in &online.waiting {
        online.cancelled.insert(req.request_id as u64);
    }
    for seq in &online.active {
        online.cancelled.insert(seq.request_id as u64);
    }
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
        .expect("reclaim all");

    assert!(online.active.is_empty());
    assert!(online.waiting.is_empty());
    assert!(online.meta.is_empty());
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(slot_pool.available(), max_seqs);
    assert_eq!(kv_pool.available(), kv_capacity);
    assert!(shadow_pt.iter().all(|&cell| cell == dummy_page));
}

#[test]
fn eos_retirement_invalidates_prestaged_decode_step() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut shadow_pt = vec![16i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_sink = Arc::clone(&events);

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![151645],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: Some(42),
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| events_sink.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );
    let slot = slot_pool.allocate().expect("slot");
    let page_lease = kv_pool.allocate(1).expect("kv page");
    let page_id = page_lease.ids()[0];
    online.slot_to_active[slot.id() as usize] = 0;
    online.active.push(ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: None,
        kv_leases: vec![page_lease],
        page_ids: vec![page_id],
        prompt_tokens: vec![10, 11],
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
        last_token: 151645,
        generated_tokens: vec![151645],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    });

    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    let retired =
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire");
    assert!(retired);
    assert!(online.pre_staged.is_none());
    assert!(online.active.is_empty());
    assert_eq!(slot_pool.available(), 4);
    assert_eq!(kv_pool.available(), 16);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    let recorded = events.lock().expect("lock");
    assert!(matches!(
        recorded.as_slice(),
        [LoopEvent::Finished {
            request_id: 1,
            reason: LoopFinishReason::StopToken,
            cached_tokens: 0,
        }]
    ));
}

#[test]
fn retire_and_reclaim_propagate_nonzero_cached_prefix_tokens() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut shadow_pt = vec![16i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let events: Arc<Mutex<Vec<LoopEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let metrics = OnlineMetrics::default();
    let pending = Arc::new(AtomicU64::new(2));

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![151645],
        next_request_id: 3,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    for req_id in [1u64, 2u64] {
        let sink_ref = Arc::clone(&events);
        online.meta.insert(
            req_id,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
                first_token: FirstToken::Observed,
                last_token_time: Some(Instant::now()),
            },
        );
    }

    // Seq 1: completes normally via EOS with 128 cached prefix tokens
    let slot1 = slot_pool.allocate().expect("slot1");
    let lease1 = kv_pool.allocate(1).expect("kv1");
    let page1 = lease1.ids()[0];
    online.slot_to_active[slot1.id() as usize] = 0;
    online.active.push(ActiveSequence {
        request_id: 1,
        slot_lease: slot1,
        prefix_lease: None,
        kv_leases: vec![lease1],
        page_ids: vec![page1],
        prompt_tokens: vec![10; 144],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 144,
        computed_prompt_tokens: 144,
        cached_prefix_tokens: 128,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 145,
        last_token: 151645,
        generated_tokens: vec![151645],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    });

    // Seq 2: stopped early via completed_stops with 96 cached prefix tokens
    let slot2 = slot_pool.allocate().expect("slot2");
    let lease2 = kv_pool.allocate(1).expect("kv2");
    let page2 = lease2.ids()[0];
    online.slot_to_active[slot2.id() as usize] = 1;
    online.active.push(ActiveSequence {
        request_id: 2,
        slot_lease: slot2,
        prefix_lease: None,
        kv_leases: vec![lease2],
        page_ids: vec![page2],
        prompt_tokens: vec![20; 112],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 112,
        computed_prompt_tokens: 112,
        cached_prefix_tokens: 96,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 113,
        last_token: 42,
        generated_tokens: vec![42],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    });

    let mut metrics = metrics;
    assert!(metrics.sample(&online.active[0], 2).is_none());
    metrics.trace_every = 1;
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    assert!(
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire")
    );
    online.completed_stops.insert(2);
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim")
    );
    let shapes = metrics.recent_shapes();
    assert_eq!(shapes.len(), 2);
    assert_eq!(
        (
            shapes[0].cached_len,
            shapes[0].uncached_len,
            shapes[0].concurrency
        ),
        (128, 16, 2)
    );
    assert_eq!(shapes[1].cached_len, 96);
    metrics.record_shape(Some(shapes[0]), LoopFinishReason::Cancelled);
    assert_eq!(metrics.recent_shapes().len(), 2);
    for _ in 0..300 {
        metrics.record_shape(Some(shapes[0]), LoopFinishReason::Length);
    }
    assert_eq!(metrics.recent_shapes().len(), 256);

    let recorded = events.lock().expect("lock");
    assert!(matches!(
        recorded.as_slice(),
        [
            LoopEvent::Finished {
                request_id: 1,
                reason: LoopFinishReason::StopToken,
                cached_tokens: 128,
            },
            LoopEvent::Finished {
                request_id: 2,
                reason: LoopFinishReason::StopToken,
                cached_tokens: 96,
            }
        ]
    ));
}

#[test]
fn mock_drain_keeps_loop_alive_until_shutdown_and_tracks_stop_outcomes() {
    let handle = spawn_mock(MockScript {
        tokens: vec![1, 2, 3, 4, 5],
        per_token_delay: Duration::from_millis(20),
        max_waiting: 2,
        max_seqs: 2,
        ..Default::default()
    });
    let done = Arc::new(Mutex::new(Vec::new()));
    let done_clone = Arc::clone(&done);
    let req_id = handle
        .submit(SubmitRequest {
            prompt_tokens: vec![1, 2],
            cache_key_tokens: None,
            multimodal: None,
            max_new_tokens: 10,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink: Arc::new(move |ev| done_clone.lock().expect("lock").push(ev)),
        })
        .expect("submit");
    handle.complete_stop(req_id);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(handle.metrics().finished.load(Ordering::Relaxed), 1);
    assert_eq!(handle.metrics().cancelled.load(Ordering::Relaxed), 0);

    // `drain()` transitions state to Draining and rejects new work, while keeping loop alive.
    handle.drain();
    assert_eq!(handle.state(), EngineState::Draining);
    let rejected = handle.submit(SubmitRequest {
        prompt_tokens: vec![1],
        cache_key_tokens: None,
        multimodal: None,
        max_new_tokens: 4,
        sampling: SamplingParams::default(),
        constraint: None,
        kv_pull_hint_tokens: 0,
        sink: Arc::new(|_| {}),
    });
    assert_eq!(
        rejected,
        Err(SubmitError::Unavailable(EngineState::Draining))
    );

    // `shutdown()` + `join()` cleanly terminates the loop thread.
    handle.shutdown();
    assert!(handle.join(Duration::from_secs(2)));
    assert_eq!(handle.state(), EngineState::Draining);
}

#[test]
fn apc_hybrid_cancellation_across_prefill_and_decode_leaks_zero_kv_or_checkpoint_slots() {
    let max_seqs = 6usize;
    let max_pages_per_seq = 16usize;
    let page_block_tokens = 16usize;
    let pages_per_node = 4usize; // 64 tokens per hybrid node
    let kv_capacity = 64usize;
    let ckpt_capacity = 12usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, ckpt_capacity);
    let mut tree = PrefixTree::with_pages_per_node(64, pages_per_node).expect("tree");
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty_pt_slots = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(0));
    let metrics = OnlineMetrics::default();
    let mut queries = 0u64;
    let mut hits = 0u64;
    let mut evictions = 0u64;

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 1,
        max_waiting: 64,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    for _ in 0..120u64 {
        rng = splitmix64(rng);
        let arrivals = (rng % 3) + 1;
        for _ in 0..arrivals {
            let id = online.next_request_id;
            online.next_request_id += 1;
            rng = splitmix64(rng);
            let prefix_family = (rng % 3) as i32;
            let suffix_len = 8 + (rng as usize % 24);
            let mut prompt = vec![100 + prefix_family; 64];
            prompt.extend(std::iter::repeat_n(200 + (id as i32 % 7), suffix_len));
            let target_out = 4 + (rng as usize % 16);
            pending.fetch_add(1, Ordering::Relaxed);
            online.meta.insert(
                id,
                OnlineSequenceMeta {
                    sink: Arc::new(|_| {}),
                    first_token: FirstToken::Waiting,
                    last_token_time: None,
                },
            );
            online.waiting.push_back(PendingRequest {
                request_id: id as usize,
                prompt_tokens: prompt,
                cache_key_tokens: None,
                multimodal: None,
                target_output_len: target_out,
                sampling: SamplingParams::default(),
                constraint: None,
                permit_time: Instant::now(),
                submit_time: Instant::now(),
            });
        }

        while front_request_admissible_in_pools(
            &online.active,
            &online.waiting,
            &slot_pool,
            &kv_pool,
            Some(&tree),
            max_seqs,
            page_block_tokens,
        ) {
            let req = online.waiting.pop_front().expect("front");
            let slot_lease = slot_pool.allocate().expect("slot");
            let slot_id = slot_lease.id() as usize;
            let demand = request_kv_page_demand(
                req.prompt_tokens.len(),
                req.target_output_len,
                page_block_tokens,
            );
            let mut seq = admit_request_into_sequence(
                req,
                slot_lease,
                demand,
                max_pages_per_seq,
                Some(&mut tree),
                true,
                &mut queries,
                &mut hits,
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("admit");
            let first_end = if seq.prefilled_tokens == 0 {
                64
            } else {
                seq.prompt_tokens.len()
            };
            seq.prefilled_tokens = first_end;
            seq.current_seq_len = first_end;
            seq.ensure_kv_pages_with_cache(
                first_end,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                Some(&mut tree),
                &mut evictions,
                Some(&mut ledger),
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("initial prefill pages");
            if first_end == 64 && seq.cached_prefix_tokens == 0 {
                if ckpt_pool.available() == 0 {
                    for victim in tree.evict_lru_victims(1) {
                        for &pid in victim.lease.ids() {
                            ledger.release_shared_ref(pid).expect("ledger evict ckpt");
                        }
                    }
                }
                if let Some(ckpt) = ckpt_pool.allocate(1) {
                    seq.pending_checkpoints.push((64, ckpt));
                }
            }
            online.slot_to_active[slot_id] = online.active.len();
            online.active.push(seq);
        }

        promote_completed_prefixes_in_batch(
            &mut online.active,
            Some(&mut tree),
            true,
            false,
            pages_per_node,
            max_pages_per_seq,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty_pt_slots,
        )
        .expect("promote completed prefixes");

        for seq in &mut online.active {
            if seq.prefilled_tokens < seq.prompt_tokens.len() {
                seq.prefilled_tokens = seq.prompt_tokens.len();
                seq.current_seq_len = seq.prompt_tokens.len();
            } else {
                seq.current_seq_len += 1;
                seq.generated_tokens.push(42);
                seq.last_token = 42;
            }
            seq.ensure_kv_pages_with_cache(
                seq.current_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &kv_pool,
                Some(&mut tree),
                &mut evictions,
                Some(&mut ledger),
                &mut shadow_pt,
                &mut dirty_pt_slots,
            )
            .expect("step kv growth");
        }

        for seq in &online.active {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                online.cancelled.insert(seq.request_id as u64);
            }
        }
        for req in &online.waiting {
            rng = splitmix64(rng);
            if rng & 1 == 0 {
                online.cancelled.insert(req.request_id as u64);
            }
        }

        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty_pt_slots,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("reclaim fuzz step");
        retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("retire fuzz step");
        ledger
            .verify_full_conservation()
            .expect("ledger conservation each fuzz step");
    }

    for req in &online.waiting {
        online.cancelled.insert(req.request_id as u64);
    }
    for seq in &online.active {
        online.cancelled.insert(seq.request_id as u64);
    }
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
        .expect("reclaim fuzz end");

    assert!(online.active.is_empty());
    assert!(online.waiting.is_empty());
    assert_eq!(slot_pool.available(), max_seqs);
    assert_eq!(tree.cached_kv_pages(), tree.evictable_kv_pages());
    assert_eq!(kv_pool.available() + tree.cached_kv_pages(), kv_capacity);
    for victim in tree.evict_lru_victims(usize::MAX) {
        for &pid in victim.lease.ids() {
            ledger.release_shared_ref(pid).expect("final evict");
        }
    }
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(ckpt_pool.available(), ckpt_capacity);
    ledger.verify_full_conservation().expect("final ledger");
    let counts = ledger.counts();
    assert_eq!(counts.free, kv_capacity);
    assert_eq!(counts.private, 0);
    assert_eq!(counts.shared, 0);
    assert_eq!(counts.draining, 0);
    assert_eq!(counts.quarantined, 0);
    assert!(hits > 0, "expected warm APC prefix hits across 120 steps");
}

#[test]
fn published_ahead_defers_eos_and_cancel_reclamation_until_drained_with_zero_leaks() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let mut shadow_pt = vec![16i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(2));
    let metrics = OnlineMetrics::default();
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink_eos = Arc::clone(&events);
    let sink_cancel = Arc::clone(&events);

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![151645],
        next_request_id: 3,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: Some((9, false)),
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 2,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_eos.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );
    online.meta.insert(
        2,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_cancel.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );

    // Seq 1 hit EOS at len=16, while pre-published step 9 already allocated a 2nd KV page (len=17).
    let slot1 = slot_pool.allocate().expect("slot1");
    let slot1_id = slot1.id() as usize;
    online.slot_to_active[slot1_id] = 0;
    let mut seq1 = ActiveSequence {
        request_id: 1,
        slot_lease: slot1,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![10; 15],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 15,
        computed_prompt_tokens: 15,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 17,
        last_token: 151645,
        generated_tokens: vec![42, 151645],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    seq1.ensure_kv_pages(17, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("pages seq1");
    assert_eq!(seq1.page_ids.len(), 2);
    online.active.push(seq1);

    // Seq 2 receives Cancel while step 9 is still in flight on the GPUs.
    let slot2 = slot_pool.allocate().expect("slot2");
    let slot2_id = slot2.id() as usize;
    online.slot_to_active[slot2_id] = 1;
    let mut seq2 = ActiveSequence {
        request_id: 2,
        slot_lease: slot2,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![20; 8],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 8,
        computed_prompt_tokens: 8,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 0,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 10,
        last_token: 77,
        generated_tokens: vec![76, 77],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 64,
        reserved_pages: 5,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    seq2.ensure_kv_pages(10, 16, 4, &kv_pool, &mut shadow_pt, &mut dirty)
        .expect("pages seq2");
    online.active.push(seq2);
    online.cancelled.insert(2);

    // While `published_ahead` is Some, neither EOS nor Cancel may drop leases prematurely.
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    assert!(
        !reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim deferred")
    );
    assert!(
        !retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
            .expect("retire deferred")
    );
    assert_eq!(online.active.len(), 2);
    assert_eq!(slot_pool.available(), 2);
    assert_eq!(kv_pool.available(), 13);
    assert_eq!(
        online.draining_finished.get(&1),
        Some(&LoopFinishReason::StopToken)
    );
    assert_eq!(
        online.draining_finished.get(&2),
        Some(&LoopFinishReason::Cancelled)
    );
    assert!(events.lock().expect("lock").is_empty());

    // Once step 9 finishes (`published_ahead` becomes None), both sequences rewind & retire cleanly.
    online.published_ahead = None;
    assert!(
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics)
            .expect("retire after drain")
    );
    assert!(online.active.is_empty());
    assert!(online.draining_finished.is_empty());
    assert_eq!(slot_pool.available(), 4);
    assert_eq!(kv_pool.available(), 16);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.finished.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
    assert!(shadow_pt.iter().all(|&cell| cell == 16));
}

#[test]
fn test_compute_step_logprob_greedy_and_top_logprobs() {
    let t1 = 42i32;
    let z1 = 20.0f32;
    let t2 = 99i32;
    let z2 = 15.0f32;

    let lp = compute_step_logprob(t1, z1.to_bits(), t2, z2.to_bits(), 2);
    assert_eq!(lp.token, 42);
    assert!(lp.logprob < 0.0 && lp.logprob > -0.01);
    assert_eq!(lp.top_logprobs.len(), 2);
    assert_eq!(lp.top_logprobs[0].token, 42);
    assert_eq!(lp.top_logprobs[1].token, 99);
    assert!(lp.top_logprobs[0].logprob > lp.top_logprobs[1].logprob);

    // top_logprobs: 0 returns empty candidate list
    let lp0 = compute_step_logprob(t1, z1.to_bits(), t2, z2.to_bits(), 0);
    assert_eq!(lp0.top_logprobs.len(), 0);
    assert_eq!(lp0.token, 42);

    // Stochastic sampled token runner up sorting
    let lp_stoch = compute_step_logprob(t2, z2.to_bits(), t1, z1.to_bits(), 2);
    assert_eq!(lp_stoch.token, 99);
    assert!(lp_stoch.logprob < -4.5);
    // Candidate 0 should be t1 (highest probability), candidate 1 should be t2
    assert_eq!(lp_stoch.top_logprobs[0].token, 42);
    assert_eq!(lp_stoch.top_logprobs[1].token, 99);

    // [Wave29B-P2] Masked-out (-inf) runner-up must be omitted from public top_logprobs
    let lp_masked = compute_step_logprob(0, (1.0_f32).to_bits(), 1, f32::NEG_INFINITY.to_bits(), 2);
    assert_eq!(lp_masked.token, 0);
    assert_eq!(lp_masked.logprob, 0.0);
    assert_eq!(lp_masked.top_logprobs.len(), 1);
    assert_eq!(lp_masked.top_logprobs[0].token, 0);
    assert_eq!(lp_masked.top_logprobs[0].logprob, 0.0);

    // [Wave29B-P2] Finite negative runner-up logit must still return both tokens
    let lp_neg_finite = compute_step_logprob(7, (-1.5_f32).to_bits(), 11, (-3.0_f32).to_bits(), 2);
    assert_eq!(lp_neg_finite.token, 7);
    assert_eq!(lp_neg_finite.top_logprobs.len(), 2);
    assert_eq!(lp_neg_finite.top_logprobs[0].token, 7);
    assert_eq!(lp_neg_finite.top_logprobs[1].token, 11);
    assert!(lp_neg_finite.top_logprobs[0].logprob > lp_neg_finite.top_logprobs[1].logprob);
}

#[test]
fn test_pp_1f1b_cohorts_eligible_guards() {
    let slot_pool = SlotPool::new(8);
    let now = Instant::now();
    let make_seq =
        |id: usize, gen_len: usize, target_len: usize, prefilled: usize| ActiveSequence {
            request_id: id,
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
            current_seq_len: prefilled + gen_len,
            last_token: 1,
            generated_tokens: vec![1; gen_len],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: target_len,
            reserved_pages: 1,
            permit_time: now,
            submit_time: now,
            first_token_time: Some(now),
            last_token_time: Some(now),
        };

    // Fewer than 4 sequences -> ineligible
    let small = vec![
        make_seq(0, 1, 32, 4),
        make_seq(1, 1, 32, 4),
        make_seq(2, 1, 32, 4),
    ];
    assert!(!pp_1f1b_cohorts_eligible(&small, 2, 1024, 4));
    drop(small);

    // 4 prompt-complete sequences with headroom -> eligible
    let mut ready = vec![
        make_seq(0, 1, 32, 4),
        make_seq(1, 1, 32, 4),
        make_seq(2, 1, 32, 4),
        make_seq(3, 1, 32, 4),
    ];
    assert!(pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));

    // Near max_ctx margin -> ineligible
    assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 12, 4));

    // Partial prefill in any sequence -> ineligible
    ready[3].prefilled_tokens = 2;
    assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));
    ready[3].prefilled_tokens = 4;

    // Cohort B nearly finished (within width of target_output_len) -> ineligible
    ready[2].generated_tokens = vec![1; 29];
    ready[3].generated_tokens = vec![1; 29];
    assert!(!pp_1f1b_cohorts_eligible(&ready, 2, 1024, 4));
}

#[test]
fn test_should_use_spec_mixed_step_guards() {
    let make_req = |id: usize, prompt_len: usize, age_ms: u64| PendingRequest {
        request_id: id,
        prompt_tokens: vec![7; prompt_len],
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 128,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now() - Duration::from_millis(age_ms),
        submit_time: Instant::now() - Duration::from_millis(age_ms),
    };
    let base_gate = SpecMixedStepGate {
        spec_enabled: true,
        spec_mixed_prefill: true,
        num_spec_tokens: 3,
        decode_active_count: 62,
        total_active_count: 62,
        has_partial_prefill: false,
        max_seqs: 64,
        mixed_cap: 4096,
        max_prefill_coalesce_wait_ms: 25,
    };

    // 1. High-concurrency saturation (active=62/64, 10 queued 1K reqs, free_slots=2 <= 4):
    //    admits via mixed-step immediately even though active > 32 and waiting.len() > 4.
    let mut q = VecDeque::new();
    for i in 0..10 {
        q.push_back(make_req(i, 1280, 0));
    }
    assert!(should_use_spec_mixed_step(base_gate, &q));

    // 2. Single-slot refill (active=63/64, 1 fresh req, age=0ms): free_slots=1 == waiting.len(),
    //    so no coalesce delay is wasted.
    let mut q1 = VecDeque::new();
    q1.push_back(make_req(0, 1280, 0));
    assert!(should_use_spec_mixed_step(
        SpecMixedStepGate {
            decode_active_count: 63,
            total_active_count: 63,
            ..base_gate
        },
        &q1
    ));

    // 3. Large 32K prompt must NOT be chopped into a small 4K mixed-step chunk.
    let mut q_big = VecDeque::new();
    q_big.push_back(make_req(0, 32768, 100));
    assert!(!should_use_spec_mixed_step(base_gate, &q_big));

    // 4. Bulk burst with many free slots (active=4/64, 10 waiting): stay on full prefill step.
    assert!(!should_use_spec_mixed_step(
        SpecMixedStepGate {
            decode_active_count: 4,
            total_active_count: 4,
            ..base_gate
        },
        &q
    ));

    // 5. Partial prefill in flight -> skip mixed-step.
    assert!(!should_use_spec_mixed_step(
        SpecMixedStepGate {
            has_partial_prefill: true,
            ..base_gate
        },
        &q1
    ));
}

#[test]
fn single_dp_gap_is_bounded_by_age_and_capacity() {
    let state = IdleBurstCoalesceState {
        single_dp_gap: Duration::from_millis(4),
        short_burst: false,
        first_gap: Duration::from_millis(2),
        attention_dp_width: 1,
        max_prefill_coalesce_wait_ms: 10,
        max_seqs: 64,
        max_waiting: 64,
        queued_prefill_tokens: 128,
        max_step_tokens: 8192,
        active_empty: true,
        waiting_len: 3,
        front_elapsed: Some(Duration::from_millis(6)),
        last_elapsed: Some(Duration::from_millis(1)),
    };
    let wait = idle_burst_coalesce_remaining;
    let first = IdleBurstCoalesceState {
        waiting_len: 1,
        front_elapsed: Some(Duration::from_millis(1)),
        ..state
    };
    assert_eq!(wait(first), Some(Duration::from_millis(1)));
    assert_eq!(
        wait(IdleBurstCoalesceState {
            waiting_len: 2,
            ..first
        }),
        Some(Duration::from_millis(3))
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            single_dp_gap: Duration::ZERO,
            ..first
        }),
        None
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            first_gap: Duration::from_millis(1),
            ..first
        }),
        None
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            first_gap: Duration::from_millis(9),
            ..first
        }),
        Some(Duration::from_millis(3))
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            waiting_len: 1,
            queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
            ..first
        }),
        None
    );
    let cached = IdleBurstCoalesceState {
        short_burst: true,
        queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
        ..first
    };
    assert_eq!(wait(cached), Some(Duration::from_millis(1)));
    assert_eq!(
        wait(IdleBurstCoalesceState {
            max_step_tokens: cached.queued_prefill_tokens,
            ..cached
        }),
        None
    );
    assert_eq!(
        wait(IdleBurstCoalesceState {
            waiting_len: 2,
            queued_prefill_tokens: IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS,
            ..first
        }),
        Some(Duration::from_millis(3))
    );
    assert_eq!(wait(state), Some(Duration::from_millis(3)));
    assert_eq!(
        wait(IdleBurstCoalesceState {
            front_elapsed: Some(Duration::from_millis(9)),
            ..state
        }),
        Some(Duration::from_millis(1))
    );
    for skip in [
        IdleBurstCoalesceState {
            active_empty: false,
            ..state
        },
        IdleBurstCoalesceState {
            max_seqs: 3,
            ..state
        },
        IdleBurstCoalesceState {
            max_waiting: 3,
            ..state
        },
        IdleBurstCoalesceState {
            max_step_tokens: 128,
            ..state
        },
        IdleBurstCoalesceState {
            max_prefill_coalesce_wait_ms: 0,
            ..state
        },
        IdleBurstCoalesceState {
            front_elapsed: Some(Duration::from_millis(10)),
            ..state
        },
        IdleBurstCoalesceState {
            last_elapsed: Some(Duration::from_millis(4)),
            ..state
        },
        IdleBurstCoalesceState {
            single_dp_gap: Duration::ZERO,
            ..state
        },
    ] {
        assert_eq!(wait(skip), None);
    }
}

#[test]
fn idle_burst_coalesce_remaining_bounds_multi_dp_step1_window() {
    let base = IdleBurstCoalesceState {
        single_dp_gap: Duration::ZERO,
        short_burst: false,
        first_gap: Duration::ZERO,
        attention_dp_width: 2,
        max_prefill_coalesce_wait_ms: 25,
        max_seqs: 64,
        max_waiting: 64,
        queued_prefill_tokens: 128,
        max_step_tokens: 8192,
        active_empty: true,
        waiting_len: 1,
        front_elapsed: Some(Duration::from_micros(100)),
        last_elapsed: Some(Duration::from_micros(100)),
    };
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            attention_dp_width: 1,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            max_prefill_coalesce_wait_ms: 0,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            active_empty: false,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 0,
            front_elapsed: None,
            last_elapsed: None,
            ..base
        }),
        None
    );
    // Never wait when waiting queue is already at max_waiting (prevents spurious HTTP 429).
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            max_waiting: 1,
            waiting_len: 1,
            ..base
        }),
        None
    );
    // Never wait when queued prefill tokens already saturate max_step_tokens.
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 8192,
            waiting_len: 4,
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 64,
            ..base
        }),
        None
    );
    // Single arrival (`waiting_len == 1`) uses a 2.5 ms probe window (sufficient to cover
    // concurrent 32K prompt tokenization without prematurely firing Request #1 alone).
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 1,
            front_elapsed: Some(Duration::from_micros(400)),
            ..base
        }),
        Some(Duration::from_micros(2_100))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            waiting_len: 1,
            front_elapsed: Some(Duration::from_micros(2_500)),
            ..base
        }),
        None
    );
    // Confirmed active burst (`waiting_len >= 2`) keeps extending past 2.5 ms up to 13.5 ms
    // while inter-arrival gap `< 1.2 ms` (so full C32 ~10 ms 32-request bursts coalesce into
    // one 16/DP prefill NPUGraph step instead of splitting in two at 6.5 ms), and fires
    // immediately once inter-arrival silence reaches 1.2 ms after the 2.5 ms initial probe.
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 256,
            waiting_len: 2,
            front_elapsed: Some(Duration::from_micros(400)),
            last_elapsed: Some(Duration::from_micros(100)),
            ..base
        }),
        Some(Duration::from_micros(2_100))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 4_500,
            waiting_len: 30,
            front_elapsed: Some(Duration::from_micros(3_000)),
            last_elapsed: Some(Duration::from_micros(200)),
            ..base
        }),
        Some(Duration::from_micros(1_000))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 4_096,
            waiting_len: 2,
            front_elapsed: Some(Duration::from_micros(2_800)),
            last_elapsed: Some(Duration::from_micros(1_200)),
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            max_prefill_coalesce_wait_ms: 1,
            front_elapsed: Some(Duration::from_micros(400)),
            last_elapsed: Some(Duration::from_micros(400)),
            ..base
        }),
        Some(Duration::from_micros(600))
    );
    // Small bursts (<12) cap at 5.5ms; medium bursts (12..31) extend to 10.5ms; >=32 fires immediately.
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 384,
            waiting_len: 3,
            front_elapsed: Some(Duration::from_micros(5_500)),
            last_elapsed: Some(Duration::from_micros(100)),
            ..base
        }),
        None
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 2_048,
            waiting_len: 16,
            front_elapsed: Some(Duration::from_micros(6_500)),
            last_elapsed: Some(Duration::from_micros(100)),
            ..base
        }),
        Some(Duration::from_micros(1_100))
    );
    assert_eq!(
        idle_burst_coalesce_remaining(IdleBurstCoalesceState {
            queued_prefill_tokens: 4_096,
            waiting_len: 32,
            front_elapsed: Some(Duration::from_micros(4_000)),
            last_elapsed: Some(Duration::from_micros(50)),
            ..base
        }),
        None
    );
}

#[test]
fn retire_and_reclaim_propagate_ledger_violations_instead_of_swallowing() {
    let slot_pool = SlotPool::new(4);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 8);
    let mut ledger = xe_kv::XeLedger::new(8, 2, false).expect("ledger");

    let slot_lease = slot_pool.allocate().expect("slot");
    let kv_lease = kv_pool.allocate(2).expect("2 pages");
    let page_ids = kv_lease.ids().to_vec();
    // Deliberately register pages under a mismatched owner (999) instead of seq request_id (1)
    // so both speculative rewind and retirement encounter real `LedgerViolation::OwnerMismatch`.
    ledger
        .sync_allocate_private(999, &page_ids)
        .expect("sync alloc under wrong owner");

    let mut shadow_pt = vec![8i32; 4 * 4];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 8);

    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease,
        prefix_lease: None,
        kv_leases: kv_lease.split_individual(),
        page_ids,
        prompt_tokens: vec![1; 16],
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cache_key_tokens: None,
        multimodal: None,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 16,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 20,
        last_token: 5,
        generated_tokens: vec![5],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 2,
        reserved_pages: 2,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };

    // 1) Post-EOS suffix rewind must propagate `LedgerViolation`.
    let rewind_err = rewind_post_eos_pages(&mut seq, Some(&mut ledger), &mut page_table)
        .expect_err("rewind_post_eos_pages must propagate ledger violation");
    assert!(
        rewind_err.to_string().contains("XeLedger"),
        "unexpected error: {rewind_err}"
    );

    // 2) Active retirement via `reclaim_stopped_and_cancelled` must propagate `LedgerViolation`.
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; 4],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![5],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::new(AtomicU64::new(1)),
        harvest_scratch: Vec::new(),
    };
    online.slot_to_active[seq.slot_lease.id() as usize] = 0;
    // Align `current_seq_len` so `rewind_post_eos_pages` is a no-op and `retire_active_at` runs.
    seq.current_seq_len = 16;
    online.active.push(seq);
    online.cancelled.insert(1);
    let metrics = OnlineMetrics::default();

    let reclaim_err =
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect_err("reclaim_stopped_and_cancelled must propagate ledger violation");
    assert!(
        reclaim_err.to_string().contains("XeLedger"),
        "unexpected error: {reclaim_err}"
    );
}

#[test]
fn short_prefill_uses_uncached_suffix_and_reserves_sampling_token() {
    let mut history = BurstHistory {
        previous: IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS,
        current: 1,
        ..BurstHistory::default()
    };
    let block = IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS;
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(block as u32).expect("tree");
    let mut req = PendingRequest {
        request_id: 1,
        prompt_tokens: vec![1; block + 1],
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 1,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    assert!(!history.should_wait(&req, &tree, block, block));
    let lease = tree
        .extend_prefix(
            tree.match_prefix(&[]),
            &req.prompt_tokens[..block],
            vec![pool.allocate(1).expect("page")],
        )
        .expect("extend");
    drop(lease);
    let before = tree.peek_prefix_bounded(&req.prompt_tokens, 1);
    assert!(history.should_wait(&req, &tree, block, block));
    assert_eq!(tree.peek_prefix_bounded(&req.prompt_tokens, 1), before);
    req.cache_key_tokens = Some(vec![2; block + 1]);
    assert!(!history.should_wait(&req, &tree, block, block));
    req.cache_key_tokens = None;
    req.prompt_tokens.resize(2 * block, 1);
    assert!(!history.should_wait(&req, &tree, block, block));
    let tail = block + 15;
    req.prompt_tokens.resize(block + tail, 1);
    let budget = tail * history.previous;
    assert!(history.should_wait(&req, &tree, tail, budget));
    assert!(!history.should_wait(&req, &tree, tail, budget - 1));
    assert!(!history.should_wait(&req, &tree, tail - 1, budget));
    req.cache_key_tokens = Some(vec![2; block + tail]);
    assert!(!history.should_wait(&req, &tree, budget, budget));
    req.cache_key_tokens = None;
    req.prompt_tokens.truncate(block);
    assert_eq!(req.uncached_prompt_tokens(&tree), block);

    req.prompt_tokens.truncate(7);
    assert!(history.should_wait(&req, &tree, block, block));
    for _ in 0..IDLE_MULTI_DP_IMMEDIATE_BATCH_SEQS {
        history.observe_submit(false, false);
    }
    history.observe_submit(true, false);
    assert!(!history.should_wait(&req, &tree, block, block));
    req.prompt_tokens.resize(block + 1, 1);
    assert!(history.should_wait(&req, &tree, block, block));
    let waiting = VecDeque::from([req]);
    assert_eq!(
        idle_prefill_estimate(&waiting, block * 2, block, None),
        block + 1
    );
    assert_eq!(
        idle_prefill_estimate(&waiting, block * 2, block, Some(&tree)),
        1
    );
    assert_eq!(
        tree.peek_prefix_bounded(&waiting[0].prompt_tokens, 1),
        before
    );
}

#[test]
fn isolated_requests_skip_idle_wait_until_overlap_is_observed() {
    let mut history = BurstHistory::default();
    for _ in 0..3 {
        history.observe_submit(true, false);
        assert!(!history.expect_overlap());
    }
    history.observe_submit(false, false);
    assert!(history.expect_overlap());
    history.observe_submit(true, false);
    assert!(history.expect_overlap());
    history.observe_submit(true, false);
    assert!(!history.expect_overlap());
}

#[test]
fn apc_prefix_hit_coalesces_after_isolated_prewarm() {
    let mut history = BurstHistory::default();
    // Simulate a cold c=1 prewarm followed by the first request of a shared-prefix c=8 burst.
    history.observe_submit(true, false);
    history.observe_submit(true, true);
    assert!(!history.expect_overlap());

    let block = IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS;
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(block as u32).expect("tree");
    let shared_prefix = vec![7i32; block * 4];
    let pages = (0..4)
        .map(|_| pool.allocate(1).expect("page"))
        .collect::<Vec<_>>();
    let lease = tree
        .extend_prefix(tree.match_prefix(&[]), &shared_prefix, pages)
        .expect("extend");
    drop(lease);

    let mut prompt = shared_prefix;
    prompt.extend_from_slice(&[9i32; 527]);
    let gap = Duration::from_millis(10);
    let warm_req = PendingRequest {
        request_id: 2,
        prompt_tokens: prompt,
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 512,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    let burst_tree =
        adaptive_idle_burst_tree(Some(&tree), true, gap, true, &history, Some(&warm_req));
    assert!(burst_tree.is_some());
    let short_burst = burst_tree.is_some_and(|t| history.should_wait(&warm_req, t, 16_384, 16_384));
    assert!(short_burst);
    let wait_rem = idle_burst_coalesce_remaining(IdleBurstCoalesceState {
        short_burst,
        single_dp_gap: gap,
        first_gap: gap,
        attention_dp_width: 1,
        max_prefill_coalesce_wait_ms: 25,
        max_seqs: 64,
        max_waiting: 64,
        queued_prefill_tokens: 527,
        max_step_tokens: 16_384,
        active_empty: true,
        waiting_len: 1,
        front_elapsed: Some(Duration::ZERO),
        last_elapsed: Some(Duration::ZERO),
    });
    assert!(wait_rem.is_some());

    // Cold long prompt after isolated prewarm must NOT enter adaptive idle wait.
    let cold_req = PendingRequest {
        request_id: 3,
        prompt_tokens: vec![42i32; block * 4],
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 512,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };
    assert!(
        adaptive_idle_burst_tree(Some(&tree), true, gap, true, &history, Some(&cold_req)).is_none()
    );
    // Disabled adaptive flag or non-empty active batch also skips burst coalescing.
    assert!(
        adaptive_idle_burst_tree(Some(&tree), false, gap, true, &history, Some(&warm_req))
            .is_none()
    );
    assert!(
        adaptive_idle_burst_tree(Some(&tree), true, gap, false, &history, Some(&warm_req))
            .is_none()
    );
}

#[test]
fn steady_warm_c1_skips_idle_wait_while_interleaved_prewarm_bursts_coalesce() {
    let block = IDLE_SINGLE_DP_LONG_PROMPT_BYPASS_TOKENS;
    let pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, 16);
    let tree = PrefixTree::new(block as u32).expect("tree");
    let shared_prefix = vec![7i32; block * 4];
    let pages = (0..4)
        .map(|_| pool.allocate(1).expect("page"))
        .collect::<Vec<_>>();
    let lease = tree
        .extend_prefix(tree.match_prefix(&[]), &shared_prefix, pages)
        .expect("extend");
    drop(lease);

    let mut prompt = shared_prefix;
    prompt.extend_from_slice(&[9i32; 527]);
    let gap = Duration::from_millis(10);
    let warm_req = PendingRequest {
        request_id: 10,
        prompt_tokens: prompt,
        cache_key_tokens: None,
        multimodal: None,
        target_output_len: 512,
        sampling: SamplingParams::default(),
        constraint: None,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
    };

    // 1. Steady warm c=1 after a cold prewarm: probes once on r1, then r2/r3 skip idle wait.
    let mut c1 = BurstHistory::default();
    c1.observe_submit(true, false); // cold prewarm
    c1.observe_submit(true, true); // warm c=1 r1
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c1, Some(&warm_req)).is_some());
    c1.observe_submit(true, true); // warm c=1 r2 (or per-round warm prewarm)
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c1, Some(&warm_req)).is_none());
    c1.observe_submit(true, true); // warm c=1 r3
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c1, Some(&warm_req)).is_none());

    // 2. Repeated c=8 warm bursts with a single-request warm prewarm between every round.
    let mut c8 = BurstHistory::default();
    c8.observe_submit(true, false); // r1 cold prewarm
    c8.observe_submit(true, true); // r1 req #1
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_some());
    for _ in 1..8 {
        c8.observe_submit(false, true);
    }
    // Round 2: warm c=1 prewarm followed by r2 req #1 must still coalesce.
    c8.observe_submit(true, true); // r2 warm prewarm (single request)
    c8.observe_submit(true, true); // r2 req #1
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_some());
    for _ in 1..8 {
        c8.observe_submit(false, true);
    }

    // 3. Transition from c=8 burst to steady warm c=1 without a cold prewarm decays after
    // two isolated APC requests.
    c8.observe_submit(true, true); // single warm #1
    c8.observe_submit(true, true); // single warm #2 (still probes once after burst)
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_some());
    c8.observe_submit(true, true); // single warm #3 -> steady c=1, no idle wait
    assert!(adaptive_idle_burst_tree(Some(&tree), true, gap, true, &c8, Some(&warm_req)).is_none());
}

#[test]
fn mixed_step_workload_credits_both_prefill_and_decode_with_exact_variances() {
    let slot_pool = SlotPool::new(8);
    let now = Instant::now();
    let make_prefill =
        |id: usize, prompt_len: usize, computed: usize, prefilled: usize| ActiveSequence {
            request_id: id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![1; prompt_len],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: prefilled,
            computed_prompt_tokens: computed,
            cached_prefix_tokens: computed,
            initial_uncached_prompt_tokens: prompt_len - computed,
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
            target_output_len: 16,
            reserved_pages: 4,
            permit_time: now,
            submit_time: now,
            first_token_time: None,
            last_token_time: None,
        };
    let make_decode = |id: usize, kv_before: usize, staged: Option<(usize, usize)>| {
        let cur_len = match staged {
            Some((start, k)) => start + 1 + k,
            None => kv_before + 1,
        };
        ActiveSequence {
            request_id: id,
            slot_lease: slot_pool.allocate().expect("slot"),
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![2; 16],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 16,
            computed_prompt_tokens: 16,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 16,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: cur_len,
            last_token: 7,
            generated_tokens: vec![7],
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: staged,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 64,
            reserved_pages: 8,
            permit_time: now,
            submit_time: now,
            first_token_time: Some(now),
            last_token_time: Some(now),
        }
    };

    // Mixed step: 2 prefill sequences (lengths 0+100 -> mean 50, 40+60 -> mean 70; var = 100.0)
    // and 2 decode sequences (kv=100, kv=300; mean=200, var=10000.0; one with 3 speculative drafts).
    let active = vec![
        make_prefill(1, 100, 0, 100),
        make_prefill(2, 100, 40, 100),
        make_decode(3, 100, None),
        make_decode(4, 300, Some((300, 3))),
    ];
    let mut w = build_step_workload(&active, 40, 165, 256, 4_200, 1_700_000_000_000);
    w.accepted_tokens = 2;
    w.emitted_tokens = 4;

    assert!(w.is_mixed);
    assert_eq!(w.prefill_requests, 2);
    assert_eq!(w.prefill_uncached_tokens, 160);
    assert_eq!(w.prefill_cached_tokens, 40);
    assert_eq!(w.prefill_restored_tokens, 40);
    assert_eq!(w.decode_requests, 2);
    assert_eq!(w.decode_kv_tokens, 400);
    assert!((w.var_prefill_length - 100.0).abs() < 1e-9);
    assert!((w.var_decode_kv_tokens - 10_000.0).abs() < 1e-9);
    assert_eq!(w.draft_tokens, 3);
    assert_eq!(w.verified_tokens, 5);
    assert_eq!(w.scheduled_rows, 165);
    assert_eq!(w.graph_rows, 256);

    let metrics = OnlineMetrics::default();
    metrics.record_step_workload(w);
    // Mixed step MUST credit both prefill AND decode counters + step_mixed_count + decode KV tokens!
    assert_eq!(metrics.step_mixed_count.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.step_prefill_count.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.step_decode_count.load(Ordering::Relaxed), 1);
    assert_eq!(
        metrics.step_prefill_uncached_tokens.load(Ordering::Relaxed),
        160
    );
    assert_eq!(
        metrics.step_prefill_cached_tokens.load(Ordering::Relaxed),
        40
    );
    assert_eq!(
        metrics.step_prefill_restored_tokens.load(Ordering::Relaxed),
        40
    );
    assert_eq!(metrics.step_decode_tokens.load(Ordering::Relaxed), 2);
    assert_eq!(metrics.step_decode_kv_tokens.load(Ordering::Relaxed), 400);
    assert_eq!(
        metrics.scheduled_decode_kv_tokens.load(Ordering::Relaxed),
        400
    );
    assert!((metrics.scheduled_prefill_length_variance() - 100.0).abs() < 1e-9);
    assert!((metrics.scheduled_decode_kv_variance() - 10_000.0).abs() < 1e-9);
    assert_eq!(metrics.recent_step_workloads().len(), 1);
    assert_eq!(metrics.recent_step_samples().len(), 1);
}

#[test]
fn queued_workload_tally_tracks_prefill_decode_refresh_and_variances_in_o1() {
    let mut tally = QueuedWorkloadTally::default();
    assert!(tally.is_empty());
    assert_eq!(tally.summary(), QueuedWorkload::default());

    // Add 2 prefill requests (lengths 100 and 300 -> sum=400, pop var=10000).
    tally.add(1, false, 100);
    tally.add(2, false, 300);
    // Add 2 preempted decode requests (KV lengths 50 and 150 -> sum=200, pop var=2500).
    tally.add(3, true, 50);
    tally.add(4, true, 150);

    let s = tally.summary();
    assert_eq!(s.num_prefill_requests, 2);
    assert_eq!(s.sum_prefill_tokens, 400);
    assert!((s.var_prefill_length - 10_000.0).abs() < 1e-9);
    assert_eq!(s.num_decode_requests, 2);
    assert_eq!(s.sum_decode_kv_tokens, 200);
    assert!((s.var_decode_kv_tokens - 2_500.0).abs() < 1e-9);

    // Refresh request 2 from prefill(300) -> decode(250) moves buckets cleanly.
    tally.refresh(2, true, 250);
    let s2 = tally.summary();
    assert_eq!(s2.num_prefill_requests, 1);
    assert_eq!(s2.sum_prefill_tokens, 100);
    assert_eq!(s2.var_prefill_length, 0.0);
    assert_eq!(s2.num_decode_requests, 3);
    assert_eq!(s2.sum_decode_kv_tokens, 450);

    // Discard all requests -> exact zero sums and variances (no drift/underflow).
    for id in [1, 2, 3, 4, 999] {
        tally.discard(id);
    }
    assert!(tally.is_empty());
    assert_eq!(tally.summary(), QueuedWorkload::default());
}

#[test]
fn engine_activity_state_tracks_idle_busy_transitions_and_timestamps_lock_free() {
    let metrics = OnlineMetrics::default();
    let t0 = Instant::now();
    let s0 = metrics.activity_snapshot_at(t0);
    assert!(s0.is_idle);
    assert_eq!(s0.idle_transitions_total, 0);

    // 200ms idle -> transition to Executing.
    let t1 = t0 + Duration::from_millis(200);
    metrics.transition_activity_at(EngineActivityState::Executing, t1);
    // Repeated transition to same state is a no-op.
    metrics.transition_activity_at(
        EngineActivityState::Executing,
        t1 + Duration::from_millis(50),
    );
    let s1 = metrics.activity_snapshot_at(t1 + Duration::from_millis(300));
    assert!(!s1.is_idle);
    assert_eq!(s1.idle_transitions_total, 1);
    assert!(s1.idle_seconds_total >= 0.19);
    assert!(s1.busy_seconds_total >= 0.29);
    assert!((s1.draining_seconds_total - 0.0).abs() < 1e-9);

    // Executing -> Draining stays non-idle (no idle transition increment),
    // and accumulates live draining time mutually exclusively from active execution.
    let t2 = t1 + Duration::from_millis(300);
    metrics.transition_activity_at(EngineActivityState::Draining, t2);
    let s2_live = metrics.activity_snapshot_at(t2 + Duration::from_millis(60));
    assert!(!s2_live.is_idle);
    assert_eq!(s2_live.idle_transitions_total, 1);
    assert!(s2_live.draining_seconds_total >= 0.055 && s2_live.draining_seconds_total < 0.12);
    assert!(s2_live.busy_seconds_total >= 0.29 && s2_live.busy_seconds_total < 0.35);

    // Draining -> Idle after 100ms increments idle transitions to 2.
    let t3 = t2 + Duration::from_millis(100);
    metrics.transition_activity_at(EngineActivityState::Idle, t3);
    metrics.record_step_completed_at_unix_secs(1_735_000_000.5);

    let s3 = metrics.activity_snapshot_at(t3 + Duration::from_millis(100));
    assert!(s3.is_idle);
    assert_eq!(s3.idle_transitions_total, 2);
    assert!(s3.busy_seconds_total >= 0.29 && s3.busy_seconds_total < 0.40);
    assert!(s3.draining_seconds_total >= 0.09 && s3.draining_seconds_total < 0.20);
    assert!(s3.idle_seconds_total >= 0.29);
    let total_secs = s3.idle_seconds_total + s3.busy_seconds_total + s3.draining_seconds_total;
    assert!((0.68..0.85).contains(&total_secs));
    assert!((s3.last_completed_step_timestamp_seconds - 1_735_000_000.5).abs() < 1e-6);
}

#[test]
fn per_position_spec_metrics_record_proposed_and_accepted_counts() {
    let metrics = OnlineMetrics::default();
    // 5 proposed, 3 accepted -> positions 1..5 proposed, positions 1..3 accepted.
    metrics.record_spec_position_outcomes(5, 3);
    // 3 proposed, 0 accepted -> positions 1..3 proposed, 0 accepted.
    metrics.record_spec_position_outcomes(3, 0);
    // 7 proposed, 7 accepted -> positions 1..7 proposed and accepted.
    metrics.record_spec_position_outcomes(7, 7);

    let expected_proposed = [3u64, 3, 3, 2, 2, 1, 1];
    let expected_accepted = [2u64, 2, 2, 1, 1, 1, 1];
    for pos in 0..MAX_SPEC_POSITION_DEPTH {
        assert_eq!(
            metrics.spec_proposed_by_position[pos].load(Ordering::Relaxed),
            expected_proposed[pos],
            "mismatch proposed at position {}",
            pos + 1
        );
        assert_eq!(
            metrics.spec_accepted_by_position[pos].load(Ordering::Relaxed),
            expected_accepted[pos],
            "mismatch accepted at position {}",
            pos + 1
        );
    }
}

#[test]
fn fault_matrix_cancel_mid_prefill_leaks_zero_slots_pages_checkpoints_or_ledger() {
    let max_seqs = 4usize;
    let max_pages_per_seq = 8usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 24usize;
    let ckpt_capacity = 4usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let ckpt_pool = BlockPool::new(CacheGroupKind::RecurrentState, ckpt_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, true).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_sink = Arc::clone(&events);

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: Some(11),
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 1,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| events_sink.lock().expect("lock").push(ev)),
            first_token: FirstToken::Waiting,
            last_token_time: None,
        },
    );

    // Admit a 96-token prompt mid-prefill (only first 32 tokens / 2 KV pages + 1 checkpoint staged).
    let slot = slot_pool.allocate().expect("slot");
    let slot_id = slot.id() as usize;
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![9; 96],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 32,
        computed_prompt_tokens: 32,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 96,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: vec![(32, ckpt_pool.allocate(1).expect("ckpt"))],
        checkpoint_alloc_stopped: false,
        current_seq_len: 32,
        last_token: 9,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 16,
        reserved_pages: 7,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    let mut evictions = 0u64;
    seq.ensure_kv_pages_with_cache(
        32,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool,
        None,
        &mut evictions,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("mid-prefill pages");
    assert_eq!(seq.page_ids.len(), 2);
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq);

    // Cancel mid-prefill before remaining prompt chunks execute.
    online.cancelled.insert(1);
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("reclaim mid-prefill")
    );
    assert!(online.active.is_empty());
    assert!(online.meta.is_empty());
    assert!(online.pre_staged.is_none());
    assert_eq!(online.slot_to_active[slot_id], usize::MAX);
    assert_eq!(slot_pool.available(), max_seqs);
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(ckpt_pool.available(), ckpt_capacity);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert!(shadow_pt.iter().all(|&c| c == dummy_page));
    ledger.verify_full_conservation().expect("ledger");
    assert_eq!(ledger.counts().free, kv_capacity);
    assert_eq!(ledger.counts().private, 0);
    assert!(matches!(
        events.lock().expect("lock").as_slice(),
        [LoopEvent::Finished {
            request_id: 1,
            reason: LoopFinishReason::Cancelled,
            cached_tokens: 0,
        }]
    ));
}

#[test]
fn fault_matrix_cancel_after_decode_ahead_discards_stale_output_and_isolates_reused_slot() {
    let max_seqs = 1usize; // Force immediate reuse of slot 0.
    let max_pages_per_seq = 4usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 16usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let mut spec = SpeculativeConfig::default();

    let events_a = Arc::new(Mutex::new(Vec::new()));
    let sink_a = Arc::clone(&events_a);
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: Some((77, false)),
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 2,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_a.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );
    let slot_a = slot_pool.allocate().expect("slot a");
    let slot_id = slot_a.id() as usize;
    let mut seq_a = ActiveSequence {
        request_id: 1,
        slot_lease: slot_a,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![10; 8],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 8,
        computed_prompt_tokens: 8,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 8,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 10,
        last_token: 42,
        generated_tokens: vec![42],
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: Some((9, 2)),
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 32,
        reserved_pages: 3,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    let mut evictions = 0u64;
    seq_a
        .ensure_kv_pages_with_cache(
            10,
            page_block_tokens,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("pages a");
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq_a);

    // Cancel seq A while decode-ahead step 77 is in flight.
    online.cancelled.insert(1);
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    assert!(
        !reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("defer reclaim")
    );
    assert_eq!(
        online.draining_finished.get(&1),
        Some(&LoopFinishReason::Cancelled)
    );

    // Stale output arrives from in-flight decode-ahead step 77 for slot 0 -> MUST be discarded!
    online.harvest_scratch.clear();
    online.harvest_scratch.push(HarvestedOutput {
        req_slot: slot_id as u32,
        accepted_tokens: [999, 998, 0, 0, 0, 0, 0, 0],
        accepted_len: 2,
        accepted_logprobs_bits: [0; 8],
        next_draft_tokens: [0; 8],
        next_draft_len: 0,
        runner_up_token: -1,
        runner_up_logprob_bits: 0,
    });
    let (acc, emitted) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("discard stale");
    assert_eq!((acc, emitted), (0, 0));
    assert!(
        events_a.lock().expect("lock").is_empty(),
        "stale token must never be emitted to cancelled sequence A"
    );
    assert!(online.active[0].staged_verify.is_none());

    // In-flight step drains -> retire A cleanly.
    online.published_ahead = None;
    assert!(
        retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("retire a")
    );
    assert!(online.active.is_empty());
    assert_eq!(slot_pool.available(), 1);
    assert_eq!(kv_pool.available(), kv_capacity);

    // A late/unmapped stale output for slot 0 while idle is also safely ignored.
    let (acc2, emitted2) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("ignore unmapped slot");
    assert_eq!((acc2, emitted2), (0, 0));
    assert!(shadow_pt.iter().all(|&c| c == dummy_page));

    // Immediately reuse slot 0 for Request B and verify complete isolation.
    let events_b = Arc::new(Mutex::new(Vec::new()));
    let sink_b = Arc::clone(&events_b);
    pending.fetch_add(1, Ordering::Relaxed);
    online.meta.insert(
        2,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_b.lock().expect("lock").push(ev)),
            first_token: FirstToken::Waiting,
            last_token_time: None,
        },
    );
    let slot_b = slot_pool.allocate().expect("reuse slot 0");
    assert_eq!(slot_b.id() as usize, slot_id);
    let mut seq_b = ActiveSequence {
        request_id: 2,
        slot_lease: slot_b,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![20; 6],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 6,
        computed_prompt_tokens: 6,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 6,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 7,
        last_token: 20,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 1,
        reserved_pages: 2,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    seq_b
        .ensure_kv_pages_with_cache(
            7,
            page_block_tokens,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("pages b");
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq_b);

    online.harvest_scratch.clear();
    online.harvest_scratch.push(HarvestedOutput {
        req_slot: slot_id as u32,
        accepted_tokens: [123, 0, 0, 0, 0, 0, 0, 0],
        accepted_len: 1,
        accepted_logprobs_bits: [0; 8],
        next_draft_tokens: [0; 8],
        next_draft_len: 0,
        runner_up_token: -1,
        runner_up_logprob_bits: 0,
    });
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let (_, emitted_b) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("harvest b");
    assert_eq!(emitted_b, 1);
    assert!(
        retire_completed_sequences(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("retire b")
    );
    let b_ev = events_b.lock().expect("lock");
    assert!(matches!(
        b_ev.as_slice(),
        [
            LoopEvent::Token {
                request_id: 2,
                token: 123,
                ..
            },
            LoopEvent::Finished {
                request_id: 2,
                reason: LoopFinishReason::Length,
                ..
            }
        ]
    ));
    assert_eq!(slot_pool.available(), 1);
    assert_eq!(kv_pool.available(), kv_capacity);
    ledger.verify_full_conservation().expect("ledger");
}

#[test]
fn fault_matrix_partial_draft_accept_and_cancel_publishes_only_committed_prefix_to_apc() {
    let max_seqs = 2usize;
    let max_pages_per_seq = 8usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 16usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut tree = PrefixTree::with_pages_per_node(16, 1).expect("tree");
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let mut spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 4,
        ..SpeculativeConfig::default()
    };

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 2,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink.lock().expect("lock").push(ev)),
            first_token: FirstToken::Observed,
            last_token_time: Some(Instant::now()),
        },
    );

    // 32-token committed prompt (2 full APC pages) + staged verify of 4 drafts at pos=30..35
    // spanning onto a 3rd speculative KV page (`current_seq_len = 35` -> 3 pages).
    let slot = slot_pool.allocate().expect("slot");
    let slot_id = slot.id() as usize;
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: Some(tree.match_prefix(&[])),
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: (100..132).collect(),
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 32,
        computed_prompt_tokens: 0,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 32,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 35,
        last_token: 131,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: vec![501, 502, 503, 504],
        dspark_ctx_valid: true,
        staged_verify: Some((30, 4)),
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 16,
        reserved_pages: 4,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: Some(Instant::now()),
        last_token_time: Some(Instant::now()),
    };
    let mut evictions = 0u64;
    seq.ensure_kv_pages_with_cache(
        35,
        page_block_tokens,
        max_pages_per_seq,
        &kv_pool,
        Some(&mut tree),
        &mut evictions,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("pages including speculative suffix");
    assert_eq!(seq.page_ids.len(), 3);
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq);

    // Promote committed prompt prefix (all 2 complete 16-token prompt pages = 32 tokens;
    // the 3rd speculative suffix page must NOT be published to APC).
    promote_completed_prefixes_in_batch(
        &mut online.active,
        Some(&mut tree),
        false,
        false,
        1,
        max_pages_per_seq,
        Some(&mut ledger),
        &mut shadow_pt,
        &mut dirty,
    )
    .expect("promote committed prefix");
    assert_eq!(tree.cached_kv_pages(), 2);

    // Harvest partial draft accept: accepted_len = 2 (1 target + 1 draft accepted, 3 rejected).
    // `current_seq_len` rewinds from 35 -> 32 (2 pages), freeing the 3rd speculative page!
    online.harvest_scratch.clear();
    online.harvest_scratch.push(HarvestedOutput {
        req_slot: slot_id as u32,
        accepted_tokens: [700, 501, 0, 0, 0, 0, 0, 0],
        accepted_len: 2,
        accepted_logprobs_bits: [0; 8],
        next_draft_tokens: [0; 8],
        next_draft_len: 0,
        runner_up_token: -1,
        runner_up_logprob_bits: 0,
    });
    let mut page_table = ShadowPageTableHandle::new(
        &mut shadow_pt,
        &mut dirty,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    let (acc_drafts, emitted) = apply_harvested_outputs(
        &mut online,
        &metrics,
        &mut spec,
        &mut page_table,
        Some(&mut ledger),
        Instant::now(),
    )
    .expect("partial accept harvest");
    assert_eq!(acc_drafts, 1);
    assert_eq!(emitted, 2);
    assert_eq!(online.active[0].current_seq_len, 32);
    assert_eq!(online.active[0].page_ids.len(), 2);
    assert_eq!(
        metrics.spec_proposed_by_position[0].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.spec_proposed_by_position[3].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.spec_accepted_by_position[0].load(Ordering::Relaxed),
        1
    );
    assert_eq!(
        metrics.spec_accepted_by_position[1].load(Ordering::Relaxed),
        0
    );

    // Immediately cancel right after partial accept.
    online.cancelled.insert(1);
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, Some(&mut ledger), &mut online, &metrics)
            .expect("cancel after partial accept")
    );
    assert!(online.active.is_empty());
    // Only the 2 committed prompt prefix pages remain in APC (unpinned & evictable);
    // the 3rd speculative suffix page was rewound and never entered APC.
    assert_eq!(tree.cached_kv_pages(), 2);
    assert_eq!(tree.evictable_kv_pages(), 2);
    assert_eq!(kv_pool.available() + tree.cached_kv_pages(), kv_capacity);
    let mut extended_probe: Vec<i32> = (100..132).collect();
    extended_probe.extend_from_slice(&[700, 501, 502, 503, 504]);
    let (matched_committed, _) = tree.peek_prefix_bounded(&extended_probe, 3);
    assert_eq!(matched_committed, 2);
    // Evicting APC returns every single physical KV page to free in both pool and ledger.
    for victim in tree.evict_lru_victims(usize::MAX) {
        for &pid in victim.lease.ids() {
            ledger.release_shared_ref(pid).expect("evict");
        }
    }
    assert_eq!(kv_pool.available(), kv_capacity);
    assert_eq!(slot_pool.available(), max_seqs);
    ledger
        .verify_full_conservation()
        .expect("ledger conservation");
    assert_eq!(ledger.counts().free, kv_capacity);
}

#[test]
fn fault_matrix_rapid_slot_reuse_isolation_across_64_cycles() {
    let max_seqs = 1usize;
    let max_pages_per_seq = 4usize;
    let page_block_tokens = 16usize;
    let kv_capacity = 12usize;
    let dummy_page = kv_capacity as i32;

    let slot_pool = SlotPool::new(max_seqs as u32);
    let kv_pool = BlockPool::new(CacheGroupKind::GlobalAndIndex, kv_capacity);
    let mut ledger = xe_kv::XeLedger::new(kv_capacity, 2, false).expect("ledger");
    let mut shadow_pt = vec![dummy_page; max_seqs * max_pages_per_seq];
    let mut dirty = EMPTY_DIRTY_PT_SLOTS;
    let pending = Arc::new(AtomicU64::new(0));
    let metrics = OnlineMetrics::default();
    let mut spec = SpeculativeConfig::default();

    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::new(),
        eos_tokens: vec![2],
        next_request_id: 1,
        max_waiting: 8,
        pre_staged: None,
        published_ahead: None,
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 0,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: Vec::new(),
    };

    for cycle in 1..=64u64 {
        let req_events: Arc<Mutex<Vec<LoopEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let sink_ref = Arc::clone(&req_events);
        pending.fetch_add(1, Ordering::Relaxed);
        online.meta.insert(
            cycle,
            OnlineSequenceMeta {
                sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
                first_token: FirstToken::Waiting,
                last_token_time: None,
            },
        );
        online.queued_tally.add(cycle, false, 12);
        online.queued_tally.discard(cycle);

        let slot = slot_pool.allocate().expect("slot 0");
        assert_eq!(slot.id(), 0);
        // Shadow page table row must be completely clean before every new occupant.
        assert!(shadow_pt.iter().all(|&c| c == dummy_page));

        let mut seq = ActiveSequence {
            request_id: cycle as usize,
            slot_lease: slot,
            prefix_lease: None,
            kv_leases: Vec::new(),
            page_ids: Vec::new(),
            prompt_tokens: vec![cycle as i32; 12],
            cache_key_tokens: None,
            multimodal: None,
            prefilled_tokens: 12,
            computed_prompt_tokens: 12,
            cached_prefix_tokens: 0,
            initial_uncached_prompt_tokens: 12,
            chunk_share_ceded_tokens: 0,
            restore_checkpoint_id: -1,
            pending_checkpoints: Vec::new(),
            checkpoint_alloc_stopped: false,
            current_seq_len: 13,
            last_token: cycle as i32,
            generated_tokens: Vec::new(),
            generated_top2: Vec::new(),
            ngram_index: None,
            pending_draft_tokens: Vec::new(),
            dspark_ctx_valid: true,
            staged_verify: None,
            sampling: SamplingParams::default(),
            constraint: None,
            target_output_len: 2,
            reserved_pages: 2,
            permit_time: Instant::now(),
            submit_time: Instant::now(),
            first_token_time: None,
            last_token_time: None,
        };
        let mut evictions = 0u64;
        seq.ensure_kv_pages_with_cache(
            13,
            page_block_tokens,
            max_pages_per_seq,
            &kv_pool,
            None,
            &mut evictions,
            Some(&mut ledger),
            &mut shadow_pt,
            &mut dirty,
        )
        .expect("cycle kv");
        online.slot_to_active[0] = 0;
        online.active.push(seq);

        let mut page_table = ShadowPageTableHandle::new(
            &mut shadow_pt,
            &mut dirty,
            page_block_tokens,
            max_pages_per_seq,
            dummy_page,
        );
        let cycle_tok = (1000 + cycle) as i32;
        online.harvest_scratch.clear();
        online.harvest_scratch.push(HarvestedOutput {
            req_slot: 0,
            accepted_tokens: [cycle_tok, 0, 0, 0, 0, 0, 0, 0],
            accepted_len: 1,
            accepted_logprobs_bits: [0; 8],
            next_draft_tokens: [0; 8],
            next_draft_len: 0,
            runner_up_token: -1,
            runner_up_logprob_bits: 0,
        });
        apply_harvested_outputs(
            &mut online,
            &metrics,
            &mut spec,
            &mut page_table,
            Some(&mut ledger),
            Instant::now(),
        )
        .expect("cycle harvest");

        if cycle % 2 == 0 {
            online.cancelled.insert(cycle);
            assert!(
                reclaim_stopped_and_cancelled(
                    &mut page_table,
                    Some(&mut ledger),
                    &mut online,
                    &metrics
                )
                .expect("cycle cancel")
            );
        } else {
            // Emit EOS on second step so odd cycles retire naturally.
            online.harvest_scratch.clear();
            online.harvest_scratch.push(HarvestedOutput {
                req_slot: 0,
                accepted_tokens: [2, 0, 0, 0, 0, 0, 0, 0],
                accepted_len: 1,
                accepted_logprobs_bits: [0; 8],
                next_draft_tokens: [0; 8],
                next_draft_len: 0,
                runner_up_token: -1,
                runner_up_logprob_bits: 0,
            });
            apply_harvested_outputs(
                &mut online,
                &metrics,
                &mut spec,
                &mut page_table,
                Some(&mut ledger),
                Instant::now(),
            )
            .expect("cycle eos harvest");
            assert!(
                retire_completed_sequences(
                    &mut page_table,
                    Some(&mut ledger),
                    &mut online,
                    &metrics
                )
                .expect("cycle retire")
            );
        }

        // Every event received by this cycle's sink MUST carry `request_id == cycle`.
        let recorded = req_events.lock().expect("lock");
        assert!(!recorded.is_empty());
        for ev in recorded.iter() {
            let ev_id = match ev {
                LoopEvent::Token { request_id, .. }
                | LoopEvent::Finished { request_id, .. }
                | LoopEvent::Failed { request_id, .. } => *request_id,
            };
            assert_eq!(ev_id, cycle, "cross-request event leak detected");
        }
        assert_eq!(online.slot_to_active[0], usize::MAX);
        assert_eq!(slot_pool.available(), 1);
        assert_eq!(kv_pool.available(), kv_capacity);
        ledger.verify_full_conservation().expect("cycle ledger");
    }

    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert!(online.queued_tally.is_empty());
    assert_eq!(online.queued_tally.summary(), QueuedWorkload::default());
}

fn make_in_memory_engine_config(
    label: &str,
    speculative: SpeculativeConfig,
    num_kv_pages: u32,
    dram_kv_blocks: usize,
) -> crate::EngineConfig {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    crate::EngineConfig {
        shm_name: format!("xe_test_{label}_{}_{id}", std::process::id()),
        geometry: xe_wire::ShmGeometry {
            world_size: 1,
            max_seqs: 4,
            max_step_tokens: 64,
            max_decoder_rows: 64,
            max_pages_per_seq: 16,
            page_block_tokens: 16,
            spec_verify_width: if speculative.enabled() {
                speculative.num_speculative_tokens as u32 + 1
            } else {
                4
            },
        },
        max_prefill_chunk: 64,
        steps: 1,
        token_counts: vec![1],
        launch: crate::WorkerLaunchConfig {
            python_executable: std::path::PathBuf::from("python3"),
            worker_root: std::path::PathBuf::from("."),
            adaptive_wheel: None,
            hidden_size: 64,
            output_features: 64,
            router_experts: 4,
            router_top_k: 1,
            allreduce_blocks: 1,
            allreduce_threads: 32,
            allreduce_blocks_explicit: false,
            allreduce_threads_explicit: false,
            model_dir: None,
            num_kv_pages,
            kv_calibration: None,
            num_recurrent_checkpoints: 0,
            dram_kv_blocks,
            swa_kv_pages: 0,
            max_model_len: Some(256),
            disable_vision: true,
            ep_placement_scope: "group".to_owned(),
            ep_active_extra_replicas: 0,
            shared_l2: xe_kv::SharedL2Config::default(),
            attention_dp_width: 1,
            cancel_flag: None,
        },
        speculative,
        ready_timeout: Duration::from_secs(2),
        step_timeout: Duration::from_secs(2),
        heartbeat_timeout: Duration::from_secs(5),
    }
}

#[test]
fn worker_kv_transfer_error_prevents_apc_publish_drains_stale_outputs_and_releases_ledger_resources()
 {
    let cfg = make_in_memory_engine_config("kv_err", SpeculativeConfig::default(), 16, 4);
    let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("in-memory engine");
    engine.enable_prefix_caching(1, 0).expect("enable apc");
    let dram_cfg = xe_kv::DramTierConfig::enabled(4, 0.25).expect("dram cfg");
    engine
        .enable_dram_kv_cache(dram_cfg)
        .expect("enable dram cache");

    // Seed Host DRAM index with one 16-token prefix block that will be requested for H2D reload.
    let prompt: Vec<i32> = (100..133).collect();
    {
        let dram = engine.dram_cache.as_mut().expect("dram cache");
        let op = dram
            .admit_victim(prompt[..16].to_vec(), 0)
            .expect("admit victim into dram");
        assert!(!op.is_h2d);
    }

    // Also attach an active sequence holding private XeLedger pages + stale pre_staged/published_ahead state.
    let max_seqs = 4usize;
    let max_pages_per_seq = 16usize;
    let page_block_tokens = 16usize;
    let dummy_page = dummy_page_value(&engine);
    let pending = Arc::new(AtomicU64::new(1));
    let metrics = OnlineMetrics::default();
    let recorded_events = Arc::new(Mutex::new(Vec::new()));
    let sink_ref = Arc::clone(&recorded_events);
    let mut online = OnlineState {
        waiting: VecDeque::new(),
        queued_tally: QueuedWorkloadTally::default(),
        active: Vec::new(),
        slot_to_active: vec![usize::MAX; max_seqs],
        meta: HashMap::new(),
        cancelled: HashSet::new(),
        completed_stops: HashSet::new(),
        draining_finished: HashMap::from([(99u64, LoopFinishReason::Length)]),
        eos_tokens: vec![2],
        next_request_id: 2,
        max_waiting: 8,
        pre_staged: Some(42),
        published_ahead: Some((41, true)),
        pp_1f1b_split: None,
        consecutive_prefills: 0,
        steps: 1,
        prev_l2_restored_tokens: 0,
        ep_update_pending: false,
        pending: Arc::clone(&pending),
        harvest_scratch: vec![HarvestedOutput {
            req_slot: 0,
            accepted_tokens: [777, 0, 0, 0, 0, 0, 0, 0],
            accepted_len: 1,
            accepted_logprobs_bits: [0; 8],
            next_draft_tokens: [0; 8],
            next_draft_len: 0,
            runner_up_token: -1,
            runner_up_logprob_bits: 0,
        }],
    };
    online.meta.insert(
        1,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_ref.lock().expect("lock").push(ev)),
            first_token: FirstToken::Waiting,
            last_token_time: None,
        },
    );
    let slot = engine.slot_pool.allocate().expect("slot");
    let slot_id = slot.id() as usize;
    let mut seq = ActiveSequence {
        request_id: 1,
        slot_lease: slot,
        prefix_lease: None,
        kv_leases: Vec::new(),
        page_ids: Vec::new(),
        prompt_tokens: vec![5; 16],
        cache_key_tokens: None,
        multimodal: None,
        prefilled_tokens: 16,
        computed_prompt_tokens: 16,
        cached_prefix_tokens: 0,
        initial_uncached_prompt_tokens: 16,
        chunk_share_ceded_tokens: 0,
        restore_checkpoint_id: -1,
        pending_checkpoints: Vec::new(),
        checkpoint_alloc_stopped: false,
        current_seq_len: 17,
        last_token: 5,
        generated_tokens: Vec::new(),
        generated_top2: Vec::new(),
        ngram_index: None,
        pending_draft_tokens: Vec::new(),
        dspark_ctx_valid: true,
        staged_verify: None,
        sampling: SamplingParams::default(),
        constraint: None,
        target_output_len: 8,
        reserved_pages: 2,
        permit_time: Instant::now(),
        submit_time: Instant::now(),
        first_token_time: None,
        last_token_time: None,
    };
    let mut evictions = 0u64;
    seq.ensure_kv_pages_with_cache(
        17,
        page_block_tokens,
        max_pages_per_seq,
        &engine.kv_pool,
        engine.prefix_tree.as_mut(),
        &mut evictions,
        Some(&mut engine.ledger),
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
    )
    .expect("active seq pages");
    online.slot_to_active[slot_id] = 0;
    online.active.push(seq);
    assert_eq!(engine.ledger.counts().private, 2);

    // Simulate worker failing StepOpcode::KvTransfer (e.g. DramKvTransferError / DramKvChecksumError):
    // worker sets WORKER_STATUS_ERROR + error_code=1 for step 1 and signals done_fd.
    {
        let st = engine.coordinator.arena().worker_state(0).expect("r0");
        st.ready_step_id.store(1, Ordering::Release);
        st.status_code
            .store(xe_wire::WORKER_STATUS_ERROR, Ordering::Release);
        st.error_code.store(1, Ordering::Release);
        engine.coordinator.signal_rank_done(0).expect("signal done");
    }

    let err = engine
        .reload_dram_prefix_into_hbm(&prompt)
        .expect_err("worker KV transfer error must fail-stop reload_dram_prefix_into_hbm");
    assert!(
        err.to_string().contains("reported worker error"),
        "unexpected error: {err}"
    );
    // Failed H2D page MUST NOT be promoted into APC PrefixTree or Shared L2!
    assert_eq!(
        engine
            .prefix_tree
            .as_ref()
            .expect("prefix tree")
            .cached_kv_pages(),
        0
    );
    assert_eq!(engine.ledger.counts().shared, 0);

    // Now invoke serve-loop fault handler (`fail_all`): drains stale outputs, notifies requests,
    // clears shadow page table + slot map, and releases all active XeLedger/slot/KV resources.
    let mut page_table = ShadowPageTableHandle::new(
        &mut engine.shadow_page_table,
        &mut engine.dirty_pt_slots,
        page_block_tokens,
        max_pages_per_seq,
        dummy_page,
    );
    fail_all(
        &mut page_table,
        Some(&mut engine.ledger),
        &mut online,
        &metrics,
        &err.to_string(),
    );

    assert!(online.pre_staged.is_none());
    assert!(online.published_ahead.is_none());
    assert!(online.draining_finished.is_empty());
    assert!(online.harvest_scratch.is_empty());
    assert!(online.active.is_empty());
    assert!(online.meta.is_empty());
    assert_eq!(online.slot_to_active[slot_id], usize::MAX);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(metrics.failed.load(Ordering::Relaxed), 1);
    assert_eq!(engine.slot_pool.available(), max_seqs);
    assert_eq!(engine.kv_pool.available(), 16);
    assert!(engine.shadow_page_table.iter().all(|&p| p == dummy_page));
    assert_eq!(engine.ledger.counts().private, 0);
    assert_eq!(engine.ledger.counts().shared, 0);
    engine
        .ledger
        .verify_full_conservation()
        .expect("ledger conservation after worker fault");
    assert!(matches!(
        recorded_events.lock().expect("lock").as_slice(),
        [LoopEvent::Failed { request_id: 1, .. }]
    ));
}

#[test]
fn adaptive_draft_policy_json_changes_scheduled_step_plan_draft_tokens_and_falls_back_safely() {
    let policy_path = std::env::temp_dir().join(format!(
        "xe_adaptive_policy_e2e_{}.json",
        std::process::id()
    ));
    let registry_path = std::env::temp_dir().join(format!(
        "xe_adaptive_policy_e2e_reg_{}.json",
        std::process::id()
    ));
    let e2e_rev = "b4d8e48de8dd1316f4ab18a6eaabf8ecdaa98819";
    let e2e_wheel_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let policy_json = format!(
        r#"{{
        "schema": "evolith.adaptive_draft_policy.v1",
        "enabled": true,
        "advisory_only": false,
        "approval_id": "apr-e2e-01",
        "model": "qwen4-test",
        "backend": "sm120",
        "hardware": "RTX 5090",
        "tp_size": 1,
        "engine_revision": "{e2e_rev}",
        "wheel_sha256": "{e2e_wheel_sha}",
        "kv_bucket_unit": "per_request_mean_tokens",
        "max_draft_tokens": 3,
        "cudagraph_limit": 16,
        "graph_buckets": [1, 4, 8, 16],
        "kv_ms_per_token": 0.0,
        "draft_kv_ms_per_token": 0.0,
        "max_decode_kv_tokens": 100,
        "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 4.5], [16, 9.0]],
        "draft_ms_curve": [[1, 0.05], [4, 0.05], [8, 0.1]],
        "acceptance_by_pos": [0.35, 0.35, 0.35, 0.1, 0.1, 0.1, 0.1],
        "ema_alpha": 0.2
    }}"#
    );
    std::fs::write(&policy_path, &policy_json).expect("write policy");
    let e2e_digest =
        crate::compute_adaptive_draft_policy_sha256(&policy_json).expect("e2e policy digest");
    std::fs::write(
        &registry_path,
        format!(
            r#"{{
                "schema": "{}",
                "records": [{{
                    "approval_id": "apr-e2e-01",
                    "status": "approved",
                    "policy_sha256": "{e2e_digest}",
                    "model": "qwen4-test",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 1,
                    "engine_revision": "{e2e_rev}",
                    "wheel_sha256": "{e2e_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#,
            crate::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    )
    .expect("write e2e registry");

    let build_two_active_seqs =
        |engine: &mut ServingEngine, seq_len: usize| -> Vec<ActiveSequence> {
            let mut seqs = Vec::new();
            for rid in 1..=2usize {
                let slot = engine.slot_pool.allocate().expect("slot");
                let mut seq = ActiveSequence {
                    request_id: rid,
                    slot_lease: slot,
                    prefix_lease: None,
                    kv_leases: Vec::new(),
                    page_ids: Vec::new(),
                    prompt_tokens: vec![10; seq_len],
                    cache_key_tokens: None,
                    multimodal: None,
                    prefilled_tokens: seq_len,
                    computed_prompt_tokens: seq_len,
                    cached_prefix_tokens: 0,
                    initial_uncached_prompt_tokens: seq_len,
                    chunk_share_ceded_tokens: 0,
                    restore_checkpoint_id: -1,
                    pending_checkpoints: Vec::new(),
                    checkpoint_alloc_stopped: false,
                    current_seq_len: seq_len,
                    last_token: 42,
                    generated_tokens: Vec::new(),
                    generated_top2: Vec::new(),
                    ngram_index: None,
                    pending_draft_tokens: vec![101, 102, 103],
                    dspark_ctx_valid: true,
                    staged_verify: None,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    target_output_len: 16,
                    reserved_pages: 8,
                    permit_time: Instant::now(),
                    submit_time: Instant::now(),
                    first_token_time: None,
                    last_token_time: None,
                };
                let mut evictions = 0u64;
                seq.ensure_kv_pages_with_cache(
                    seq_len,
                    16,
                    16,
                    &engine.kv_pool,
                    None,
                    &mut evictions,
                    Some(&mut engine.ledger),
                    &mut engine.shadow_page_table,
                    &mut engine.dirty_pt_slots,
                )
                .expect("seed pages");
                seqs.push(seq);
            }
            seqs
        };

    // 1. Static / incompatible policy fallback keeps full static draft width K=3 -> 2 * (1 + 3) = 8 rows.
    let wrong_model_exp = crate::AdaptiveDraftPolicyExpectations {
        model: Some("wrong-model".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(1),
        engine_revision: Some(e2e_rev.to_owned()),
        wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let (incompat_policy, fallback_reason) =
        crate::AdaptiveDraftPolicy::load_from_json_file_or_fallback(&policy_path, &wrong_model_exp);
    assert!(!incompat_policy.enabled);
    assert!(
        fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("does not match expected model"))
    );
    let pin_only_exp = crate::AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(1),
        engine_revision: Some(e2e_rev.to_owned()),
        wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        actual_wheel_sha256: None,
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let (pin_only_policy, pin_only_reason) =
        crate::AdaptiveDraftPolicy::load_from_json_file_or_fallback(&policy_path, &pin_only_exp);
    assert!(!pin_only_policy.enabled);
    assert!(
        pin_only_reason
            .as_deref()
            .is_some_and(|r| r.contains("actual_wheel_sha256"))
    );
    let valid_exp = crate::AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(1),
        engine_revision: Some(e2e_rev.to_owned()),
        wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(e2e_wheel_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let (missing_policy, missing_reason) =
        crate::AdaptiveDraftPolicy::load_from_json_file_or_fallback(
            std::path::Path::new("/nonexistent/evolith_policy.json"),
            &valid_exp,
        );
    assert!(!missing_policy.enabled);
    assert!(missing_reason.is_some());

    let static_spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: incompat_policy,
        ..SpeculativeConfig::default()
    };
    let mut static_engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "adapt_static",
        static_spec,
        32,
        0,
    ))
    .expect("static engine");
    let mut static_active = build_two_active_seqs(&mut static_engine, 16);
    static_engine
        .stage_decode_step(1, &mut static_active, 16, 16, true)
        .expect("stage static decode");
    let mut static_slot = static_engine.coordinator.plan_slot_mut(1).expect("slot 1");
    let static_header = static_slot.header_mut().expect("hdr");
    assert_eq!(static_header.num_seqs, 2);
    assert_eq!(
        static_header.num_encoder_tokens, 8,
        "static K=3 across 2 seqs must schedule 2*(1+3)=8 verify rows"
    );

    // 2. Valid Evolith JSON policy loaded: bucket-4 cliff reduces K=3 -> K=1 -> 2 * (1 + 1) = 4 rows!
    let loaded_policy = crate::AdaptiveDraftPolicy::load_from_json_file(&policy_path, &valid_exp)
        .expect("load valid adaptive policy");
    assert!(loaded_policy.enabled);
    let adapt_spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: loaded_policy.clone(),
        ..SpeculativeConfig::default()
    };
    let mut adapt_engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "adapt_cliff",
        adapt_spec,
        32,
        0,
    ))
    .expect("adaptive engine");
    let mut adapt_active = build_two_active_seqs(&mut adapt_engine, 16);
    adapt_engine
        .stage_decode_step(1, &mut adapt_active, 16, 16, true)
        .expect("stage adaptive bucket-cliff decode");
    let mut cliff_slot = adapt_engine.coordinator.plan_slot_mut(1).expect("slot 1");
    let cliff_header = cliff_slot.header_mut().expect("hdr");
    assert_eq!(cliff_header.num_seqs, 2);
    assert_eq!(
        cliff_header.num_encoder_tokens, 4,
        "bucket-4 cliff must narrow draft width from 3 to 1 (2*(1+1)=4 rows)"
    );

    // 3. Under high KV (2 seqs * 64 tokens = 128 > max_decode_kv_tokens=100), adaptive bypasses to K=0 -> 2 rows!
    let high_kv_spec = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: loaded_policy,
        ..SpeculativeConfig::default()
    };
    let mut high_kv_engine = ServingEngine::new_for_in_memory_test(make_in_memory_engine_config(
        "adapt_hikv",
        high_kv_spec,
        32,
        0,
    ))
    .expect("high-kv adaptive engine");
    let mut high_kv_active = build_two_active_seqs(&mut high_kv_engine, 64);
    high_kv_engine
        .stage_decode_step(1, &mut high_kv_active, 16, 16, true)
        .expect("stage high-kv bypass decode");
    let mut bypass_slot = high_kv_engine.coordinator.plan_slot_mut(1).expect("slot 1");
    let bypass_header = bypass_slot.header_mut().expect("hdr");
    assert_eq!(bypass_header.num_seqs, 2);
    assert_eq!(
        bypass_header.num_encoder_tokens, 2,
        "high-KV adaptive bypass must narrow draft width to K=0 (2 pure-decode rows)"
    );
    assert_eq!(bypass_header.is_dspark_verify, 0);

    let _ = std::fs::remove_file(&policy_path);
    let _ = std::fs::remove_file(&registry_path);
}

#[test]
fn adaptive_draft_policy_r20_step_plan_kv_unit_parity_heterogeneous_and_mixed_step() {
    let policy_path =
        std::env::temp_dir().join(format!("xe_r20_step_plan_{}.json", std::process::id()));
    let registry_path =
        std::env::temp_dir().join(format!("xe_r20_step_plan_reg_{}.json", std::process::id()));
    let r20_rev = "b4d8e48de8dd1316f4ab18a6eaabf8ecdaa98819";
    let r20_wheel_sha = "3834b9bf21babd2f4322329d1151bde902261da4c6bdcd441a80b7dca7036d96";
    let policy_json = format!(
        r#"{{
        "schema": "evolith.adaptive_draft_policy.v1",
        "enabled": true,
        "advisory_only": false,
        "approval_id": "apr-r20-step-plan",
        "model": "qwen4-test",
        "backend": "sm120",
        "hardware": "RTX 5090",
        "tp_size": 8,
        "engine_revision": "{r20_rev}",
        "wheel_sha256": "{r20_wheel_sha}",
        "kv_bucket_unit": "per_request_mean_tokens",
        "max_draft_tokens": 3,
        "cudagraph_limit": 32,
        "graph_buckets": [1, 4, 8, 16, 32],
        "kv_ms_per_token": 0.0001,
        "dense_ms_curve": [[1, 1.0], [8, 2.0], [32, 6.0]],
        "draft_ms_curve": [[1, 0.1], [8, 0.2]],
        "table": [
            {{"batch_size": 8, "kv_bucket": 1024, "optimal_draft_width": 3}},
            {{"batch_size": 8, "kv_bucket": 8192, "optimal_draft_width": 0}}
        ]
    }}"#
    );
    std::fs::write(&policy_path, &policy_json).expect("write policy");
    let r20_digest =
        crate::compute_adaptive_draft_policy_sha256(&policy_json).expect("r20 step plan digest");
    std::fs::write(
        &registry_path,
        format!(
            r#"{{
                "schema": "{}",
                "records": [{{
                    "approval_id": "apr-r20-step-plan",
                    "status": "approved",
                    "policy_sha256": "{r20_digest}",
                    "model": "qwen4-test",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 8,
                    "engine_revision": "{r20_rev}",
                    "wheel_sha256": "{r20_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#,
            crate::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    )
    .expect("write r20 registry");
    let expectations = crate::AdaptiveDraftPolicyExpectations {
        model: Some("qwen4-test".to_owned()),
        backend: Some("sm120".to_owned()),
        hardware: Some("RTX 5090".to_owned()),
        tp_size: Some(8),
        engine_revision: Some(r20_rev.to_owned()),
        wheel_sha256: Some(r20_wheel_sha.to_owned()),
        actual_wheel_sha256: Some(r20_wheel_sha.to_owned()),
        approval_registry_path: Some(registry_path.clone()),
        allow_advisory_shadow: false,
    };
    let policy = crate::AdaptiveDraftPolicy::load_from_json_file(&policy_path, &expectations)
        .expect("load R20 policy");

    let build_engine_and_seqs =
        |tag: &str, seq_lens: &[usize]| -> (ServingEngine, Vec<ActiveSequence>) {
            let mut cfg = make_in_memory_engine_config(
                tag,
                SpeculativeConfig {
                    method: SpeculativeMethod::Mtp,
                    num_speculative_tokens: 3,
                    adaptive: policy.clone(),
                    ..SpeculativeConfig::default()
                },
                64,
                0,
            );
            cfg.geometry.max_seqs = 16;
            cfg.geometry.max_pages_per_seq = 1024;
            cfg.launch.num_kv_pages = 8192;
            cfg.launch.max_model_len = Some(16_384);
            let mut engine = ServingEngine::new_for_in_memory_test(cfg).expect("engine");
            let mut seqs = Vec::with_capacity(seq_lens.len());
            for (idx, &seq_len) in seq_lens.iter().enumerate() {
                let slot = engine.slot_pool.allocate().expect("slot");
                let mut seq = ActiveSequence {
                    request_id: idx + 1,
                    slot_lease: slot,
                    prefix_lease: None,
                    kv_leases: Vec::new(),
                    page_ids: Vec::new(),
                    prompt_tokens: vec![7; seq_len],
                    cache_key_tokens: None,
                    multimodal: None,
                    prefilled_tokens: seq_len,
                    computed_prompt_tokens: seq_len,
                    cached_prefix_tokens: 0,
                    initial_uncached_prompt_tokens: seq_len,
                    chunk_share_ceded_tokens: 0,
                    restore_checkpoint_id: -1,
                    pending_checkpoints: Vec::new(),
                    checkpoint_alloc_stopped: false,
                    current_seq_len: seq_len,
                    last_token: 42,
                    generated_tokens: Vec::new(),
                    generated_top2: Vec::new(),
                    ngram_index: None,
                    pending_draft_tokens: vec![101, 102, 103],
                    dspark_ctx_valid: true,
                    staged_verify: None,
                    sampling: SamplingParams::default(),
                    constraint: None,
                    target_output_len: 16,
                    reserved_pages: 600,
                    permit_time: Instant::now(),
                    submit_time: Instant::now(),
                    first_token_time: None,
                    last_token_time: None,
                };
                let mut evictions = 0u64;
                seq.ensure_kv_pages_with_cache(
                    seq_len,
                    16,
                    1024,
                    &engine.kv_pool,
                    None,
                    &mut evictions,
                    Some(&mut engine.ledger),
                    &mut engine.shadow_page_table,
                    &mut engine.dirty_pt_slots,
                )
                .expect("seed pages");
                seqs.push(seq);
            }
            (engine, seqs)
        };

    // 1. Exact R20 case: 8 seqs x 1024 KV = 8192 total -> per-req mean 1024 -> K=3 -> 8*(1+3)=32 verify rows!
    let (mut eng_1024, mut seqs_1024) = build_engine_and_seqs("r20_8x1024", &[1024; 8]);
    eng_1024
        .stage_decode_step(1, &mut seqs_1024, 16, 1024, true)
        .expect("stage 8x1024");
    let mut slot_1024 = eng_1024.coordinator.plan_slot_mut(1).expect("slot");
    let hdr_1024 = slot_1024.header_mut().expect("hdr");
    assert_eq!(hdr_1024.num_seqs, 8);
    assert_eq!(
        hdr_1024.num_encoder_tokens, 32,
        "R20: 8 seqs x 1024 KV must select K=3 -> 8*(1+3)=32 verify rows (matching Evolith lookup(8, 1024)=3)"
    );

    // 2. High-KV case: 8 seqs x 8192 KV = 65536 total -> per-req mean 8192 -> K=0 -> 8 pure-decode rows!
    let (mut eng_8192, mut seqs_8192) = build_engine_and_seqs("r20_8x8192", &[8192; 8]);
    eng_8192
        .stage_decode_step(1, &mut seqs_8192, 16, 1024, true)
        .expect("stage 8x8192");
    let mut slot_8192 = eng_8192.coordinator.plan_slot_mut(1).expect("slot");
    let hdr_8192 = slot_8192.header_mut().expect("hdr");
    assert_eq!(hdr_8192.num_seqs, 8);
    assert_eq!(
        hdr_8192.num_encoder_tokens, 8,
        "R20: 8 seqs x 8192 KV must select K=0 -> 8 pure-decode rows"
    );

    // 3. Heterogeneous contexts: 7x512 + 1x4096 = 7680 total -> mean 960 <= 1024 -> K=3 -> 32 verify rows!
    let (mut eng_het, mut seqs_het) =
        build_engine_and_seqs("r20_het", &[512, 512, 512, 512, 512, 512, 512, 4096]);
    eng_het
        .stage_decode_step(1, &mut seqs_het, 16, 1024, true)
        .expect("stage heterogeneous");
    let mut slot_het = eng_het.coordinator.plan_slot_mut(1).expect("slot");
    let hdr_het = slot_het.header_mut().expect("hdr");
    assert_eq!(hdr_het.num_seqs, 8);
    assert_eq!(
        hdr_het.num_encoder_tokens, 32,
        "R20 heterogeneous 7x512 + 1x4096 (mean 960) must select K=3 -> 32 verify rows"
    );

    // 4. Mixed-step fallback: even at 8x8192 KV where decode table selects K=0, mixed step falls back to static K=3.
    let spec_cfg = SpeculativeConfig {
        method: SpeculativeMethod::Mtp,
        num_speculative_tokens: 3,
        adaptive: policy,
        ..SpeculativeConfig::default()
    };
    assert_eq!(
        spec_cfg.effective_num_tokens_for_step(8, 8 * 8192, false),
        0
    );
    assert_eq!(spec_cfg.effective_num_tokens_for_step(8, 8 * 8192, true), 3);

    let _ = std::fs::remove_file(&policy_path);
    let _ = std::fs::remove_file(&registry_path);
}

#[test]
fn mixed_wall_time_is_not_double_counted() {
    let m = OnlineMetrics::default();
    for (prefill_requests, decode_requests, step_wall_us) in [(1, 0, 31), (0, 2, 47), (1, 2, 61)] {
        m.record_step_workload(StepWorkload {
            prefill_requests,
            decode_requests,
            step_wall_us,
            is_mixed: prefill_requests > 0 && decode_requests > 0,
            ..Default::default()
        });
    }
    assert_eq!(m.prefill_only_micros.load(Ordering::Relaxed), 31);
    assert_eq!(m.decode_only_micros.load(Ordering::Relaxed), 47);
    assert_eq!(m.mixed_step_micros.load(Ordering::Relaxed), 61);
    assert_eq!(m.step_duration_micros.load(Ordering::Relaxed), 139);
}

#[test]
fn first_token_split_preserves_initial_admission_and_excludes_unmeasured_waits() {
    let metrics = OnlineMetrics::default();
    let permit = Instant::now();
    let start = permit + std::time::Duration::from_nanos(2_700);
    let end = start + std::time::Duration::from_nanos(3_800);
    let mut token = FirstToken::Waiting;
    token.schedule(start);
    token.schedule(end);
    token.observe(&metrics, permit, end);
    token.schedule(end);
    token.observe(&metrics, permit, end);
    FirstToken::Waiting.observe(&metrics, permit, end);
    FirstToken::Scheduled(end).observe(&metrics, permit, start);
    FirstToken::Scheduled(permit).observe(&metrics, start, end);
    assert_eq!(metrics.first_token_splits.load(Ordering::Relaxed), 1);
    assert_eq!(metrics.first_schedule_wait_us.load(Ordering::Relaxed), 2);
    assert_eq!(
        metrics.schedule_to_first_token_us.load(Ordering::Relaxed),
        4
    );
}
