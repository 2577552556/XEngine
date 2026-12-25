// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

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
                    first_token_observed: false,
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
            first_token_observed: true,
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
                first_token_observed: true,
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

    let mut page_table = ShadowPageTableHandle::new(&mut shadow_pt, &mut dirty, 16, 4, 16);
    assert!(
        retire_completed_sequences(&mut page_table, None, &mut online, &metrics).expect("retire")
    );
    online.completed_stops.insert(2);
    assert!(
        reclaim_stopped_and_cancelled(&mut page_table, None, &mut online, &metrics)
            .expect("reclaim")
    );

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
                    first_token_observed: false,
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
            first_token_observed: true,
            last_token_time: Some(Instant::now()),
        },
    );
    online.meta.insert(
        2,
        OnlineSequenceMeta {
            sink: Arc::new(move |ev| sink_cancel.lock().expect("lock").push(ev)),
            first_token_observed: true,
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
        history.observe_submit(false);
    }
    history.observe_submit(true);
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
        history.observe_submit(true);
        assert!(!history.expect_overlap());
    }
    history.observe_submit(false);
    assert!(history.expect_overlap());
    history.observe_submit(true);
    assert!(history.expect_overlap());
    history.observe_submit(true);
    assert!(!history.expect_overlap());
}
