// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Prefill, chunked prefill, mixed prefill+decode, and multimodal encoding step staging.

use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use xe_kv::QuarantineReason;
use xe_wire::{
    DECODE_GRAPH_BUCKETS, LOGIT_MASK_WORDS, MM_MANIFEST_PATH_BYTES, STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_LOGIT_MASK, STEP_FLAG_MULTIMODAL, STEP_FLAG_PENALTY, STEP_FLAG_SAMPLING, StepHeader,
    StepOpcode,
};

use super::{
    ActiveSequence, MixedStepOutcome, PendingRequest, ServingEngine, admit_request_into_sequence,
    compute_chunk_share_cap, compute_dynamic_mixed_step_budget, effective_prefill_chunk_cap,
    estimate_prefill_backlog_tokens, ledger_err, ordered_partial_prefill_indices,
    prefill_chunk_range_aligned, select_next_waiting_candidate, stage_decode_mask,
    sync_dirty_page_table_rows, touch_seq_swa_window,
};
use crate::coordinator::{EngineError, Result, SpeculativeMethod};
use crate::select_graph_bucket;

impl ServingEngine {
    /// Publish and await one [`StepOpcode::EncodeMultimodal`] micro-step across all workers
    /// so every rank runs the Vision Tower (or records the mRoPE delta on APC hit) for `req_slot`
    /// before its prefill chunk is scheduled.
    pub(super) fn execute_encode_multimodal(
        &mut self,
        req_slot: u32,
        manifest_path: &str,
        cached_prefix_tokens: usize,
    ) -> Result<()> {
        let path_bytes = manifest_path.as_bytes();
        if path_bytes.len() > MM_MANIFEST_PATH_BYTES {
            return Err(EngineError::Protocol(format!(
                "multimodal manifest path length {} exceeds maximum {}",
                path_bytes.len(),
                MM_MANIFEST_PATH_BYTES
            )));
        }
        self.step_cursor += 1;
        let encode_sid = self.step_cursor;
        {
            let mut plan = self.coordinator.plan_slot_mut(encode_sid)?;
            let dst = plan.mm_manifest_path_mut()?;
            if !path_bytes.is_empty() {
                dst[..path_bytes.len()].copy_from_slice(path_bytes);
            }
            if path_bytes.len() < dst.len() {
                dst[path_bytes.len()..].fill(0);
            }
            *plan.header_mut()? = StepHeader {
                step_id: AtomicU64::new(0),
                opcode: StepOpcode::EncodeMultimodal as u32,
                num_seqs: req_slot,
                num_encoder_tokens: path_bytes.len() as u32,
                encoder_graph_bucket: 0,
                num_decoder_rows: cached_prefix_tokens as u32,
                decoder_graph_bucket: 0,
                num_sample_rows: 0,
                is_dspark_verify: 0,
                flags: STEP_FLAG_MULTIMODAL,
                _reserved: [0; 3],
            };
        }
        let token = self.ledger.acquire_slot().map_err(ledger_err)?;
        self.coordinator.publish_step(encode_sid)?;
        if let Err(err) = self.coordinator.wait_step_completed(encode_sid) {
            self.ledger
                .quarantine_inflight_pages(QuarantineReason::HardwareFault);
            return Err(err);
        }
        self.ledger.mark_gpu_done(token).map_err(ledger_err)?;
        let _ = self.ledger.finish_slot(token).map_err(ledger_err)?;
        Ok(())
    }

    /// Admit admissible waiting multimodal requests and run [`Self::execute_encode_multimodal`]
    /// synchronously before allocating the next `NormalStep` `step_id`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors stage_prefill_step admission arguments"
    )]
    pub(super) fn prepare_admissible_multimodal_requests(
        &mut self,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting_permitted: &mut VecDeque<PendingRequest>,
        max_seqs: usize,
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        now: Instant,
    ) -> Result<()> {
        // Release worker-side GPU multimodal tensors and mRoPE deltas for any slot whose
        // multimodal sequence has finished, cancelled, or been preempted.
        let dirty_len = self.slot_mm_dirty.len().min(slot_to_active.len());
        for (slot_id, &active_idx) in slot_to_active.iter().enumerate().take(dirty_len) {
            if self.slot_mm_dirty[slot_id] && active_idx == usize::MAX {
                self.execute_encode_multimodal(slot_id as u32, "", 0)?;
                self.slot_mm_dirty[slot_id] = false;
            }
        }
        if !waiting_permitted.iter().any(|r| r.multimodal.is_some()) {
            return Ok(());
        }
        while active.len() < max_seqs {
            let Some(sel) = select_next_waiting_candidate(
                active,
                waiting_permitted,
                &self.slot_pool,
                &self.kv_pool,
                self.prefix_tree.as_ref(),
                max_seqs,
                page_block_tokens,
                self.loading_area_pages(),
                self.prefill_chunk_align,
                self.prefill_policy,
                self.optimistic_kv_admission,
                now,
                None,
            ) else {
                break;
            };
            if waiting_permitted[sel.index].multimodal.is_none() {
                break;
            }
            let req = waiting_permitted.remove(sel.index).ok_or_else(|| {
                EngineError::Protocol("waiting queue unexpectedly empty".to_owned())
            })?;
            let slot_lease = self.slot_pool.allocate().ok_or_else(|| {
                EngineError::Protocol("SlotPool unexpectedly exhausted".to_owned())
            })?;
            let slot_id = slot_lease.id() as usize;
            let seq = admit_request_into_sequence(
                req,
                slot_lease,
                sel.demand_pages,
                max_pages_per_seq,
                self.prefix_tree.as_mut(),
                self.recurrent_pool.is_some(),
                &mut self.prefix_cache_queries_tokens,
                &mut self.prefix_cache_hits_tokens,
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            if let Some(mm) = seq.multimodal.as_ref()
                && mm.needs_worker_dispatch(seq.cached_prefix_tokens)
            {
                let path = mm.manifest_path_str().to_owned();
                let cached = seq.cached_prefix_tokens;
                self.execute_encode_multimodal(slot_id as u32, &path, cached)?;
                if let Some(dirty) = self.slot_mm_dirty.get_mut(slot_id) {
                    *dirty = true;
                }
            }
            slot_to_active[slot_id] = active.len();
            active.push(seq);
        }
        Ok(())
    }

    pub(super) fn stage_prefill_step(
        &mut self,
        step_id: u64,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting_permitted: &mut VecDeque<PendingRequest>,
        now: Instant,
    ) -> Result<()> {
        let geometry = self.coordinator.config().geometry;
        let max_seqs = geometry.max_seqs as usize;
        let raw_max_step_tokens = geometry.max_step_tokens as usize;
        let dp_width = self.attention_dp_width.clamp(1, 4);
        let per_dp_step_tokens = if dp_width > 1 {
            raw_max_step_tokens.div_ceil(dp_width)
        } else {
            raw_max_step_tokens
        };
        let has_pending_multimodal = active
            .iter()
            .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len() && seq.multimodal.is_some());
        let max_step_tokens = if has_pending_multimodal {
            per_dp_step_tokens
        } else {
            raw_max_step_tokens
        };
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let decode_active_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let pending_prefill_seqs =
            (active.len() - decode_active_count).saturating_add(waiting_permitted.len());
        let max_prefill_chunk = effective_prefill_chunk_cap(
            decode_active_count,
            pending_prefill_seqs,
            self.coordinator.config().max_prefill_chunk,
            per_dp_step_tokens,
        );

        let mut token_cursor = 0usize;
        let mut dp_tokens = [0usize; 4];
        let mut num_seqs = 0usize;
        let mut num_sample_rows = 0usize;
        let mut any_sampling = false;
        let mut any_penalty = false;
        let mut any_logit_mask = false;
        let mut any_multimodal = false;
        let mut staged_active_indices: Vec<usize> = Vec::new();

        let partial_indices = ordered_partial_prefill_indices(active, self.prefill_policy, now);
        let share_enabled = self.prefill_policy.chunk_share_ratio > 0.0
            && self.prefill_policy.chunk_share_ratio < 1.0
            && self.prefill_policy.chunk_share_allowance > 0.0
            && !waiting_permitted.is_empty()
            && active.len() < max_seqs;
        let waiting_whole_fit_tokens = if share_enabled {
            let max_share_pool = ((max_prefill_chunk.min(max_step_tokens) as f64)
                * (1.0 - self.prefill_policy.chunk_share_ratio))
                .floor() as usize;
            let mut sum = 0usize;
            for req in waiting_permitted.iter() {
                if req.multimodal.is_some() {
                    continue;
                }
                let uncached = if let Some(tree) = self.prefix_tree.as_ref() {
                    req.uncached_prompt_tokens(tree)
                } else {
                    req.prompt_tokens.len()
                };
                if uncached > 0 && sum.saturating_add(uncached) <= max_share_pool {
                    sum += uncached;
                }
            }
            sum
        } else {
            0
        };
        let mut share_reserved_remaining = waiting_whole_fit_tokens;

        for active_idx in partial_indices {
            let seq = &mut active[active_idx];
            let dp_r = (seq.slot_lease.id() as usize) % dp_width;
            let step_budget = (max_step_tokens - token_cursor)
                .min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let normal_range = prefill_chunk_range_aligned(
                seq.prompt_tokens.len(),
                seq.prefilled_tokens,
                step_budget,
                max_prefill_chunk,
                self.prefill_chunk_align,
            );
            let Some((chunk_start, normal_end)) = normal_range else {
                continue;
            };
            let normal_len = normal_end - chunk_start;
            let mut chunk_end = normal_end;
            if share_reserved_remaining > 0 && normal_end < seq.prompt_tokens.len() {
                let effective_cap = compute_chunk_share_cap(
                    normal_len,
                    seq.initial_uncached_prompt_tokens,
                    seq.chunk_share_ceded_tokens,
                    share_reserved_remaining,
                    self.prefill_policy.chunk_share_ratio,
                    self.prefill_policy.chunk_share_allowance,
                    self.prefill_chunk_align,
                );
                if effective_cap < normal_len
                    && let Some((_, shared_end)) = prefill_chunk_range_aligned(
                        seq.prompt_tokens.len(),
                        seq.prefilled_tokens,
                        effective_cap,
                        effective_cap,
                        self.prefill_chunk_align,
                    )
                {
                    let ceded = normal_end.saturating_sub(shared_end);
                    if ceded > 0 {
                        chunk_end = shared_end;
                        seq.chunk_share_ceded_tokens =
                            seq.chunk_share_ceded_tokens.saturating_add(ceded);
                        share_reserved_remaining = share_reserved_remaining.saturating_sub(ceded);
                    }
                }
            }
            if seq.multimodal.is_some() {
                any_multimodal = true;
            }
            let sample_row_index = (chunk_end == seq.prompt_tokens.len()).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            staged_active_indices.push(active_idx);
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
        }

        while active.len() < max_seqs && token_cursor < max_step_tokens {
            let avail_by_dp = self.slot_pool.available_by_dp(dp_width);
            let max_dp_rem = (0..dp_width)
                .filter(|&d| avail_by_dp[d] > 0)
                .map(|d| per_dp_step_tokens.saturating_sub(dp_tokens[d]))
                .max()
                .unwrap_or(0);
            let max_rem_budget = (max_step_tokens - token_cursor).min(max_dp_rem);
            if max_rem_budget == 0 {
                break;
            }
            let Some(sel) = select_next_waiting_candidate(
                active,
                waiting_permitted,
                &self.slot_pool,
                &self.kv_pool,
                self.prefix_tree.as_ref(),
                max_seqs,
                page_block_tokens,
                self.loading_area_pages(),
                self.prefill_chunk_align,
                self.prefill_policy,
                self.optimistic_kv_admission,
                now,
                Some((max_rem_budget, max_prefill_chunk, 0)),
            ) else {
                break;
            };
            let prompt_len = waiting_permitted[sel.index].prompt_tokens.len();
            if waiting_permitted[sel.index].multimodal.is_some() {
                break;
            }
            if prompt_len == 0 {
                return Err(EngineError::Protocol(
                    "prompt length must be positive".to_owned(),
                ));
            }
            let chunk_align = self.prefill_chunk_align;
            let rem_global = max_step_tokens - token_cursor;
            let Some(slot_lease) = self.slot_pool.allocate_with_dp_filter(dp_width, |d| {
                let dp_rem = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[d]));
                prefill_chunk_range_aligned(
                    prompt_len,
                    sel.cached_tokens,
                    dp_rem,
                    max_prefill_chunk,
                    chunk_align,
                )
                .is_some()
            }) else {
                break;
            };
            let slot_id = slot_lease.id() as usize;
            let dp_r = slot_id % dp_width;
            let dp_budget = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let Some((chunk_start, chunk_end)) = prefill_chunk_range_aligned(
                prompt_len,
                sel.cached_tokens,
                dp_budget,
                max_prefill_chunk,
                chunk_align,
            ) else {
                break;
            };
            let req = waiting_permitted.remove(sel.index).ok_or_else(|| {
                EngineError::Protocol("waiting queue unexpectedly empty".to_owned())
            })?;
            let mut seq = admit_request_into_sequence(
                req,
                slot_lease,
                sel.demand_pages,
                max_pages_per_seq,
                self.prefix_tree.as_mut(),
                self.recurrent_pool.is_some(),
                &mut self.prefix_cache_queries_tokens,
                &mut self.prefix_cache_hits_tokens,
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            let sample_row_index = (chunk_end == prompt_len).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                &mut seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            slot_to_active[slot_id] = active.len();
            staged_active_indices.push(active.len());
            active.push(seq);
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
        }

        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "prefill step scheduled zero sequences".to_owned(),
            ));
        }

        let spec_bypassed = self
            .speculative
            .is_batch_bypassed(active.len().saturating_add(waiting_permitted.len()));
        let non_greedy_blocks_spec = !self.speculative.allow_stochastic_verify
            && (any_sampling
                || any_penalty
                || any_logit_mask
                || staged_active_indices.iter().any(|&idx| {
                    let s = &active[idx];
                    s.sampling.needs_sampler() || s.sampling.has_penalty() || s.constraint.is_some()
                }));
        let is_dspark_verify = self.speculative.method.is_neural()
            && !any_logit_mask
            && !non_greedy_blocks_spec
            && !spec_bypassed;
        if self.speculative.method == SpeculativeMethod::Dspark && !is_dspark_verify {
            for idx in staged_active_indices {
                active[idx].dspark_ctx_valid = false;
                active[idx].pending_draft_tokens.clear();
            }
        }

        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        plan.query_start_loc_mut()?[num_seqs] = token_cursor as i32;
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        let mut flags = 0u32;
        if any_sampling {
            flags |= STEP_FLAG_SAMPLING;
        }
        if any_penalty {
            flags |= STEP_FLAG_PENALTY;
        }
        if any_logit_mask {
            flags |= STEP_FLAG_LOGIT_MASK;
        }
        if any_multimodal {
            flags |= STEP_FLAG_MULTIMODAL;
        }
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: token_cursor as u32,
            encoder_graph_bucket: 0,
            num_decoder_rows: token_cursor as u32,
            decoder_graph_bucket: 0,
            num_sample_rows: num_sample_rows as u32,
            is_dspark_verify: u32::from(is_dspark_verify),
            flags,
            _reserved: [0; 3],
        };
        Ok(())
    }

    pub(super) fn stage_mixed_step(
        &mut self,
        step_id: u64,
        mixed_cap: usize,
        active: &mut Vec<ActiveSequence>,
        slot_to_active: &mut [usize],
        waiting_permitted: &mut VecDeque<PendingRequest>,
        now: Instant,
    ) -> Result<MixedStepOutcome> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let max_seqs = geometry.max_seqs as usize;
        let raw_max_step_tokens = geometry.max_step_tokens as usize;
        let dp_width = self.attention_dp_width.clamp(1, 4);
        let per_dp_step_tokens = if dp_width > 1 {
            raw_max_step_tokens.div_ceil(dp_width)
        } else {
            raw_max_step_tokens
        };
        let has_pending_multimodal = active
            .iter()
            .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len() && seq.multimodal.is_some());
        let max_step_tokens = if has_pending_multimodal {
            per_dp_step_tokens
        } else {
            raw_max_step_tokens
        };
        let decode_active_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let pending_prefill_seqs =
            (active.len() - decode_active_count).saturating_add(waiting_permitted.len());
        let max_prefill_chunk = effective_prefill_chunk_cap(
            decode_active_count,
            pending_prefill_seqs,
            self.coordinator.config().max_prefill_chunk,
            per_dp_step_tokens,
        );
        let continued_chunk = active.iter().any(|seq| {
            seq.prefilled_tokens > seq.cached_prefix_tokens
                && seq.prefilled_tokens < seq.prompt_tokens.len()
        });

        let step_budget = if decode_active_count > 0 {
            let base_budget = mixed_cap.max(decode_active_count + 1).min(max_step_tokens);
            if self.prefill_policy.dynamic_budget_enabled && base_budget < max_step_tokens {
                let backlog_tokens = estimate_prefill_backlog_tokens(
                    active,
                    waiting_permitted,
                    page_block_tokens,
                    &self.kv_pool,
                    self.prefix_tree.as_ref(),
                    self.prefill_policy
                        .backlog_high_tokens
                        .max(self.prefill_policy.backlog_low_tokens),
                );
                compute_dynamic_mixed_step_budget(
                    base_budget,
                    max_step_tokens,
                    backlog_tokens,
                    self.prefill_policy,
                )
            } else {
                base_budget
            }
        } else {
            max_step_tokens
        };

        // Pass 1 (Region 0): Reserve KV pages and stage all prompt-complete active decode
        // sequences first so in-flight decodes never starve. When speculative decoding is
        // active (`spec_mixed_prefill`), stage `1 + num_drafts` tokens per decode sequence.
        let spec_bypassed = self
            .speculative
            .is_batch_bypassed(active.len().saturating_add(waiting_permitted.len()));
        let any_non_greedy_mix = !self.speculative.allow_stochastic_verify
            && (active.iter().any(|s| {
                s.sampling.needs_sampler() || s.sampling.has_penalty() || s.constraint.is_some()
            }) || waiting_permitted.iter().any(|r| {
                r.sampling.needs_sampler() || r.sampling.has_penalty() || r.constraint.is_some()
            }));
        let spec_active = self.speculative.enabled() && !spec_bypassed && !any_non_greedy_mix;
        let max_ctx = self
            .coordinator
            .config()
            .launch
            .max_model_len
            .unwrap_or(max_pages_per_seq * page_block_tokens);
        let decode_kv_tokens: u64 = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .map(|seq| seq.current_seq_len as u64)
            .sum();
        let eff_spec_tokens = self.speculative.effective_num_tokens_for_step(
            decode_active_count,
            decode_kv_tokens,
            true,
        );
        let mut seq_draft_counts: Vec<usize> = Vec::with_capacity(decode_active_count);
        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let draft_count = if spec_active
                && !seq.pending_draft_tokens.is_empty()
                && !seq.sampling.needs_sampler()
                && seq.constraint.is_none()
                && seq.generated_tokens.len() + 1 < seq.target_output_len
            {
                let rem_ctx = max_ctx.saturating_sub(seq.current_seq_len + 1);
                let rem_out = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len() + 1);
                seq.pending_draft_tokens
                    .len()
                    .min(eff_spec_tokens)
                    .min(rem_ctx)
                    .min(rem_out)
            } else {
                0
            };
            seq_draft_counts.push(draft_count);
            let max_req_len = seq.prompt_tokens.len() + seq.target_output_len;
            let spec_lookahead = if spec_active { eff_spec_tokens } else { 0 };
            let next_seq_len = (seq.current_seq_len + 1 + draft_count + spec_lookahead)
                .min(max_req_len)
                .min(max_ctx);
            seq.ensure_kv_pages_with_cache(
                next_seq_len,
                page_block_tokens,
                max_pages_per_seq,
                &self.kv_pool,
                self.prefix_tree.as_mut(),
                &mut self.prefix_cache_evictions_pages,
                Some(&mut self.ledger),
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
        }

        let mut token_cursor = 0usize;
        let mut dp_tokens = [0usize; 4];
        let mut num_seqs = 0usize;
        let mut num_sample_rows = 0usize;
        let mut any_sampling = false;
        let mut any_penalty = false;
        let mut any_logit_mask = false;
        let mut any_multimodal = false;
        let mut any_spec_drafts = false;
        let has_recurrent_pool = self.recurrent_pool.is_some();

        if decode_active_count > 0 {
            let max_dec_tokens: usize = seq_draft_counts.iter().map(|&d| 1 + d).sum();
            let mut staged_tokens = Vec::with_capacity(max_dec_tokens);
            let mut staged_positions = Vec::with_capacity(max_dec_tokens);
            let mut staged_slots = Vec::with_capacity(max_dec_tokens);
            let mut staged_lookbacks = Vec::with_capacity(decode_active_count * 3);
            let mut staged_seq_lens = Vec::with_capacity(decode_active_count);
            let mut staged_qsl = Vec::with_capacity(decode_active_count);
            let mut staged_sample_rows = Vec::with_capacity(max_dec_tokens);
            let mut staged_temps = Vec::with_capacity(decode_active_count);
            let mut staged_top_p = Vec::with_capacity(decode_active_count);
            let mut staged_top_k = Vec::with_capacity(decode_active_count);
            let mut staged_seeds = Vec::with_capacity(decode_active_count);
            let mut staged_pres_pen = Vec::with_capacity(decode_active_count);
            let mut staged_freq_pen = Vec::with_capacity(decode_active_count);
            let mut staged_mask_flags = Vec::with_capacity(decode_active_count);
            let mut plan = self.coordinator.plan_slot_mut(step_id)?;
            for (dec_idx, seq) in active
                .iter_mut()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let draft_count = seq_draft_counts[dec_idx];
                let width = 1 + draft_count;
                if draft_count > 0 {
                    any_spec_drafts = true;
                }
                let start_pos = seq.current_seq_len;
                touch_seq_swa_window(
                    self.prefix_tree.as_ref(),
                    &seq.page_ids,
                    start_pos,
                    start_pos + width - 1,
                    page_block_tokens,
                );
                let lookback = seq.lookback_window(start_pos);
                let next_len = (start_pos + width) as i32;
                let step_idx = start_pos.saturating_sub(seq.prompt_tokens.len()) as u64 + 1;
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
                let mut row_masked = 0u8;
                if let Some(constraint) = seq.constraint.as_ref()
                    && stage_decode_mask(
                        &mut plan,
                        num_seqs,
                        constraint.as_ref(),
                        &mut self.decode_mask_scratch,
                    )?
                {
                    row_masked = 1;
                    any_logit_mask = true;
                    any_sampling = true;
                }
                staged_qsl.push(token_cursor as i32);
                staged_lookbacks.extend_from_slice(&lookback);
                staged_seq_lens.push(next_len);
                staged_mask_flags.push(row_masked);
                staged_temps.push(seq.sampling.temperature);
                staged_top_p.push(seq.sampling.top_p);
                staged_top_k.push(seq.sampling.top_k);
                staged_seeds.push(seq.sampling.step_seed(step_idx));
                staged_pres_pen.push(seq.sampling.presence_penalty);
                staged_freq_pen.push(seq.sampling.frequency_penalty);
                let slot_i32 = seq.slot_lease.id() as i32;
                for offset in 0..width {
                    let tok = if offset == 0 {
                        seq.last_token
                    } else {
                        seq.pending_draft_tokens[offset - 1]
                    };
                    staged_tokens.push(tok);
                    staged_positions.push((start_pos + offset) as i32);
                    staged_slots.push(slot_i32);
                    staged_sample_rows.push((token_cursor + offset) as i32);
                }
                if spec_active {
                    seq.staged_verify = Some((start_pos, draft_count));
                }
                seq.current_seq_len = next_len as usize;
                token_cursor += width;
                dp_tokens[(slot_i32 as usize) % dp_width] += width;
                num_seqs += 1;
                num_sample_rows += width;
            }
            plan.token_ids_mut()?[..token_cursor].copy_from_slice(&staged_tokens);
            plan.positions_mut()?[..token_cursor].copy_from_slice(&staged_positions);
            plan.req_slot_ids_mut()?[..token_cursor].copy_from_slice(&staged_slots);
            plan.engram_prev_window_mut()?[..num_seqs * 3].copy_from_slice(&staged_lookbacks);
            plan.seq_lens_mut()?[..num_seqs].copy_from_slice(&staged_seq_lens);
            plan.temperatures_mut()?[..num_seqs].copy_from_slice(&staged_temps);
            plan.top_p_mut()?[..num_seqs].copy_from_slice(&staged_top_p);
            plan.top_k_mut()?[..num_seqs].copy_from_slice(&staged_top_k);
            plan.rng_seeds_mut()?[..num_seqs].copy_from_slice(&staged_seeds);
            plan.presence_penalties_mut()?[..num_seqs].copy_from_slice(&staged_pres_pen);
            plan.frequency_penalties_mut()?[..num_seqs].copy_from_slice(&staged_freq_pen);
            plan.penalty_reset_mask_mut()?[..num_seqs].fill(0);
            plan.logit_mask_row_flags_mut()?[..num_seqs].copy_from_slice(&staged_mask_flags);
            if has_recurrent_pool {
                plan.compressor_slot_ids_mut()?[..num_seqs].fill(-1);
                plan.replay_mask_mut()?[..token_cursor].fill(0xFF);
            }
            plan.sample_row_indices_mut()?[..num_sample_rows].copy_from_slice(&staged_sample_rows);
            plan.query_start_loc_mut()?[..num_seqs].copy_from_slice(&staged_qsl);
        }

        let mut prefill_seqs_staged = 0usize;

        // Pass 2 (Region 2 / 0): Stage partial-prefill continuations (`first_pos > 0`).
        let partial_indices = ordered_partial_prefill_indices(active, self.prefill_policy, now);
        for active_idx in partial_indices {
            if token_cursor >= step_budget {
                break;
            }
            let dp_r = (active[active_idx].slot_lease.id() as usize) % dp_width;
            let seq_budget = (step_budget - token_cursor)
                .min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let prompt_len = active[active_idx].prompt_tokens.len();
            let prefilled = active[active_idx].prefilled_tokens;
            let Some((chunk_start, chunk_end)) = prefill_chunk_range_aligned(
                prompt_len,
                prefilled,
                seq_budget,
                max_prefill_chunk,
                self.prefill_chunk_align,
            ) else {
                continue;
            };
            let needed_pages = chunk_end.div_ceil(page_block_tokens);
            let extra_pages = needed_pages.saturating_sub(active[active_idx].page_ids.len());
            if extra_pages > self.reclaimable_kv_pages() {
                continue;
            }
            let seq = &mut active[active_idx];
            if seq.multimodal.is_some() {
                any_multimodal = true;
            }
            let sample_row_index = (chunk_end == prompt_len).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
            prefill_seqs_staged += 1;
        }

        // Pass 3 (Region 3 / 1): Admit new waiting requests.
        while active.len() < max_seqs && token_cursor < step_budget {
            let avail_by_dp = self.slot_pool.available_by_dp(dp_width);
            let max_dp_rem = (0..dp_width)
                .filter(|&d| avail_by_dp[d] > 0)
                .map(|d| per_dp_step_tokens.saturating_sub(dp_tokens[d]))
                .max()
                .unwrap_or(0);
            let remaining_budget = (step_budget - token_cursor).min(max_dp_rem);
            if remaining_budget == 0 {
                break;
            }
            let Some(sel) = select_next_waiting_candidate(
                active,
                waiting_permitted,
                &self.slot_pool,
                &self.kv_pool,
                self.prefix_tree.as_ref(),
                max_seqs,
                page_block_tokens,
                self.loading_area_pages(),
                self.prefill_chunk_align,
                self.prefill_policy,
                self.optimistic_kv_admission,
                now,
                Some((remaining_budget, max_prefill_chunk, num_seqs)),
            ) else {
                break;
            };
            let prompt_len = waiting_permitted[sel.index].prompt_tokens.len();
            if waiting_permitted[sel.index].multimodal.is_some() {
                break;
            }
            if prompt_len == 0 {
                return Err(EngineError::Protocol(
                    "prompt length must be positive".to_owned(),
                ));
            }
            let chunk_align = self.prefill_chunk_align;
            let rem_global = step_budget - token_cursor;
            let Some((best_start, best_end)) = prefill_chunk_range_aligned(
                prompt_len,
                sel.cached_tokens,
                remaining_budget,
                max_prefill_chunk,
                chunk_align,
            ) else {
                break;
            };
            let _ = best_start;
            if spec_active && prefill_seqs_staged > 0 && best_end < prompt_len {
                break;
            }
            let Some(slot_lease) = self.slot_pool.allocate_with_dp_filter(dp_width, |d| {
                let dp_rem = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[d]));
                let Some((_, c_end)) = prefill_chunk_range_aligned(
                    prompt_len,
                    sel.cached_tokens,
                    dp_rem,
                    max_prefill_chunk,
                    chunk_align,
                ) else {
                    return false;
                };
                !(spec_active && prefill_seqs_staged > 0 && c_end < prompt_len)
            }) else {
                break;
            };
            let slot_id = slot_lease.id() as usize;
            let dp_r = slot_id % dp_width;
            let dp_budget = rem_global.min(per_dp_step_tokens.saturating_sub(dp_tokens[dp_r]));
            let Some((chunk_start, chunk_end)) = prefill_chunk_range_aligned(
                prompt_len,
                sel.cached_tokens,
                dp_budget,
                max_prefill_chunk,
                chunk_align,
            ) else {
                break;
            };
            let req = waiting_permitted.remove(sel.index).ok_or_else(|| {
                EngineError::Protocol("waiting queue unexpectedly empty".to_owned())
            })?;
            let mut seq = admit_request_into_sequence(
                req,
                slot_lease,
                sel.demand_pages,
                max_pages_per_seq,
                self.prefix_tree.as_mut(),
                self.recurrent_pool.is_some(),
                &mut self.prefix_cache_queries_tokens,
                &mut self.prefix_cache_hits_tokens,
                &mut self.shadow_page_table,
                &mut self.dirty_pt_slots,
            )?;
            let sample_row_index = (chunk_end == prompt_len).then(|| {
                let row = num_sample_rows;
                num_sample_rows += 1;
                row
            });
            if sample_row_index.is_some() {
                if seq.sampling.needs_sampler() {
                    any_sampling = true;
                }
                if seq.sampling.has_penalty() {
                    any_penalty = true;
                }
            }
            if self.stage_prefill_row(
                step_id,
                &mut seq,
                num_seqs,
                token_cursor,
                chunk_start..chunk_end,
                sample_row_index,
            )? {
                any_logit_mask = true;
                any_sampling = true;
            }
            slot_to_active[slot_id] = active.len();
            active.push(seq);
            let staged_len = chunk_end - chunk_start;
            token_cursor += staged_len;
            dp_tokens[dp_r] += staged_len;
            num_seqs += 1;
            prefill_seqs_staged += 1;
        }

        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "mixed step scheduled zero sequences (KV pool or slots exhausted)".to_owned(),
            ));
        }

        let candidate_decode = prefill_seqs_staged == 0 && decode_active_count == num_seqs;
        let bucket = if candidate_decode && !any_spec_drafts {
            select_graph_bucket(num_seqs as u32, &DECODE_GRAPH_BUCKETS)
        } else {
            0
        };
        let is_pure_decode_fallback = candidate_decode && (bucket > 0 || any_spec_drafts);
        let mut flags = if is_pure_decode_fallback && !any_spec_drafts {
            STEP_FLAG_DECODE_ONLY
        } else {
            0
        };
        if any_sampling {
            flags |= STEP_FLAG_SAMPLING;
        }
        if any_penalty {
            flags |= STEP_FLAG_PENALTY;
        }
        if any_logit_mask {
            flags |= STEP_FLAG_LOGIT_MASK;
        }
        if any_multimodal {
            flags |= STEP_FLAG_MULTIMODAL;
        }

        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        plan.query_start_loc_mut()?[num_seqs] = token_cursor as i32;
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        let mixed_spec_bypassed = self
            .speculative
            .is_batch_bypassed(active.len().saturating_add(waiting_permitted.len()));
        let mixed_is_dspark_verify = self.speculative.method.is_neural()
            && !any_logit_mask
            && !any_non_greedy_mix
            && !mixed_spec_bypassed;
        if self.speculative.method == SpeculativeMethod::Dspark && !mixed_is_dspark_verify {
            for seq in active.iter_mut() {
                seq.dspark_ctx_valid = false;
                seq.pending_draft_tokens.clear();
            }
        }
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: token_cursor as u32,
            encoder_graph_bucket: bucket,
            num_decoder_rows: token_cursor as u32,
            decoder_graph_bucket: bucket,
            num_sample_rows: num_sample_rows as u32,
            is_dspark_verify: u32::from(mixed_is_dspark_verify),
            flags,
            _reserved: [0; 3],
        };

        if is_pure_decode_fallback {
            Ok(MixedStepOutcome::PureDecodeFallback)
        } else {
            let had_chunk = continued_chunk
                || active
                    .iter()
                    .any(|seq| seq.prefilled_tokens < seq.prompt_tokens.len());
            Ok(MixedStepOutcome::MixedOrPrefill {
                had_decodes: decode_active_count > 0,
                had_chunk,
            })
        }
    }

    pub(super) fn stage_prefill_row(
        &mut self,
        step_id: u64,
        seq: &mut ActiveSequence,
        seq_batch_pos: usize,
        token_cursor: usize,
        chunk: std::ops::Range<usize>,
        sample_row_index: Option<usize>,
    ) -> Result<bool> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let chunk_start = chunk.start;
        let chunk_end = chunk.end;
        let max_req_len = seq.prompt_tokens.len() + seq.target_output_len;
        let max_ctx_tokens = max_pages_per_seq * page_block_tokens;
        // Reserve MTP lookahead KV pages on the final prefill chunk so speculative draft steps
        // crossing a 16-token page boundary (e.g. 511 -> 512..513) never alias `dummy_page`.
        let prefill_target_len = if sample_row_index.is_some() && self.speculative.enabled() {
            (chunk_end + self.speculative.num_speculative_tokens)
                .min(max_req_len)
                .min(max_ctx_tokens)
        } else {
            chunk_end
        };
        seq.ensure_kv_pages_with_cache(
            prefill_target_len,
            page_block_tokens,
            max_pages_per_seq,
            &self.kv_pool,
            self.prefix_tree.as_mut(),
            &mut self.prefix_cache_evictions_pages,
            Some(&mut self.ledger),
            &mut self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        touch_seq_swa_window(
            self.prefix_tree.as_ref(),
            &seq.page_ids,
            chunk_start,
            chunk_end.saturating_sub(1),
            page_block_tokens,
        );
        let chunk_len = chunk_end - chunk_start;
        let slot_i32 = seq.slot_lease.id() as i32;
        let lookback = seq.lookback_window(chunk_start);

        let has_recurrent_pool = self.recurrent_pool.is_some();
        let restore_id = if has_recurrent_pool
            && chunk_start == seq.cached_prefix_tokens
            && seq.restore_checkpoint_id >= 0
        {
            let id = seq.restore_checkpoint_id;
            seq.restore_checkpoint_id = -1;
            id
        } else {
            -1
        };
        let _ = self
            .ledger
            .validate_restore_slot(restore_id)
            .map_err(ledger_err)?;

        let mut checkpoint_rows: Vec<(usize, u8)> = Vec::new();
        if let (Some(recurrent_pool), Some(node_tokens)) = (
            self.recurrent_pool.as_ref(),
            self.prefix_tree.as_ref().map(|t| t.block_tokens() as usize),
        ) && !seq.checkpoint_alloc_stopped
        {
            let mut end_tokens = (chunk_start / node_tokens + 1) * node_tokens;
            while end_tokens <= chunk_end {
                if recurrent_pool.available() == 0
                    && let Some(tree) = self.prefix_tree.as_mut()
                {
                    while recurrent_pool.available() == 0 {
                        if tree.reclaim_internal_aux_leases(1) > 0 {
                            continue;
                        }
                        let victims = tree.evict_lru_victims(1);
                        if victims.is_empty() {
                            break;
                        }
                        for victim in &victims {
                            for &pid in victim.lease.ids() {
                                self.ledger.release_shared_ref(pid).map_err(ledger_err)?;
                            }
                        }
                        self.prefix_cache_evictions_pages +=
                            (victims.len() * tree.pages_per_node()) as u64;
                        drop(victims);
                    }
                }
                let Some(ckpt_lease) = recurrent_pool.allocate(1) else {
                    seq.checkpoint_alloc_stopped = true;
                    break;
                };
                let ckpt_id = ckpt_lease.ids()[0];
                if !(0..255).contains(&ckpt_id) {
                    return Err(EngineError::Protocol(format!(
                        "recurrent checkpoint slot {ckpt_id} outside valid uint8 range 0..255"
                    )));
                }
                let rel_row = (end_tokens - 1) - chunk_start;
                checkpoint_rows.push((rel_row, ckpt_id as u8));
                seq.pending_checkpoints.push((end_tokens, ckpt_lease));
                end_tokens += node_tokens;
            }
        }

        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        plan.token_ids_mut()?[token_cursor..token_cursor + chunk_len]
            .copy_from_slice(&seq.prompt_tokens[chunk_start..chunk_end]);
        {
            let positions = &mut plan.positions_mut()?[token_cursor..token_cursor + chunk_len];
            for (offset, dst) in positions.iter_mut().enumerate() {
                *dst = (chunk_start + offset) as i32;
            }
        }
        plan.req_slot_ids_mut()?[token_cursor..token_cursor + chunk_len].fill(slot_i32);
        plan.engram_prev_window_mut()?[seq_batch_pos * 3..seq_batch_pos * 3 + 3]
            .copy_from_slice(&lookback);
        plan.query_start_loc_mut()?[seq_batch_pos] = token_cursor as i32;
        plan.seq_lens_mut()?[seq_batch_pos] = chunk_end as i32;
        if has_recurrent_pool {
            plan.compressor_slot_ids_mut()?[seq_batch_pos] = restore_id;
            let replay_slice = &mut plan.replay_mask_mut()?[token_cursor..token_cursor + chunk_len];
            replay_slice.fill(0xFF);
            for (rel_row, ckpt_u8) in checkpoint_rows {
                replay_slice[rel_row] = ckpt_u8;
            }
        }
        let mut row_has_logit_mask = false;
        if let Some(sample_row) = sample_row_index {
            plan.sample_row_indices_mut()?[sample_row] = (token_cursor + chunk_len - 1) as i32;
            if sample_row < plan.temperatures_mut()?.len() {
                plan.temperatures_mut()?[sample_row] = seq.sampling.temperature;
                plan.top_p_mut()?[sample_row] = seq.sampling.top_p;
                plan.top_k_mut()?[sample_row] = seq.sampling.top_k;
                plan.rng_seeds_mut()?[sample_row] = seq.sampling.step_seed(0);
                plan.presence_penalties_mut()?[sample_row] = seq.sampling.presence_penalty;
                plan.frequency_penalties_mut()?[sample_row] = seq.sampling.frequency_penalty;
                plan.penalty_reset_mask_mut()?[sample_row] = 1;
                if let Some(constraint) = seq.constraint.as_ref() {
                    let base = sample_row * LOGIT_MASK_WORDS;
                    let bits = &mut plan.logit_mask_bits_mut()?[base..base + LOGIT_MASK_WORDS];
                    row_has_logit_mask = constraint.fill_allowed_mask(bits);
                }
                plan.logit_mask_row_flags_mut()?[sample_row] = u8::from(row_has_logit_mask);
            }
        }
        seq.prefilled_tokens = chunk_end;
        seq.current_seq_len = chunk_end;
        Ok(row_has_logit_mask)
    }
}
