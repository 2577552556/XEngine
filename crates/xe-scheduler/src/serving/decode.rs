// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Pure decode step staging, reusable decode scratch buffers, and PP 1F1B cohort overlap.

use std::sync::atomic::AtomicU64;

use xe_wire::{
    DECODE_GRAPH_BUCKETS, LOGIT_MASK_WORDS, MAX_DECODE_GRAPH_SEQS, STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_LOGIT_MASK, STEP_FLAG_NEXT_PREPUBLISHED, STEP_FLAG_PENALTY, STEP_FLAG_SAMPLING,
    StepHeader, StepOpcode,
};

use super::{
    ActiveSequence, ServingEngine, TokenConstraint, decode_extra_kv_pages_needed,
    sync_dirty_page_table_rows, touch_seq_swa_window,
};
use crate::coordinator::{EngineError, Result, SpeculativeMethod};
use crate::select_graph_bucket;

/// Mutable pipeline state bundled for [`ServingEngine::advance_pp_1f1b_decode`].
pub(super) struct Pp1f1bDecodeState<'a> {
    pub(super) steps_out: &'a mut u64,
    pub(super) published_ahead: &'a mut Option<(u64, bool)>,
    pub(super) pp_1f1b_split: &'a mut Option<(usize, bool)>,
}

// Each decode step overwrites the active rows before copying them to its plan slot.
pub(super) struct DecodeScratch {
    pub(super) tokens: Box<[i32]>,
    pub(super) positions: Box<[i32]>,
    pub(super) slots: Box<[i32]>,
    pub(super) lookbacks: Box<[i32]>,
    pub(super) seq_lens: Box<[i32]>,
    pub(super) temps: Box<[f32]>,
    pub(super) top_p: Box<[f32]>,
    pub(super) top_k: Box<[i32]>,
    pub(super) seeds: Box<[u64]>,
    pub(super) pres_pen: Box<[f32]>,
    pub(super) freq_pen: Box<[f32]>,
    pub(super) mask_flags: Box<[u8]>,
}

impl DecodeScratch {
    pub(super) fn new(rows: usize) -> Self {
        Self {
            tokens: vec![0; rows].into_boxed_slice(),
            positions: vec![0; rows].into_boxed_slice(),
            slots: vec![0; rows].into_boxed_slice(),
            lookbacks: vec![0; rows * 3].into_boxed_slice(),
            seq_lens: vec![0; rows].into_boxed_slice(),
            temps: vec![0.0; rows].into_boxed_slice(),
            top_p: vec![0.0; rows].into_boxed_slice(),
            top_k: vec![0; rows].into_boxed_slice(),
            seeds: vec![0; rows].into_boxed_slice(),
            pres_pen: vec![0.0; rows].into_boxed_slice(),
            freq_pen: vec![0.0; rows].into_boxed_slice(),
            mask_flags: vec![0; rows].into_boxed_slice(),
        }
    }
}

pub(super) fn pp_1f1b_cohorts_ready(
    active: &[ActiveSequence],
    mid: usize,
    max_ctx: usize,
    has_prefix_cache: bool,
) -> bool {
    active.len() >= 4
        && mid > 0
        && mid < active.len()
        && active.iter().all(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len()
                && (!has_prefix_cache || seq.computed_prompt_tokens == seq.prompt_tokens.len())
                && seq.constraint.is_none()
                && seq.current_seq_len + 2 < max_ctx
                && seq.generated_tokens.len() + 2 <= seq.target_output_len
        })
}

/// Whether every active sequence is prompt-complete and still needs a decode step after the
/// step being planned, given `in_flight` earlier steps whose tokens are not harvested yet.
pub(super) fn decode_continues_for_all(
    active: &[ActiveSequence],
    waiting_admissible: bool,
    in_flight: usize,
    has_prefix_cache: bool,
) -> bool {
    !waiting_admissible
        && !active.is_empty()
        && active.iter().all(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len()
                && (!has_prefix_cache || seq.computed_prompt_tokens == seq.prompt_tokens.len())
                && seq.constraint.is_none()
                && seq.generated_tokens.len() + in_flight + 1 < seq.target_output_len
        })
}

pub(super) fn stage_decode_mask(
    plan: &mut xe_shm::StepPlanSlotMut<'_>,
    row: usize,
    constraint: &dyn TokenConstraint,
    scratch: &mut Vec<u32>,
) -> Result<bool> {
    // A constraint can set only selected bits, or decline to mask this row.
    scratch.clear();
    scratch.resize(LOGIT_MASK_WORDS, 0);
    if !constraint.fill_allowed_mask(scratch) {
        return Ok(false);
    }
    let start = row * LOGIT_MASK_WORDS;
    plan.logit_mask_bits_mut()?[start..start + LOGIT_MASK_WORDS].copy_from_slice(scratch);
    Ok(true)
}

impl ServingEngine {
    pub(super) fn stage_decode_or_pp_1f1b(
        &mut self,
        sid: u64,
        active: &mut [ActiveSequence],
        pp_1f1b_split: &mut Option<(usize, bool)>,
        max_ctx: usize,
        has_partial_prefill: bool,
        waiting_admissible: bool,
    ) -> Result<()> {
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let mid = active.len().div_ceil(2);
        let has_prefix_cache = self.has_prefix_cache();
        if self.pp_decode_pipeline
            && !self.speculative.enabled()
            && !has_partial_prefill
            && !waiting_admissible
            && pp_1f1b_cohorts_ready(active, mid, max_ctx, has_prefix_cache)
        {
            self.stage_decode_step(
                sid,
                &mut active[..mid],
                page_block_tokens,
                max_pages_per_seq,
                true,
            )?;
            *pp_1f1b_split = Some((mid, true));
            Ok(())
        } else {
            self.stage_decode_step(sid, active, page_block_tokens, max_pages_per_seq, true)
        }
    }

    pub(super) fn advance_pp_1f1b_decode(
        &mut self,
        step_id: u64,
        ahead_promise: Option<bool>,
        cohort: (usize, bool),
        limits: (usize, bool),
        active: &mut [ActiveSequence],
        state: Pp1f1bDecodeState<'_>,
    ) -> Result<()> {
        let (mid, next_is_b) = cohort;
        let (max_ctx, waiting_admissible) = limits;
        let Pp1f1bDecodeState {
            steps_out,
            published_ahead,
            pp_1f1b_split,
        } = state;
        let geometry = self.coordinator.config().geometry;
        let page_block_tokens = geometry.page_block_tokens as usize;
        let max_pages_per_seq = geometry.max_pages_per_seq as usize;
        let publish_next = match ahead_promise {
            Some(promise) => promise,
            None => {
                self.or_plan_flags(step_id, STEP_FLAG_NEXT_PREPUBLISHED)?;
                self.publish_step_fenced(step_id, active)?;
                *steps_out += 1;
                true
            }
        };
        if publish_next {
            let next_sid = self.step_cursor + 1;
            self.step_cursor = next_sid;
            self.last_generation_schedule.decode_steps += 1;
            let cohort = if next_is_b {
                &mut active[mid..]
            } else {
                &mut active[..mid]
            };
            self.stage_decode_step(next_sid, cohort, page_block_tokens, max_pages_per_seq, true)?;
            let has_prefix_cache = self.has_prefix_cache();
            let next_slice: &[ActiveSequence] = if next_is_b { &*active } else { &active[mid..] };
            let next_promise = !waiting_admissible
                && active.len() >= 4
                && mid > 0
                && mid < active.len()
                && decode_extra_kv_pages_needed(next_slice, page_block_tokens, 1)
                    <= self.reclaimable_kv_pages()
                && next_slice.iter().all(|seq| {
                    seq.prefilled_tokens == seq.prompt_tokens.len()
                        && (!has_prefix_cache
                            || seq.computed_prompt_tokens == seq.prompt_tokens.len())
                        && seq.current_seq_len + 1 < max_ctx
                        && seq.generated_tokens.len() + 2 <= seq.target_output_len
                });
            if next_promise {
                self.or_plan_flags(next_sid, STEP_FLAG_NEXT_PREPUBLISHED)?;
            }
            self.publish_step_fenced(next_sid, active)?;
            *steps_out += 1;
            *published_ahead = Some((next_sid, next_promise));
            *pp_1f1b_split = Some((mid, !next_is_b));
        } else {
            *pp_1f1b_split = None;
        }
        Ok(())
    }

    pub(super) fn stage_decode_step(
        &mut self,
        step_id: u64,
        active: &mut [ActiveSequence],
        page_block_tokens: usize,
        max_pages_per_seq: usize,
        commit_tokens_immediately: bool,
    ) -> Result<()> {
        let mut decode_count = 0usize;
        let mut decode_kv_tokens = 0u64;
        for seq in active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            decode_count += 1;
            decode_kv_tokens = decode_kv_tokens.saturating_add(seq.current_seq_len as u64);
        }
        let spec_bypassed = self.speculative.is_batch_bypassed(decode_count)
            || (self.speculative.enabled()
                && self.speculative.effective_num_tokens_for_step(
                    decode_count,
                    decode_kv_tokens,
                    false,
                ) == 0);
        let any_constraint = active
            .iter()
            .any(|seq| seq.prefilled_tokens == seq.prompt_tokens.len() && seq.constraint.is_some());
        let any_sampling = any_constraint
            || active.iter().any(|seq| {
                seq.prefilled_tokens == seq.prompt_tokens.len() && seq.sampling.needs_sampler()
            });
        let any_penalty = active.iter().any(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len() && seq.sampling.has_penalty()
        });
        let allow_spec_with_sampling =
            self.speculative.allow_stochastic_verify && !any_constraint && !any_penalty;
        let all_dspark_ctx_valid = self.speculative.method != SpeculativeMethod::Dspark
            || active
                .iter()
                .all(|seq| seq.prefilled_tokens != seq.prompt_tokens.len() || seq.dspark_ctx_valid);
        let has_drafts = !spec_bypassed
            && all_dspark_ctx_valid
            && (!any_sampling || allow_spec_with_sampling)
            && active.iter().any(|seq| {
                seq.prefilled_tokens == seq.prompt_tokens.len()
                    && !seq.pending_draft_tokens.is_empty()
                    && seq.generated_tokens.len() + 1 < seq.target_output_len
            });
        if self.speculative.enabled() && !spec_bypassed {
            if !commit_tokens_immediately {
                return Err(EngineError::Protocol(
                    "speculative decode cannot be pre-staged before drafts are harvested"
                        .to_owned(),
                ));
            }
            if has_drafts {
                return self.stage_speculative_decode_step(
                    step_id,
                    active,
                    page_block_tokens,
                    max_pages_per_seq,
                );
            }
        }
        if self.speculative.method == SpeculativeMethod::Dspark {
            for seq in active
                .iter_mut()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                seq.dspark_ctx_valid = false;
                seq.pending_draft_tokens.clear();
            }
        }
        let num_seqs = decode_count;
        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "decode step scheduled zero prompt-complete sequences".to_owned(),
            ));
        }

        let bucket = select_graph_bucket(num_seqs as u32, &DECODE_GRAPH_BUCKETS);
        if bucket == 0 {
            return Err(EngineError::Protocol(format!(
                "decode batch size {num_seqs} exceeds max decode CUDA Graph bucket ({MAX_DECODE_GRAPH_SEQS})"
            )));
        }

        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let next_seq_len = seq.current_seq_len + 1;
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

        let staged = &mut self.decode_scratch;
        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        let mut any_logit_mask = false;
        for (row_idx, seq) in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .enumerate()
        {
            let start_pos = seq.current_seq_len;
            touch_seq_swa_window(
                self.prefix_tree.as_ref(),
                &seq.page_ids,
                start_pos,
                start_pos,
                page_block_tokens,
            );
            let lookback = seq.lookback_window(start_pos);
            let pos = start_pos as i32;
            let next_len = pos + 1;
            if commit_tokens_immediately {
                staged.tokens[row_idx] = seq.last_token;
                seq.current_seq_len = next_len as usize;
            }
            staged.positions[row_idx] = pos;
            staged.slots[row_idx] = seq.slot_lease.id() as i32;
            staged.lookbacks[row_idx * 3..row_idx * 3 + 3].copy_from_slice(&lookback);
            staged.seq_lens[row_idx] = next_len;
            if any_sampling {
                let step_idx = start_pos.saturating_sub(seq.prompt_tokens.len()) as u64 + 1;
                staged.temps[row_idx] = seq.sampling.temperature;
                staged.top_p[row_idx] = seq.sampling.top_p;
                staged.top_k[row_idx] = seq.sampling.top_k;
                staged.seeds[row_idx] = seq.sampling.step_seed(step_idx);
                if any_penalty {
                    staged.pres_pen[row_idx] = seq.sampling.presence_penalty;
                    staged.freq_pen[row_idx] = seq.sampling.frequency_penalty;
                }
            }
            if any_constraint {
                let mut row_masked = 0u8;
                if let Some(constraint) = seq.constraint.as_ref()
                    && stage_decode_mask(
                        &mut plan,
                        row_idx,
                        constraint.as_ref(),
                        &mut self.decode_mask_scratch,
                    )?
                {
                    row_masked = 1;
                    any_logit_mask = true;
                }
                staged.mask_flags[row_idx] = row_masked;
            }
        }
        if commit_tokens_immediately {
            plan.token_ids_mut()?[..num_seqs].copy_from_slice(&staged.tokens[..num_seqs]);
        }
        plan.positions_mut()?[..num_seqs].copy_from_slice(&staged.positions[..num_seqs]);
        plan.req_slot_ids_mut()?[..num_seqs].copy_from_slice(&staged.slots[..num_seqs]);
        plan.engram_prev_window_mut()?[..num_seqs * 3]
            .copy_from_slice(&staged.lookbacks[..num_seqs * 3]);
        plan.seq_lens_mut()?[..num_seqs].copy_from_slice(&staged.seq_lens[..num_seqs]);
        if any_sampling {
            plan.temperatures_mut()?[..num_seqs].copy_from_slice(&staged.temps[..num_seqs]);
            plan.top_p_mut()?[..num_seqs].copy_from_slice(&staged.top_p[..num_seqs]);
            plan.top_k_mut()?[..num_seqs].copy_from_slice(&staged.top_k[..num_seqs]);
            plan.rng_seeds_mut()?[..num_seqs].copy_from_slice(&staged.seeds[..num_seqs]);
            if any_penalty {
                plan.presence_penalties_mut()?[..num_seqs]
                    .copy_from_slice(&staged.pres_pen[..num_seqs]);
                plan.frequency_penalties_mut()?[..num_seqs]
                    .copy_from_slice(&staged.freq_pen[..num_seqs]);
                plan.penalty_reset_mask_mut()?[..num_seqs].fill(0);
            }
            if any_logit_mask {
                plan.logit_mask_row_flags_mut()?[..num_seqs]
                    .copy_from_slice(&staged.mask_flags[..num_seqs]);
            }
        }
        {
            let sample_rows = plan.sample_row_indices_mut()?;
            for (row, dst) in sample_rows[..num_seqs].iter_mut().enumerate() {
                *dst = row as i32;
            }
        }
        {
            let qsl = plan.query_start_loc_mut()?;
            for (row, dst) in qsl[..num_seqs].iter_mut().enumerate() {
                *dst = row as i32;
            }
            qsl[num_seqs] = num_seqs as i32;
        }
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        let mut flags = STEP_FLAG_DECODE_ONLY;
        if any_sampling {
            flags |= STEP_FLAG_SAMPLING;
        }
        if any_penalty {
            flags |= STEP_FLAG_PENALTY;
        }
        if any_logit_mask {
            flags |= STEP_FLAG_LOGIT_MASK;
        }
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: num_seqs as u32,
            encoder_graph_bucket: bucket,
            num_decoder_rows: num_seqs as u32,
            decoder_graph_bucket: bucket,
            num_sample_rows: num_seqs as u32,
            is_dspark_verify: 0,
            flags,
            _reserved: [0; 3],
        };
        Ok(())
    }
}
