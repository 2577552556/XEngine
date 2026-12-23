// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Ngram speculative drafting and speculative verification step staging.

use std::sync::atomic::AtomicU64;

use xe_wire::{STEP_FLAG_SAMPLING, StepHeader, StepOpcode};

use super::{ActiveSequence, ServingEngine, sync_dirty_page_table_rows, touch_seq_swa_window};
use crate::coordinator::{EngineError, Result, SpeculativeConfig};

#[cfg(test)]
pub(super) fn ngram_draft_tokens(history: &[i32], config: &SpeculativeConfig) -> Vec<i32> {
    ngram_draft_tokens_chained(history, &[], config)
}

/// Zero-copy reverse n-gram lookup over the logical concatenation `prompt || generated`.
pub(super) fn ngram_draft_tokens_chained(
    prompt: &[i32],
    generated: &[i32],
    config: &SpeculativeConfig,
) -> Vec<i32> {
    let total_len = prompt.len() + generated.len();
    if total_len < 2 || config.num_speculative_tokens == 0 {
        return Vec::new();
    }
    let p_len = prompt.len();
    let tok_at = |idx: usize| -> i32 {
        if idx < p_len {
            prompt[idx]
        } else {
            generated[idx - p_len]
        }
    };
    let max_n = config.prompt_lookup_max.min(total_len - 1);
    for n in (config.prompt_lookup_min..=max_n).rev() {
        let suffix_start = total_len - n;
        for start in (0..=total_len - n - 1).rev() {
            if (0..n).all(|k| tok_at(start + k) == tok_at(suffix_start + k)) {
                let draft_start = start + n;
                let draft_end = (draft_start + config.num_speculative_tokens).min(total_len);
                let mut out = Vec::with_capacity(draft_end - draft_start);
                for idx in draft_start..draft_end {
                    out.push(tok_at(idx));
                }
                return out;
            }
        }
    }
    Vec::new()
}

impl ServingEngine {
    pub(super) fn stage_speculative_decode_step(
        &mut self,
        step_id: u64,
        active: &mut [ActiveSequence],
        page_block_tokens: usize,
        max_pages_per_seq: usize,
    ) -> Result<()> {
        let decode_count = active
            .iter()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            .count();
        let num_spec_tokens = self.speculative.effective_num_tokens(decode_count);
        let mut num_seqs = 0usize;
        let mut total_tokens = 0usize;

        // Pass 1: reserve lookahead KV pages and update SWA LRU without heap allocations.
        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let start_pos = seq.current_seq_len;
            let remaining = seq
                .target_output_len
                .saturating_sub(seq.generated_tokens.len());
            let k_eff = seq
                .pending_draft_tokens
                .len()
                .min(num_spec_tokens)
                .min(remaining.saturating_sub(1));
            let row_count = k_eff + 1;
            let target_len = start_pos + row_count;
            let max_req_len = seq.prompt_tokens.len() + seq.target_output_len;
            let lookahead_len = (target_len + num_spec_tokens).min(max_req_len);
            seq.ensure_kv_pages_with_cache(
                lookahead_len,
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
                start_pos,
                target_len.saturating_sub(1),
                page_block_tokens,
            );
            total_tokens += row_count;
            num_seqs += 1;
        }

        if num_seqs == 0 {
            return Err(EngineError::Protocol(
                "speculative decode scheduled zero prompt-complete sequences".to_owned(),
            ));
        }

        // Pass 2: stage directly into SHM plan buffers (zero per-step Vec allocations).
        let mut plan = self.coordinator.plan_slot_mut(step_id)?;
        {
            let token_ids = plan.token_ids_mut()?;
            let mut cursor = 0usize;
            for seq in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let k_eff = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1));
                token_ids[cursor] = seq.last_token;
                cursor += 1;
                token_ids[cursor..cursor + k_eff]
                    .copy_from_slice(&seq.pending_draft_tokens[..k_eff]);
                cursor += k_eff;
            }
        }
        {
            let positions = plan.positions_mut()?;
            let mut cursor = 0usize;
            for seq in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                let start_pos = seq.current_seq_len;
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                for row in 0..row_count {
                    positions[cursor + row] = (start_pos + row) as i32;
                }
                cursor += row_count;
            }
        }
        {
            let req_slots = plan.req_slot_ids_mut()?;
            let mut cursor = 0usize;
            for seq in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                req_slots[cursor..cursor + row_count].fill(seq.slot_lease.id() as i32);
                cursor += row_count;
            }
        }
        {
            let engram_prev = plan.engram_prev_window_mut()?;
            for (seq_idx, seq) in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let lookback = seq.lookback_window(seq.current_seq_len);
                engram_prev[seq_idx * 3..seq_idx * 3 + 3].copy_from_slice(&lookback);
            }
        }
        {
            let seq_lens = plan.seq_lens_mut()?;
            for (seq_idx, seq) in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                seq_lens[seq_idx] = (seq.current_seq_len + row_count) as i32;
            }
        }
        {
            let query_start_loc = plan.query_start_loc_mut()?;
            query_start_loc[0] = 0;
            let mut cursor = 0usize;
            for (seq_idx, seq) in active
                .iter()
                .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                .enumerate()
            {
                let remaining = seq
                    .target_output_len
                    .saturating_sub(seq.generated_tokens.len());
                let row_count = seq
                    .pending_draft_tokens
                    .len()
                    .min(num_spec_tokens)
                    .min(remaining.saturating_sub(1))
                    + 1;
                cursor += row_count;
                query_start_loc[seq_idx + 1] = cursor as i32;
            }
        }
        {
            let sample_rows = plan.sample_row_indices_mut()?;
            for (row, dst) in sample_rows[..total_tokens].iter_mut().enumerate() {
                *dst = row as i32;
            }
        }
        if self.recurrent_pool.is_some() {
            plan.compressor_slot_ids_mut()?[..num_seqs].fill(-1);
            plan.replay_mask_mut()?[..total_tokens].fill(0xFF);
        }
        let any_sampling = active.iter().any(|seq| {
            seq.prefilled_tokens == seq.prompt_tokens.len() && seq.sampling.needs_sampler()
        });
        if any_sampling {
            {
                let temps = plan.temperatures_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    temps[seq_idx] = seq.sampling.temperature;
                }
            }
            {
                let top_p = plan.top_p_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    top_p[seq_idx] = seq.sampling.top_p;
                }
            }
            {
                let top_k = plan.top_k_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    top_k[seq_idx] = seq.sampling.top_k;
                }
            }
            {
                let seeds = plan.rng_seeds_mut()?;
                for (seq_idx, seq) in active
                    .iter()
                    .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
                    .enumerate()
                {
                    let step_idx =
                        seq.current_seq_len.saturating_sub(seq.prompt_tokens.len()) as u64 + 1;
                    seeds[seq_idx] = seq.sampling.step_seed(step_idx);
                }
            }
        }
        sync_dirty_page_table_rows(
            &mut plan,
            step_id,
            max_pages_per_seq,
            &self.shadow_page_table,
            &mut self.dirty_pt_slots,
        )?;
        *plan.header_mut()? = StepHeader {
            step_id: AtomicU64::new(0),
            opcode: StepOpcode::NormalStep as u32,
            num_seqs: num_seqs as u32,
            num_encoder_tokens: total_tokens as u32,
            encoder_graph_bucket: 0,
            num_decoder_rows: total_tokens as u32,
            decoder_graph_bucket: 0,
            num_sample_rows: total_tokens as u32,
            is_dspark_verify: 1,
            flags: if any_sampling { STEP_FLAG_SAMPLING } else { 0 },
            _reserved: [0; 3],
        };
        for seq in active
            .iter_mut()
            .filter(|seq| seq.prefilled_tokens == seq.prompt_tokens.len())
        {
            let start_pos = seq.current_seq_len;
            let remaining = seq
                .target_output_len
                .saturating_sub(seq.generated_tokens.len());
            let k_eff = seq
                .pending_draft_tokens
                .len()
                .min(num_spec_tokens)
                .min(remaining.saturating_sub(1));
            seq.staged_verify = Some((start_pos, k_eff));
            seq.current_seq_len = start_pos + k_eff + 1;
        }
        Ok(())
    }
}
