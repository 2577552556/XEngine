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

/// Owned by one append-only sequence. Each entry links to the previous occurrence
/// of the same suffix, so a recent short match cannot hide an older long match.
#[derive(Default)]
pub(super) struct LongCtxNgramIndex {
    latest: std::collections::HashMap<[i32; 3], usize>,
    previous: Vec<Option<std::num::NonZeroUsize>>,
}

pub(super) fn ngram_draft_tokens_fast(
    index: &mut Option<Box<LongCtxNgramIndex>>,
    prompt: &[i32],
    generated: &[i32],
    config: &SpeculativeConfig,
) -> Vec<i32> {
    let len = prompt.len() + generated.len();
    if len <= 4096 || config.prompt_lookup_min < 3 || config.num_speculative_tokens == 0 {
        return ngram_draft_tokens_chained(prompt, generated, config);
    }
    let token = |i: usize| {
        if i < prompt.len() {
            prompt[i]
        } else {
            generated[i - prompt.len()]
        }
    };
    let key = |end: usize| [token(end - 3), token(end - 2), token(end - 1)];
    let idx = index.get_or_insert_with(Box::default);
    // Index exclusive ends 3..len. The final suffix has no continuation yet.
    for end in idx.previous.len() + 3..len {
        let prev = idx.latest.insert(key(end), end);
        idx.previous
            .push(prev.and_then(std::num::NonZeroUsize::new));
    }
    let max_n = config.prompt_lookup_max.min(len - 1);
    let mut best_len = config.prompt_lookup_min - 1;
    let mut best_end = None;
    let mut cursor = idx.latest.get(&key(len)).copied();
    while let Some(end) = cursor {
        if end <= best_len {
            break;
        }
        let mut n = 3;
        while n < max_n && n < end && token(end - n - 1) == token(len - n - 1) {
            n += 1;
        }
        if n > best_len {
            best_len = n;
            best_end = Some(end);
            if n == max_n {
                break;
            }
        }
        cursor = idx.previous[end - 3].map(std::num::NonZeroUsize::get);
    }
    match best_end {
        Some(end) => (end..len.min(end + config.num_speculative_tokens))
            .map(token)
            .collect(),
        None => Vec::new(),
    }
}

impl ServingEngine {
    pub(super) fn stage_speculative_decode_step(
        &mut self,
        step_id: u64,
        active: &mut [ActiveSequence],
        page_block_tokens: usize,
        max_pages_per_seq: usize,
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
        let num_spec_tokens =
            self.speculative
                .effective_num_tokens_for_step(decode_count, decode_kv_tokens, false);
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

#[cfg(test)]
mod ngram_index_tests {
    use super::*;
    use crate::coordinator::SpeculativeMethod;

    #[test]
    fn interleaved_indices_preserve_longest_then_latest_and_partial_drafts() {
        let mut prompts = [vec![0; 4096], vec![0; 4096]];
        for (i, p) in prompts.iter_mut().enumerate() {
            p.extend([
                1,
                2,
                3,
                4,
                5,
                7,
                8,
                9,
                1,
                2,
                3,
                4,
                5,
                10 + i as i32,
                11,
                12,
                9,
                9,
                3,
                4,
                5,
                20,
                21,
                22,
                1,
                2,
                3,
                4,
                5,
            ]);
        }
        for min in [3, 4, 5] {
            let cfg = SpeculativeConfig {
                method: SpeculativeMethod::Ngram,
                num_speculative_tokens: 3,
                prompt_lookup_min: min,
                prompt_lookup_max: 5,
                ..SpeculativeConfig::default()
            };
            let mut indices = [None, None];
            let suffix = [4, 5, 6, 6, 6, 6, 6, 6, 3, 4, 5, 1, 2, 3, 4, 5];
            for n in 0..=suffix.len() {
                for (i, prompt) in prompts.iter().enumerate() {
                    let tokens = &suffix[..n];
                    let draft = ngram_draft_tokens_fast(&mut indices[i], prompt, tokens, &cfg);
                    if n == 0 {
                        assert_eq!(draft, [10 + i as i32, 11, 12]);
                    }
                    assert_eq!(draft, ngram_draft_tokens_chained(prompt, tokens, &cfg));
                    let idx = indices[i].as_ref().expect("active index");
                    assert_eq!(idx.previous.len(), prompt.len() + n - 3);
                }
            }
        }
    }

    #[test]
    fn index_crosses_threshold_and_keeps_overlapping_one_token_continuation() {
        let cfg = SpeculativeConfig {
            method: SpeculativeMethod::Ngram,
            num_speculative_tokens: 3,
            prompt_lookup_min: 3,
            prompt_lookup_max: 5,
            ..SpeculativeConfig::default()
        };
        let prompt = vec![42; 4096];
        let mut index = None;
        assert_eq!(
            ngram_draft_tokens_fast(&mut index, &prompt, &[], &cfg),
            [42]
        );
        assert!(index.is_none());
        assert_eq!(
            ngram_draft_tokens_fast(&mut index, &prompt, &[42], &cfg),
            [42]
        );
        assert!(index.is_some());
    }
}
