// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Deterministic scripted mock serve loop for HTTP contract tests and integration harnesses.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use xe_wire::LOGIT_MASK_WORDS;

use super::{
    EngineActivityState, EngineState, EventSink, LoopCommand, LoopEvent, LoopFinishReason,
    OnlineMetrics, QueuedWorkload, QueuedWorkloadTally, SamplingParams, ServeLoopHandle,
    StepLogprob, StepTopLogprob, SubmitError, TokenConstraint,
};

// Mock loop (contract tests + Nebula integration harness)
// ---------------------------------------------------------------------------

/// Deterministic scripted backend used by HTTP contract tests and integration harnesses.
#[derive(Debug, Clone)]
pub struct MockScript {
    pub tokens: Vec<u32>,
    pub finish: LoopFinishReason,
    pub per_token_delay: Duration,
    pub max_waiting: usize,
    pub max_seqs: usize,
    pub page_block_tokens: usize,
    pub max_pages_per_seq: usize,
    pub kv_capacity: usize,
    pub fail_after: Option<usize>,
    pub cached_tokens: usize,
}

impl Default for MockScript {
    fn default() -> Self {
        Self {
            tokens: vec![1, 2, 3],
            finish: LoopFinishReason::Length,
            per_token_delay: Duration::from_millis(1),
            max_waiting: 8,
            max_seqs: 128,
            page_block_tokens: 16,
            max_pages_per_seq: 256,
            kv_capacity: 49_152,
            fail_after: None,
            cached_tokens: 0,
        }
    }
}

/// Spawn a scripted in-process loop (no GPU, no SHM).
pub fn spawn_mock(script: MockScript) -> ServeLoopHandle {
    let max_waiting = script.max_waiting.max(1);
    let max_seqs = script.max_seqs.max(1);
    let max_in_flight_total = (max_seqs + max_waiting) as u64;
    let (tx, rx) = std::sync::mpsc::sync_channel::<LoopCommand>((max_seqs + max_waiting) * 2 + 16);
    let state = Arc::new(AtomicU8::new(EngineState::Ready as u8));
    let metrics = Arc::new(OnlineMetrics::default());
    metrics
        .kv_pages_capacity
        .store(script.kv_capacity as u64, Ordering::Relaxed);
    let pending = Arc::new(AtomicU64::new(0));
    let handle = ServeLoopHandle {
        tx: Arc::new(Mutex::new(tx)),
        state: Arc::clone(&state),
        metrics: Arc::clone(&metrics),
        thread: Arc::new(Mutex::new(None)),
        pending: Arc::clone(&pending),
        max_in_flight_total,
        page_block_tokens: script.page_block_tokens.max(1),
        max_pages_per_seq: script.max_pages_per_seq.max(1),
        kv_capacity: script.kv_capacity.max(1),
    };
    let mock_pending = Arc::clone(&pending);
    let mock_state = Arc::clone(&state);
    let thread = std::thread::Builder::new()
        .name("xengine-serve-mock".to_owned())
        .spawn(move || {
            struct MockSeq {
                id: u64,
                sink: EventSink,
                cursor: usize,
                last_emit: Instant,
                sampling: SamplingParams,
                constraint: Option<Box<dyn TokenConstraint>>,
            }
            type MockWaiting = (
                u64,
                EventSink,
                SamplingParams,
                Option<Box<dyn TokenConstraint>>,
            );
            let mut active: Vec<MockSeq> = Vec::new();
            let mut waiting: VecDeque<MockWaiting> = VecDeque::new();
            let mut queued_tally = QueuedWorkloadTally::default();
            let mut cancelled: HashSet<u64> = HashSet::new();
            let mut completed_stops: HashSet<u64> = HashSet::new();
            let mut next_id = 1u64;
            let mut draining = false;
            let mut shutting_down = false;

            loop {
                loop {
                    match rx.try_recv() {
                        Ok(LoopCommand::Submit(request, reply)) => {
                            let cur_state =
                                EngineState::from_u8(mock_state.load(Ordering::Acquire));
                            if draining || shutting_down || cur_state != EngineState::Ready {
                                let unavailable = if cur_state == EngineState::Ready {
                                    EngineState::Draining
                                } else {
                                    cur_state
                                };
                                reply.send(Err(SubmitError::Unavailable(unavailable)));
                                continue;
                            }
                            if waiting.len() >= max_waiting {
                                metrics.rejected_overloaded.fetch_add(1, Ordering::Relaxed);
                                reply.send(Err(SubmitError::Overloaded));
                                continue;
                            }
                            let id = next_id;
                            next_id += 1;
                            let prompt_len = request.prompt_tokens.len();
                            reply.send(Ok(id));
                            waiting.push_back((
                                id,
                                request.sink,
                                request.sampling,
                                request.constraint,
                            ));
                            queued_tally.add(id, false, prompt_len);
                        }
                        Ok(LoopCommand::Cancel(id)) => {
                            cancelled.insert(id);
                        }
                        Ok(LoopCommand::CompleteStop(id)) => {
                            completed_stops.insert(id);
                        }
                        Ok(LoopCommand::Drain) => {
                            draining = true;
                            metrics.transition_activity(EngineActivityState::Draining);
                        }
                        Ok(LoopCommand::HotReload {
                            manifest_path,
                            flush_prefix_cache: _,
                            reply,
                        }) => {
                            if draining || shutting_down {
                                let _ = reply.send(Err("mock engine is draining".to_owned()));
                            } else {
                                let res = std::fs::read_to_string(&manifest_path)
                                    .map_err(|err| err.to_string())
                                    .and_then(|raw| {
                                        let marker = "\"status_path\":\"";
                                        if let Some(pos) = raw.find(marker) {
                                            let tail = &raw[pos + marker.len()..];
                                            if let Some(end) = tail.find('"') {
                                                let status_path = &tail[..end];
                                                std::fs::write(
                                                    status_path,
                                                    r#"{"ok":true,"mock":true}"#,
                                                )
                                                .map_err(|err| err.to_string())?;
                                            }
                                        }
                                        Ok(())
                                    });
                                let _ = reply.send(res);
                            }
                        }
                        Ok(LoopCommand::UpdateEpReplicas {
                            active_extra_replicas: _,
                            participating_nodes: _,
                            reply,
                        }) => {
                            if draining || shutting_down {
                                let _ = reply.send(Err("mock engine is draining".to_owned()));
                            } else {
                                let _ = reply.send(Ok(()));
                            }
                        }
                        Ok(LoopCommand::Shutdown) => {
                            draining = true;
                            shutting_down = true;
                            metrics.transition_activity(EngineActivityState::Draining);
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => break,
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            draining = true;
                            shutting_down = true;
                            break;
                        }
                    }
                }

                if shutting_down {
                    for (id, ..) in &waiting {
                        cancelled.insert(*id);
                    }
                    for seq in &active {
                        cancelled.insert(seq.id);
                    }
                }

                // Reclaim cancelled / stop-completed queued or active requests.
                let mut w_idx = 0;
                while w_idx < waiting.len() {
                    let id = waiting[w_idx].0;
                    if completed_stops.contains(&id) || cancelled.contains(&id) {
                        let (_, sink, _, _) = waiting.remove(w_idx).expect("waiting entry");
                        queued_tally.discard(id);
                        let reason = if completed_stops.contains(&id) {
                            metrics.finished.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::StopToken
                        } else {
                            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::Cancelled
                        };
                        (sink)(LoopEvent::Finished {
                            request_id: id,
                            reason,
                            cached_tokens: 0,
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                    } else {
                        w_idx += 1;
                    }
                }
                let mut a_idx = 0;
                while a_idx < active.len() {
                    let id = active[a_idx].id;
                    if completed_stops.contains(&id) || cancelled.contains(&id) {
                        let seq = active.swap_remove(a_idx);
                        let reason = if completed_stops.contains(&id) {
                            metrics.finished.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::StopToken
                        } else {
                            metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            LoopFinishReason::Cancelled
                        };
                        (seq.sink)(LoopEvent::Finished {
                            request_id: id,
                            reason,
                            cached_tokens: script.cached_tokens,
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                    } else {
                        a_idx += 1;
                    }
                }
                cancelled.clear();
                completed_stops.clear();

                while active.len() < max_seqs {
                    let Some((id, sink, sampling, constraint)) = waiting.pop_front() else {
                        break;
                    };
                    queued_tally.discard(id);
                    active.push(MockSeq {
                        id,
                        sink,
                        cursor: 0,
                        last_emit: Instant::now()
                            .checked_sub(script.per_token_delay)
                            .unwrap_or_else(Instant::now),
                        sampling,
                        constraint,
                    });
                }

                metrics
                    .waiting
                    .store(waiting.len() as u64, Ordering::Relaxed);
                metrics
                    .running
                    .store(active.len() as u64, Ordering::Relaxed);
                metrics.update_queued_workload(queued_tally.summary());
                metrics.transition_activity(if draining {
                    EngineActivityState::Draining
                } else if active.is_empty() && waiting.is_empty() {
                    EngineActivityState::Idle
                } else {
                    EngineActivityState::Executing
                });

                if shutting_down && waiting.is_empty() && active.is_empty() {
                    break;
                }

                let now = Instant::now();
                let mut progressed = false;
                let mut idx = 0;
                while idx < active.len() {
                    if now.duration_since(active[idx].last_emit) < script.per_token_delay {
                        idx += 1;
                        continue;
                    }
                    progressed = true;
                    metrics.record_step_completed_now();
                    let step_idx = active[idx].cursor;
                    if script.fail_after == Some(step_idx) {
                        let seq = active.swap_remove(idx);
                        mock_state.store(EngineState::Faulted as u8, Ordering::Release);
                        (seq.sink)(LoopEvent::Failed {
                            request_id: seq.id,
                            message: "mock worker failure".to_owned(),
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                        metrics.failed.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    if let Some(&scripted_token) = script.tokens.get(step_idx) {
                        let token = if let Some(constraint) = active[idx].constraint.as_mut() {
                            let mut mask = vec![0u32; LOGIT_MASK_WORDS];
                            let chosen = if constraint.fill_allowed_mask(&mut mask) {
                                let t_idx = scripted_token as usize;
                                let allowed = (t_idx >> 5) < mask.len()
                                    && (mask[t_idx >> 5] & (1u32 << (t_idx & 31))) != 0;
                                if allowed {
                                    scripted_token
                                } else {
                                    mask.iter()
                                        .enumerate()
                                        .find_map(|(w, &bits)| {
                                            (bits != 0).then(|| {
                                                ((w << 5) + bits.trailing_zeros() as usize) as u32
                                            })
                                        })
                                        .unwrap_or(scripted_token)
                                }
                            } else {
                                scripted_token
                            };
                            constraint.advance(chosen);
                            chosen
                        } else {
                            scripted_token
                        };
                        active[idx].cursor += 1;
                        active[idx].last_emit = now;
                        if step_idx == 0 {
                            metrics.observe_ttft_us(1_000);
                        } else {
                            metrics.observe_tpot_us(script.per_token_delay.as_micros() as u64);
                        }
                        let logprob = if active[idx].sampling.logprobs {
                            let mut top_logprobs = Vec::new();
                            if active[idx].sampling.top_logprobs >= 1 {
                                top_logprobs.push(StepTopLogprob {
                                    token,
                                    logprob: -0.25,
                                });
                                if active[idx].sampling.top_logprobs >= 2 {
                                    top_logprobs.push(StepTopLogprob {
                                        token: token + 1,
                                        logprob: -1.5,
                                    });
                                }
                            }
                            Some(StepLogprob {
                                token,
                                logprob: -0.25,
                                top_logprobs,
                            })
                        } else {
                            None
                        };
                        (active[idx].sink)(LoopEvent::Token {
                            request_id: active[idx].id,
                            token,
                            logprob,
                            cached_tokens: script.cached_tokens,
                        });
                    }
                    if active[idx].cursor >= script.tokens.len() {
                        let seq = active.swap_remove(idx);
                        (seq.sink)(LoopEvent::Finished {
                            request_id: seq.id,
                            reason: script.finish,
                            cached_tokens: script.cached_tokens,
                        });
                        mock_pending.fetch_sub(1, Ordering::Relaxed);
                        match script.finish {
                            LoopFinishReason::Cancelled => {
                                metrics.cancelled.fetch_add(1, Ordering::Relaxed);
                            }
                            LoopFinishReason::Failed => {
                                metrics.failed.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {
                                metrics.finished.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    } else {
                        idx += 1;
                    }
                }

                metrics
                    .waiting
                    .store(waiting.len() as u64, Ordering::Relaxed);
                metrics
                    .running
                    .store(active.len() as u64, Ordering::Relaxed);
                metrics.update_queued_workload(queued_tally.summary());

                if !progressed {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            metrics.waiting.store(0, Ordering::Relaxed);
            metrics.running.store(0, Ordering::Relaxed);
            metrics.update_queued_workload(QueuedWorkload::default());
        })
        .expect("spawn mock loop");
    if let Ok(mut guard) = handle.thread.lock() {
        *guard = Some(thread);
    }
    handle
}
