// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! `xengine serve` / `xe-server serve`: OpenAI-compatible HTTP/SSE front end for the
//! persistent online `ServeLoop` (Slices Z3 + Z4 of the Nebula integration plan).
//!
//! Contract source: `nebula/docs/dev/xengine.md` (four-state probes, `429` vs `503`,
//! request-id propagation, `/metrics` field names & histograms, SSE `[DONE]` uniqueness).

use std::collections::BTreeMap;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot, watch};
use xe_scheduler::{
    DEFAULT_BRANCH_TTL_MS, DEFAULT_HEARTBEAT_TIMEOUT, EngineConfig, EngineState, KvRetentionOp,
    KvRetentionTable, LoopEvent, LoopFinishReason, OnlineConfig, OnlineMetrics, SamplingParams,
    ServeLoopHandle, ServingEngine, SharedKvRetentionTable, SpeculativeConfig, SpeculativeMethod,
    StagedMmItemSpec, StagedMmManifestSpec, SubmitError, SubmitRequest, TPOT_BUCKET_BOUNDS_SECS,
    TTFT_BUCKET_BOUNDS_SECS, TokenConstraint, WorkerLaunchConfig, now_unix_ms,
    parse_external_hash_hex, request_kv_page_demand, spawn_serve_loop_with_state, splitmix64,
    stage_multimodal_payload,
};
use xe_tokenizer::{
    ChatMessage, ChatTemplateFormat, ChatTemplateOptions, FinishReason as TokenizerFinishReason,
    MediaModality, Qwen4ToolChoiceConstraint, Qwen4ToolError, ReasoningPiece, ReasoningSplitter,
    ResolvedToolChoice, StreamDecoder, StreamToolEvent, StructuredOutputConstraint, ThinkingMode,
    Tokenizer, TokenizerError, ToolCallStreamParser, ToolChoice, ToolDefinition,
    VisionArchitecture, normalize_qwen4_thinking, parse_response_format,
    parse_tool_calls_with_tools, split_reasoning_content_for_format, validate_tools_and_choice,
};
use xe_wire::{MAX_DECODE_GRAPH_SEQS, ShmGeometry};

const DEFAULT_MAX_TOKENS: usize = 256;
const MAX_STOP_SEQUENCES: usize = 4;
const MAX_STOP_BYTES: usize = 256;
const SSE_CHANNEL_CAPACITY: usize = 256;
const MAX_HTTP_WORKERS: usize = 8;
static LONG_CHAT_SLOTS: tokio::sync::Semaphore =
    tokio::sync::Semaphore::const_new(MAX_HTTP_WORKERS);
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;

mod auth;
pub(crate) mod cli;
mod kv_events;
mod metrics;
mod version;

use self::auth::{authorize_bearer, authorize_ops_request};
use self::cli::is_deepseek_v41_dir;
pub use self::cli::{SERVE_USAGE, SecretToken, ServeArgs};
use self::kv_events::KvEventPublisher;
use self::metrics::render_metrics;
use self::version::RuntimeIdentity;

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplicaPdRole {
    Mixed,
    Prefill,
    Decode,
}

impl ReplicaPdRole {
    fn as_str(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "mixed" | "both" => Some(Self::Mixed),
            "prefill" | "p" => Some(Self::Prefill),
            "decode" | "d" => Some(Self::Decode),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PdRoleState {
    role: ReplicaPdRole,
    epoch: u64,
    draining_decode: bool,
    drain_timeout_secs: u64,
    ep_node_scoped: bool,
    configured_ep_extra_replicas: u32,
    ep_active_extra_replicas: u32,
    worker_lut_synced: bool,
    updated_at_ms: u64,
}

impl PdRoleState {
    fn with_ep_config(ep_placement_scope: &str, configured_ep_extra_replicas: u32) -> Self {
        let ep_node_scoped = ep_placement_scope.eq_ignore_ascii_case("node");
        Self {
            ep_node_scoped,
            configured_ep_extra_replicas,
            ep_active_extra_replicas: configured_ep_extra_replicas,
            worker_lut_synced: ep_node_scoped,
            ..Self::default()
        }
    }
}

impl Default for PdRoleState {
    fn default() -> Self {
        Self {
            role: ReplicaPdRole::Mixed,
            epoch: 0,
            draining_decode: false,
            drain_timeout_secs: 30,
            ep_node_scoped: false,
            configured_ep_extra_replicas: 0,
            ep_active_extra_replicas: 0,
            worker_lut_synced: false,
            updated_at_ms: 0,
        }
    }
}

struct AppState {
    phase: Arc<AtomicU8>,
    handle: Mutex<Option<ServeLoopHandle>>,
    shutdown_requested: Arc<AtomicBool>,
    api_key: Option<SecretToken>,
    enable_hot_reload: bool,
    allow_remote_metrics: bool,
    tokenizer: Tokenizer,
    served_model_name: String,
    tokenizer_mode: String,
    enable_prefix_caching: bool,
    speculative_enabled: bool,
    max_model_len: usize,
    page_block_tokens: usize,
    max_pages_per_seq: usize,
    num_kv_pages: AtomicUsize,
    created_at: u64,
    started: Instant,
    request_counter: AtomicU64,
    kv_events_dropped: Arc<AtomicU64>,
    retention: SharedKvRetentionTable,
    pd_role: Mutex<PdRoleState>,
    identity: RuntimeIdentity,
}

impl AppState {
    fn phase(&self) -> EngineState {
        EngineState::from_u8(self.phase.load(Ordering::Acquire))
    }

    fn set_phase(&self, state: EngineState) {
        self.phase.store(state as u8, Ordering::Release);
    }

    fn handle(&self) -> Option<ServeLoopHandle> {
        self.handle
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn metrics(&self) -> Option<Arc<OnlineMetrics>> {
        self.handle().map(|handle| handle.metrics())
    }

    fn pd_role_snapshot(&self) -> PdRoleState {
        *self
            .pd_role
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn render_fingerprint(&self) -> String {
        self.tokenizer
            .render_fingerprint(&self.tokenizer_mode, Some(self.max_model_len))
            .render_fingerprint
    }

    fn template_format(&self) -> ChatTemplateFormat {
        match self.tokenizer_mode.as_str() {
            "deepseek_v41" => ChatTemplateFormat::DeepSeekV41,
            "chatml" => ChatTemplateFormat::ChatMl,
            "qwen4" => ChatTemplateFormat::Qwen4,
            "hy_v4_flash" | "hy4_flash" => ChatTemplateFormat::HyV4Flash,
            _ => self.tokenizer.default_template_format(),
        }
    }
}

fn error_body(kind: &str, code: &str, message: &str) -> Value {
    json!({"error": {"message": message, "type": kind, "code": code}})
}

fn error_response(status: StatusCode, kind: &str, code: &str, message: &str) -> Response {
    (status, Json(error_body(kind, code, message))).into_response()
}

fn with_request_id(mut response: Response, request_id: &str) -> Response {
    let val = HeaderValue::from_str(request_id).unwrap_or_else(|_| HeaderValue::from_static("req"));
    response.headers_mut().insert("x-request-id", val);
    response
}

fn with_identity_headers(mut response: Response, identity: &RuntimeIdentity) -> Response {
    identity.apply_headers(response.headers_mut());
    response
}

fn unavailable_code(state: EngineState) -> &'static str {
    match state {
        EngineState::Starting | EngineState::Ready => "engine_starting",
        EngineState::Draining => "engine_draining",
        EngineState::Faulted => "engine_faulted",
    }
}

fn lifecycle_error(state: &AppState) -> Option<Response> {
    let phase = state.phase();
    if phase == EngineState::Ready {
        return None;
    }
    Some(error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "server_error",
        unavailable_code(phase),
        "xengine replica is not ready to serve requests",
    ))
}

// ---------------------------------------------------------------------------
// Authentication, access control & routers
// ---------------------------------------------------------------------------
#[cfg(test)]
fn router(state: Arc<AppState>) -> Router {
    router_with_ops(state, true)
}

fn router_with_ops(state: Arc<AppState>, include_ops: bool) -> Router {
    let base = Router::new()
        .route("/livez", get(livez))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/ready", get(ready))
        .route("/version", get(version))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions));
    if include_ops {
        base.route("/metrics", get(metrics))
            .route("/admin/drain", post(admin_drain))
            .route("/admin/hot-reload", post(admin_hot_reload))
            .route("/admin/kv/retention", post(admin_kv_retention))
            .route(
                "/admin/pd-role",
                get(admin_pd_role_get).post(admin_pd_role_set),
            )
            .route("/admin/workload", get(admin_workload))
            .route("/admin/step-stats", get(admin_step_stats))
            .with_state(state)
    } else {
        base.with_state(state)
    }
}

fn admin_loopback_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/livez", get(livez))
        .route("/health", get(health))
        .route("/health_generate", get(health_generate))
        .route("/ready", get(ready))
        .route("/version", get(version))
        .route("/metrics", get(metrics))
        .route("/admin/drain", post(admin_drain))
        .route("/admin/hot-reload", post(admin_hot_reload))
        .route("/admin/kv/retention", post(admin_kv_retention))
        .route(
            "/admin/pd-role",
            get(admin_pd_role_get).post(admin_pd_role_set),
        )
        .route("/admin/workload", get(admin_workload))
        .route("/admin/step-stats", get(admin_step_stats))
        .with_state(state)
}

fn publish_launched_handle(state: &AppState, handle: ServeLoopHandle) {
    let mut guard = state
        .handle
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(handle.clone());
    if let Err(cur) = state.phase.compare_exchange(
        EngineState::Starting as u8,
        EngineState::Ready as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) && EngineState::from_u8(cur) == EngineState::Draining
    {
        handle.drain();
    }
}

fn request_drain(state: &AppState) {
    let guard = state
        .handle
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if state.phase() != EngineState::Faulted {
        state.set_phase(EngineState::Draining);
    }
    if let Some(handle) = guard.as_ref() {
        handle.drain();
    }
}

async fn livez() -> StatusCode {
    StatusCode::OK
}

fn with_render_fingerprint_header(mut response: Response, fingerprint: &str) -> Response {
    if let Ok(val) = HeaderValue::from_str(fingerprint) {
        response
            .headers_mut()
            .insert("x-xengine-render-fingerprint", val);
    }
    response
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    let response = match state.phase() {
        EngineState::Ready => (StatusCode::OK, Json(json!({"status": "ok"}))).into_response(),
        // Draining MUST keep `/health == 200` once launched so Nebula continues scraping `/metrics`
        // until `pending_requests == 0` (`nebula/docs/dev/xengine.md` §3). If drained before engine
        // warmup completed (`handle == None`), stay `503 starting` until launch finishes.
        EngineState::Draining if state.handle().is_some() => {
            (StatusCode::OK, Json(json!({"status": "draining"}))).into_response()
        }
        EngineState::Starting | EngineState::Draining => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "starting"})),
        )
            .into_response(),
        EngineState::Faulted => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "faulted"})),
        )
            .into_response(),
    };
    with_render_fingerprint_header(response, &state.render_fingerprint())
}

/// Active end-to-end generation health probe (`GET /health_generate`): submits a minimal
/// 1-token greedy probe through the serving loop and returns 200 only once the engine
/// completes it cleanly, or 503 when starting/draining/faulted/overloaded/timed out.
async fn health_generate(State(state): State<Arc<AppState>>) -> Response {
    let fp = state.render_fingerprint();
    let phase = state.phase();
    if phase != EngineState::Ready {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": unavailable_code(phase),
                "render_fingerprint": fp,
            })),
        )
            .into_response();
    }
    let Some(handle) = state.handle() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "engine_starting",
                "render_fingerprint": fp,
            })),
        )
            .into_response();
    };
    let probe_token = state
        .tokenizer
        .encode("hi")
        .ok()
        .and_then(|ids| ids.into_iter().next())
        .map(|id| id as i32)
        .unwrap_or(1);
    let (tx, mut rx) = mpsc::unbounded_channel::<LoopEvent>();
    let sink: xe_scheduler::EventSink = Arc::new(move |event: LoopEvent| {
        let _ = tx.send(event);
    });
    let (_req_id, mut guard) = match submit_request_async(
        &handle,
        SubmitRequest {
            prompt_tokens: vec![probe_token],
            cache_key_tokens: None,
            multimodal: None,
            max_new_tokens: 1,
            sampling: SamplingParams::default(),
            constraint: None,
            kv_pull_hint_tokens: 0,
            sink,
        },
    )
    .await
    {
        Ok(pair) => pair,
        Err(SubmitError::Overloaded) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "engine_overloaded",
                    "render_fingerprint": fp,
                })),
            )
                .into_response();
        }
        Err(SubmitError::InvalidDemand(msg)) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "probe_invalid",
                    "message": msg,
                    "render_fingerprint": fp,
                })),
            )
                .into_response();
        }
        Err(SubmitError::Unavailable(st)) => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": unavailable_code(st),
                    "render_fingerprint": fp,
                })),
            )
                .into_response();
        }
    };

    let probe_timeout = Duration::from_secs(10);
    let wait_result = tokio::time::timeout(probe_timeout, async {
        let mut generated_tokens = 0usize;
        while let Some(event) = rx.recv().await {
            match event {
                LoopEvent::Token { .. } => {
                    generated_tokens += 1;
                }
                LoopEvent::Finished { reason, .. } => {
                    return Ok((generated_tokens, reason));
                }
                LoopEvent::Failed { message, .. } => {
                    return Err(message);
                }
            }
        }
        Err("serve loop closed channel before probe completed".to_owned())
    })
    .await;

    match wait_result {
        Ok(Ok((generated_tokens, LoopFinishReason::Length | LoopFinishReason::StopToken))) => {
            guard.disarm();
            (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "generated_tokens": generated_tokens,
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
        Ok(Ok((_, reason))) => {
            guard.disarm();
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": finish_reason_text(reason),
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
        Ok(Err(message)) => {
            guard.disarm();
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "engine_faulted",
                    "message": message,
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
        Err(_) => {
            // `CancelGuard` cancels the timed-out probe on drop so no slot leaks.
            (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(json!({
                    "status": "probe_timeout",
                    "render_fingerprint": fp,
                })),
            )
                .into_response()
        }
    }
}

async fn ready(State(state): State<Arc<AppState>>) -> Response {
    match state.phase() {
        EngineState::Ready => (StatusCode::OK, Json(json!({"status": "ready"}))).into_response(),
        EngineState::Draining => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "draining"})),
        )
            .into_response(),
        EngineState::Starting => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "starting"})),
        )
            .into_response(),
        EngineState::Faulted => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status": "faulted"})),
        )
            .into_response(),
    }
}

async fn version(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(response) = authorize_bearer(&headers, &state) {
        return response;
    }
    let fp = state.render_fingerprint();
    let mut body = state.identity.json_body();
    if let Some(obj) = body.as_object_mut() {
        obj.insert("render_fingerprint".to_owned(), Value::String(fp.clone()));
    }
    let response = (StatusCode::OK, Json(body)).into_response();
    let response = with_identity_headers(response, &state.identity);
    with_render_fingerprint_header(response, &fp)
}

async fn list_models(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(response) = authorize_bearer(&headers, &state) {
        return response;
    }
    if let Some(response) = lifecycle_error(&state) {
        return response;
    }
    (
        StatusCode::OK,
        Json(json!({
            "object": "list",
            "data": [{
                "id": state.served_model_name,
                "object": "model",
                "created": state.created_at,
                "owned_by": "xengine",
                "max_model_len": state.max_model_len,
                "render_fingerprint": state.render_fingerprint(),
            }]
        })),
    )
        .into_response()
}

async fn admin_drain(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    request_drain(&state);
    (StatusCode::OK, Json(json!({"status": "draining"}))).into_response()
}

struct StagedHotReloadFiles {
    manifest_path: PathBuf,
    status_path: PathBuf,
}

impl Drop for StagedHotReloadFiles {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.manifest_path);
        let _ = std::fs::remove_file(&self.status_path);
    }
}

fn hot_reload_staging_dir() -> PathBuf {
    let shm = Path::new("/dev/shm");
    if shm.is_dir() {
        shm.to_path_buf()
    } else {
        std::env::temp_dir()
    }
}

async fn admin_hot_reload(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    if !state.enable_hot_reload {
        return error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            "hot_reload_disabled",
            "POST /admin/hot-reload requires --enable-hot-reload (or XENGINE_ENABLE_HOT_RELOAD=1)",
        );
    }
    if let Some(resp) = lifecycle_error(&state) {
        return resp;
    }
    let Some(handle) = state.handle() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine_starting",
            "xengine replica is not ready for hot reload",
        );
    };
    let body = match axum::body::to_bytes(req.into_body(), 4 * 1024 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read hot-reload body: {err}"),
            );
        }
    };
    let mut payload: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid hot-reload JSON: {err}"),
            );
        }
    };
    let Some(obj) = payload.as_object_mut() else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_json",
            "hot-reload request body must be a JSON object",
        );
    };
    let action = obj
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("ping")
        .trim()
        .to_ascii_lowercase();
    if !matches!(
        action.as_str(),
        "ping" | "apply" | "stats" | "disable_counters" | "rollback"
    ) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_action",
            &format!(
                "unsupported hot-reload action {action:?} (expected ping, apply, stats, disable_counters, or rollback)"
            ),
        );
    }
    let flush_prefix_cache = obj
        .get("flush_prefix_cache")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let seq = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = hot_reload_staging_dir();
    let staged = StagedHotReloadFiles {
        manifest_path: dir.join(format!("xengine_reload_{pid}_{seq}.json")),
        status_path: dir.join(format!("xengine_reload_status_{pid}_{seq}.json")),
    };
    let manifest_str = staged.manifest_path.to_string_lossy().into_owned();
    let status_str = staged.status_path.to_string_lossy().into_owned();
    obj.insert("status_path".to_owned(), Value::String(status_str));

    let serialized = match serde_json::to_vec(&payload) {
        Ok(bytes) => bytes,
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "serialize_failed",
                &format!("failed to serialize hot-reload manifest: {err}"),
            );
        }
    };
    if let Err(err) = std::fs::write(&staged.manifest_path, &serialized) {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "stage_failed",
            &format!("failed to stage hot-reload manifest: {err}"),
        );
    }

    let reload_result =
        tokio::task::spawn_blocking(move || handle.hot_reload(manifest_str, flush_prefix_cache))
            .await;
    match reload_result {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "hot_reload_failed",
                &err,
            );
        }
        Err(err) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "hot_reload_join_failed",
                &format!("hot-reload task failed: {err}"),
            );
        }
    }

    match std::fs::read_to_string(&staged.status_path) {
        Ok(raw) => match serde_json::from_str::<Value>(&raw) {
            Ok(status_json) => {
                let ok = status_json
                    .get("ok")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let code = if ok {
                    StatusCode::OK
                } else if status_json
                    .get("dirty")
                    .and_then(Value::as_bool)
                    .unwrap_or(false)
                {
                    StatusCode::INTERNAL_SERVER_ERROR
                } else {
                    StatusCode::UNPROCESSABLE_ENTITY
                };
                (code, Json(status_json)).into_response()
            }
            Err(err) => error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "invalid_status_json",
                &format!("worker wrote invalid hot-reload status JSON: {err}"),
            ),
        },
        Err(err) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "missing_status",
            &format!("worker did not produce hot-reload status file: {err}"),
        ),
    }
}

#[derive(Debug, Deserialize)]
struct KvRetentionRequest {
    op: String,
    #[serde(default)]
    branch_id: Option<String>,
    #[serde(default)]
    block_hashes: Vec<String>,
    #[serde(default)]
    ttl_ms: Option<u64>,
}

async fn admin_kv_retention(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let body = match axum::body::to_bytes(req.into_body(), 1024 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read retention body: {err}"),
            );
        }
    };
    let parsed: KvRetentionRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid retention JSON: {err}"),
            );
        }
    };
    let mut hashes = Vec::with_capacity(parsed.block_hashes.len());
    for raw in &parsed.block_hashes {
        let Some(h) = parse_external_hash_hex(raw) else {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_block_hash",
                &format!("invalid external block hash: {raw:?} (expected 16- or 64-char hex)"),
            );
        };
        hashes.push(h);
    }
    let op = match parsed.op.trim().to_ascii_lowercase().as_str() {
        "pin_root" | "pinroot" => KvRetentionOp::PinRoot {
            block_hashes: hashes,
        },
        "unpin_root" | "unpinroot" => KvRetentionOp::UnpinRoot {
            block_hashes: hashes,
        },
        "branch_acquire" | "branchacquire" => {
            let Some(branch_id) = parsed
                .branch_id
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
            else {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "missing_branch_id",
                    "branch_acquire requires non-empty branch_id",
                );
            };
            KvRetentionOp::BranchAcquire {
                branch_id,
                block_hashes: hashes,
                ttl_ms: parsed.ttl_ms.unwrap_or(DEFAULT_BRANCH_TTL_MS),
            }
        }
        "branch_release" | "branchrelease" => {
            let Some(branch_id) = parsed
                .branch_id
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
            else {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "missing_branch_id",
                    "branch_release requires non-empty branch_id",
                );
            };
            KvRetentionOp::BranchRelease {
                branch_id,
                block_hashes: hashes,
            }
        }
        other => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_op",
                &format!(
                    "unsupported retention op {other:?} (expected pin_root, unpin_root, branch_acquire, or branch_release)"
                ),
            );
        }
    };
    let summary = {
        let mut rt = state
            .retention
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        rt.apply(op, now_unix_ms())
    };
    (
        StatusCode::OK,
        Json(json!({
            "affected_hashes": summary.affected_hashes,
            "active_branches": summary.active_branches,
            "tracked_hashes": summary.tracked_hashes,
            "pinned_roots": summary.pinned_roots,
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct PdRoleUpdateRequest {
    role: String,
    epoch: u64,
    #[serde(default)]
    drain_timeout_secs: Option<u64>,
    #[serde(default)]
    finish_drain: bool,
    #[serde(default)]
    ep_active_extra_replicas: Option<u32>,
    #[serde(default)]
    participating_nodes: Option<u32>,
}

fn pd_role_json(s: PdRoleState) -> Value {
    json!({
        "role": s.role.as_str(),
        "epoch": s.epoch,
        "draining_decode": s.draining_decode,
        "drain_timeout_secs": s.drain_timeout_secs,
        "ep_active_extra_replicas": s.ep_active_extra_replicas,
        "worker_lut_synced": s.worker_lut_synced,
        "updated_at_ms": s.updated_at_ms,
        "weight_migration_bytes": 0,
    })
}

async fn admin_pd_role_get(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    (StatusCode::OK, Json(pd_role_json(state.pd_role_snapshot()))).into_response()
}

async fn admin_pd_role_set(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let body = match axum::body::to_bytes(req.into_body(), 64 * 1024).await {
        Ok(b) => b,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_body",
                &format!("failed to read pd-role body: {err}"),
            );
        }
    };
    let parsed: PdRoleUpdateRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_json",
                &format!("invalid pd-role JSON: {err}"),
            );
        }
    };
    let Some(target_role) = ReplicaPdRole::parse(&parsed.role) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_role",
            &format!(
                "unsupported pd role {:?} (expected prefill, decode, or mixed)",
                parsed.role
            ),
        );
    };

    let (previous, mut updated, ep_changed) = {
        let mut guard = state
            .pd_role
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = *guard;
        let is_stale = parsed.epoch < guard.epoch
            || (parsed.epoch == guard.epoch && target_role != guard.role);
        if is_stale {
            return error_response(
                StatusCode::CONFLICT,
                "invalid_request_error",
                "stale_pd_epoch",
                &format!(
                    "stale pd role epoch {} (current epoch is {}, role={})",
                    parsed.epoch,
                    guard.epoch,
                    guard.role.as_str()
                ),
            );
        }
        let d_to_p = matches!(guard.role, ReplicaPdRole::Decode | ReplicaPdRole::Mixed)
            && target_role == ReplicaPdRole::Prefill
            && !parsed.finish_drain;
        guard.role = target_role;
        guard.epoch = parsed.epoch;
        if let Some(timeout) = parsed.drain_timeout_secs {
            guard.drain_timeout_secs = timeout;
        }
        guard.draining_decode = if parsed.finish_drain {
            false
        } else if d_to_p {
            true
        } else if target_role != ReplicaPdRole::Prefill {
            false
        } else {
            guard.draining_decode
        };
        guard.ep_active_extra_replicas = match parsed.ep_active_extra_replicas {
            Some(explicit) => explicit,
            None if target_role == ReplicaPdRole::Prefill => 0,
            None => guard.configured_ep_extra_replicas,
        };
        let ep_changed = guard.ep_active_extra_replicas != previous.ep_active_extra_replicas
            || parsed.participating_nodes.is_some();
        guard.updated_at_ms = now_unix_ms();
        (previous, *guard, ep_changed)
    };

    if updated.ep_node_scoped && ep_changed {
        if let Some(handle) = state.handle() {
            let target_extra = updated.ep_active_extra_replicas;
            let participating_nodes = parsed.participating_nodes.unwrap_or(1).max(1);
            let sync_res = tokio::task::spawn_blocking(move || {
                handle.update_ep_active_extra_replicas(target_extra, participating_nodes)
            })
            .await
            .unwrap_or_else(|err| Err(format!("EP LUT update task failed: {err}")));
            match sync_res {
                Ok(()) => {
                    let mut guard = state
                        .pd_role
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.worker_lut_synced = true;
                    updated = *guard;
                }
                Err(err) => {
                    let mut guard = state
                        .pd_role
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    *guard = previous;
                    return error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "ep_lut_sync_failed",
                        &format!("failed to hot-switch worker EP dispatch LUT: {err}"),
                    );
                }
            }
        } else {
            let mut guard = state
                .pd_role
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.worker_lut_synced = false;
            updated = *guard;
        }
    }

    (StatusCode::OK, Json(pd_role_json(updated))).into_response()
}

async fn admin_workload(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, false) {
        return response;
    }
    let Some(metrics) = state.metrics().filter(|m| m.trace_interval() > 0) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    Json(workload_snapshot(
        &state.identity,
        metrics.trace_interval(),
        &metrics.recent_shapes(),
    ))
    .into_response()
}

fn workload_snapshot(
    identity: &RuntimeIdentity,
    every: u64,
    rows: &[xe_scheduler::RequestShape],
) -> Value {
    let samples: Vec<_> = rows
        .iter()
        .map(|s| {
            json!({
                "sequence": s.sequence, "ts_ms": s.ts_ms,
                "cached_len": s.cached_len, "uncached_len": s.uncached_len,
                "output_len": s.output_len, "concurrency": s.concurrency,
                "ttft_us": s.ttft_us, "decode_us": s.decode_us,
            })
        })
        .collect();
    json!({
        "schema": "xengine.workload.v1", "commit": identity.commit_sha(),
        "instance": identity.instance_id(), "every": every,
        "samples": samples,
    })
}

async fn admin_step_stats(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let Some(metrics) = state.metrics() else {
        return (
            StatusCode::OK,
            Json(json!({
                "prefill_steps": 0,
                "decode_steps": 0,
                "samples": [],
            })),
        )
            .into_response();
    };
    let samples: Vec<Value> = metrics
        .recent_step_samples()
        .into_iter()
        .map(|s| {
            json!({
                "ts_ms": s.ts_ms,
                "is_decode": s.is_decode,
                "batch_size": s.batch_size,
                "uncached_tokens": s.uncached_tokens,
                "cached_tokens": s.cached_tokens,
                "restored_tokens": s.restored_tokens,
                "step_ms": s.step_ms,
            })
        })
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "prefill_steps": metrics.step_prefill_count.load(Ordering::Relaxed),
            "decode_steps": metrics.step_decode_count.load(Ordering::Relaxed),
            "mixed_steps": metrics.step_mixed_count.load(Ordering::Relaxed),
            "first_token_splits_total": metrics.first_token_splits.load(Ordering::Relaxed),
            "first_schedule_wait_us_total": metrics.first_schedule_wait_us.load(Ordering::Relaxed),
            "schedule_to_first_token_us_total": metrics.schedule_to_first_token_us.load(Ordering::Relaxed),
            "spec_mixed_staged_total": metrics.spec_mixed_staged.load(Ordering::Relaxed),
            "spec_mixed_decode_fallback_total": metrics.spec_mixed_decode_fallback.load(Ordering::Relaxed),
            "prefill_uncached_tokens_total": metrics.step_prefill_uncached_tokens.load(Ordering::Relaxed),
            "prefill_cached_tokens_total": metrics.step_prefill_cached_tokens.load(Ordering::Relaxed),
            "prefill_restored_tokens_total": metrics.step_prefill_restored_tokens.load(Ordering::Relaxed),
            "decode_tokens_total": metrics.step_decode_tokens.load(Ordering::Relaxed),
            "decode_kv_tokens_total": metrics.step_decode_kv_tokens.load(Ordering::Relaxed),
            "step_duration_ms_total": metrics.step_duration_micros.load(Ordering::Relaxed) as f64 / 1000.0,
            "prefill_only_us_total": metrics.prefill_only_micros.load(Ordering::Relaxed),
            "decode_only_us_total": metrics.decode_only_micros.load(Ordering::Relaxed),
            "mixed_step_us_total": metrics.mixed_step_micros.load(Ordering::Relaxed),
            "samples": samples,
        })),
    )
        .into_response()
}

async fn metrics(State(state): State<Arc<AppState>>, req: Request<Body>) -> Response {
    if let Some(response) = authorize_ops_request(&req, &state, state.allow_remote_metrics) {
        return response;
    }
    let text = render_metrics(&state);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        text,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Chat completions
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    deepseek_tool_suffix: bool,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<Value>,
    #[serde(default)]
    thinking_mode: Option<String>,
    #[serde(default)]
    drop_thinking: Option<bool>,
    #[serde(default)]
    preserve_thinking: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    tool_choice: Option<ToolChoice>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<u32>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    reasoning_effort: Option<Value>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    user: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}

fn extract_request_id(headers: &HeaderMap, state: &AppState) -> String {
    for header_name in ["x-nebula-request-id", "x-request-id"] {
        if let Some(value) = headers.get(header_name)
            && let Ok(text) = value.to_str()
            && !text.trim().is_empty()
        {
            return text.trim().to_owned();
        }
    }
    let counter = state.request_counter.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    format!("chatcmpl-{nanos:x}-{counter:x}")
}

fn extract_traceparent(headers: &HeaderMap) -> Option<&str> {
    headers
        .get("traceparent")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Parse `x-nebula-kv-pull-hint` header (`"4096"` or `"tokens=4096;source=shared_l2"`).
fn extract_kv_pull_hint_tokens(headers: &HeaderMap) -> usize {
    let Some(raw) = headers
        .get("x-nebula-kv-pull-hint")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return 0;
    };
    if let Ok(val) = raw.parse::<usize>() {
        return val;
    }
    for part in raw.split([';', ',']) {
        let trimmed = part.trim();
        if let Some(rest) = trimmed.strip_prefix("tokens=")
            && let Ok(val) = rest.trim().parse::<usize>()
        {
            return val;
        }
    }
    0
}

struct StructuredTokenConstraint(StructuredOutputConstraint);

impl TokenConstraint for StructuredTokenConstraint {
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        self.0.fill_allowed_mask(bitmask)
    }

    fn advance(&mut self, token_id: u32) {
        self.0.advance_token(token_id);
    }
}

struct Qwen4ToolTokenConstraint(Qwen4ToolChoiceConstraint);

impl TokenConstraint for Qwen4ToolTokenConstraint {
    fn fill_allowed_mask(&self, bitmask: &mut [u32]) -> bool {
        self.0.fill_allowed_mask(bitmask)
    }

    fn advance(&mut self, token_id: u32) {
        self.0.advance_token(token_id);
    }
}

/// OpenAI Chat Completions parameters that materially alter generation or output
/// semantics and are not implemented by this engine. Any other unrecognized
/// top-level JSON field (such as gateway/router passthrough metadata like
/// `provider_id`, `metadata`, `store`, or `service_tier`) is ignored for
/// forward compatibility with OpenAI-compatible gateways and SDKs.
const UNSUPPORTED_SEMANTIC_PARAMS: &[&str] = &[
    "audio",
    "function_call",
    "functions",
    "logit_bias",
    "prediction",
    "web_search_options",
];

fn reject_unsupported(request: &ChatRequest) -> Option<Response> {
    if request.max_tokens == Some(0) || request.max_completion_tokens == Some(0) {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "max_tokens / max_completion_tokens must be >= 1",
        ));
    }
    if let Some(n) = request.n
        && n != 1
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("n={n} is not supported"),
        ));
    }
    if let Some(opts) = &request.stream_options
        && let Some(unknown) = opts.extra.keys().next()
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported stream_options parameter `{unknown}`"),
        ));
    }
    if let Some(kwargs) = &request.chat_template_kwargs
        && let Some(unknown) = kwargs.extra.keys().next()
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported chat_template_kwargs parameter `{unknown}`"),
        ));
    }
    if let Some((unsupported, value)) = request
        .extra
        .iter()
        .find(|(k, v)| !v.is_null() && UNSUPPORTED_SEMANTIC_PARAMS.contains(&k.as_str()))
    {
        return Some(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("unsupported parameter `{unsupported}` ({value})"),
        ));
    }
    None
}

#[expect(
    clippy::result_large_err,
    reason = "structured OpenAI HTTP error on failure path"
)]
fn resolve_sampling_params(
    request: &ChatRequest,
    state: &AppState,
) -> Result<SamplingParams, Response> {
    let gen_defaults = state.tokenizer.generation_defaults();
    let temperature = request.temperature.unwrap_or(gen_defaults.temperature);
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "temperature must be finite and within [0.0, 2.0]",
        ));
    }
    let top_p = request.top_p.unwrap_or(gen_defaults.top_p);
    let top_p_f32 = top_p as f32;
    if !top_p.is_finite() || !top_p_f32.is_finite() || top_p_f32 <= 0.0 || top_p_f32 > 1.0 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_p must be finite and within (0.0, 1.0]",
        ));
    }
    let raw_top_k = request.top_k.unwrap_or(gen_defaults.top_k);
    if raw_top_k < -1 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_k must be -1, 0 (disabled), or >= 1",
        ));
    }
    let top_k = if raw_top_k <= 0 { 0 } else { raw_top_k };
    let presence_penalty = request.presence_penalty.unwrap_or(0.0);
    if !presence_penalty.is_finite() || !(-2.0..=2.0).contains(&presence_penalty) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "presence_penalty must be finite and within [-2.0, 2.0]",
        ));
    }
    let frequency_penalty = request.frequency_penalty.unwrap_or(0.0);
    if !frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&frequency_penalty) {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "frequency_penalty must be finite and within [-2.0, 2.0]",
        ));
    }
    if let Some(rp) = request.repetition_penalty
        && (!rp.is_finite() || rp <= 0.0)
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "repetition_penalty must be finite and > 0.0",
        ));
    }
    if let Some(mp) = request.min_p
        && (!mp.is_finite() || !(0.0..=1.0).contains(&mp))
    {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "min_p must be finite and within [0.0, 1.0]",
        ));
    }
    let ignore_eos = request.ignore_eos.unwrap_or(false);
    let logprobs = request.logprobs.unwrap_or(false);
    let top_logprobs = request.top_logprobs.unwrap_or(0);
    if request.top_logprobs.is_some() && !logprobs {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_logprobs can only be specified when logprobs is true",
        ));
    }
    if top_logprobs > 5 {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            "top_logprobs must be between 0 and 5",
        ));
    }
    let temperature_f32 = temperature as f32;
    let seed = if temperature_f32 <= 0.0 {
        0
    } else if let Some(explicit) = request.seed {
        explicit as u64
    } else {
        let counter = state.request_counter.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos() as u64)
            .unwrap_or(0);
        splitmix64(
            nanos
                ^ counter.rotate_left(29)
                ^ u64::from(std::process::id()).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        )
    };
    Ok(SamplingParams {
        temperature: temperature_f32,
        top_p: top_p_f32,
        top_k,
        seed,
        presence_penalty: presence_penalty as f32,
        frequency_penalty: frequency_penalty as f32,
        ignore_eos,
        logprobs,
        top_logprobs,
    })
}

#[expect(
    clippy::result_large_err,
    reason = "structured OpenAI HTTP error on failure path"
)]
fn normalise_stops(stops: Option<StopField>) -> Result<Vec<String>, Response> {
    let Some(stop) = stops else {
        return Ok(Vec::new());
    };
    let values = stop.into_vec();
    if values.len() > MAX_STOP_SEQUENCES {
        return Err(error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_parameter",
            &format!("at most {MAX_STOP_SEQUENCES} stop strings are supported"),
        ));
    }
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        if value.is_empty() {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "stop strings must not be empty",
            ));
        }
        if value.len() > MAX_STOP_BYTES {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                &format!("stop strings must be <= {MAX_STOP_BYTES} bytes"),
            ));
        }
        out.push(value);
    }
    Ok(out)
}

fn chunk_json(
    id: &str,
    model: &str,
    created: u64,
    delta: Value,
    finish_reason: Option<&str>,
    logprobs: Option<Value>,
) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "logprobs": logprobs,
            "finish_reason": finish_reason,
        }],
    })
    .to_string()
}

fn format_logprob_item(
    tokenizer: &Tokenizer,
    token: u32,
    logprob_info: Option<&xe_scheduler::StepLogprob>,
    top_logprobs_requested: bool,
) -> Value {
    let (token_str, token_bytes) = tokenizer.decode_single_token(token);
    let chosen_logprob = logprob_info.map_or(0.0, |lp| lp.logprob);
    let top_logprobs_val = if top_logprobs_requested {
        let mut entries = Vec::new();
        if let Some(lp) = logprob_info {
            for cand in &lp.top_logprobs {
                let (cand_str, cand_bytes) = tokenizer.decode_single_token(cand.token);
                entries.push(json!({
                    "token": cand_str,
                    "logprob": cand.logprob,
                    "bytes": cand_bytes,
                }));
            }
        }
        json!(entries)
    } else {
        json!([])
    };
    json!({
        "token": token_str,
        "logprob": chosen_logprob,
        "bytes": token_bytes,
        "top_logprobs": top_logprobs_val,
    })
}

fn usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    cached_tokens: usize,
) -> Value {
    let mut usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
    });
    if let Some(rt) = reasoning_tokens {
        usage["completion_tokens_details"] = json!({
            "reasoning_tokens": rt,
        });
    }
    usage
}

fn usage_chunk_json(
    id: &str,
    model: &str,
    created: u64,
    prompt_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: Option<usize>,
    cached_tokens: usize,
) -> String {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage_json(
            prompt_tokens,
            completion_tokens,
            reasoning_tokens,
            cached_tokens,
        ),
    })
    .to_string()
}

fn finish_reason_text(reason: LoopFinishReason) -> &'static str {
    match reason {
        LoopFinishReason::Length => "length",
        LoopFinishReason::StopToken => "stop",
        LoopFinishReason::Cancelled => "cancelled",
        LoopFinishReason::Failed => "failed",
    }
}

struct StreamState {
    rx: mpsc::Receiver<LoopEvent>,
    decoder: StreamDecoder,
    guard: CancelGuard,
    handle: ServeLoopHandle,
    tokenizer: Tokenizer,
    loop_id: u64,
    req_id: String,
    model: String,
    created: u64,
    include_usage: bool,
    prompt_tokens: usize,
    enable_logprobs: bool,
    top_logprobs_requested: bool,
    buffered_logprobs: Vec<Value>,
    tool_parser: Option<ToolCallStreamParser>,
    reasoning: ReasoningSplitter,
    track_reasoning_tokens: bool,
    reasoning_tokens: usize,
    sent_role: bool,
    sent_done: bool,
}

struct CancelGuard {
    handle: Option<ServeLoopHandle>,
    request_id: u64,
    armed: bool,
}

impl CancelGuard {
    fn new(handle: ServeLoopHandle, request_id: u64) -> Self {
        Self {
            handle: Some(handle),
            request_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if self.armed
            && let Some(handle) = self.handle.take()
        {
            handle.cancel(self.request_id);
        }
    }
}

#[derive(Debug, Clone)]
struct ResolvedThinkingControls {
    mode: ThinkingMode,
    effort: Option<String>,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
}

fn parse_bool_field(val: &Value, name: &str) -> Result<bool, String> {
    val.as_bool()
        .ok_or_else(|| format!("`{name}` must be a boolean (`true` or `false`)"))
}

fn parse_effort_value(val: &Value, name: &str) -> Result<String, String> {
    match val {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) => Ok(n.to_string()),
        _ => Err(format!("`{name}` must be a string or number")),
    }
}

fn parse_top_thinking_param(val: &Value) -> Result<bool, String> {
    if let Some(flag) = val.as_bool() {
        return Ok(flag);
    }
    let Some(obj) = val.as_object() else {
        return Err(
            "`thinking` must be a boolean (`true` | `false`) or an object like `{\"type\": \"enabled\" | \"disabled\"}`".to_owned(),
        );
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("enabled") => Ok(true),
        Some("disabled") => Ok(false),
        Some(other) => Err(format!(
            "invalid `thinking.type` `{other}`: expected `enabled` or `disabled`"
        )),
        None => Err("`thinking.type` is required when `thinking` is an object".to_owned()),
    }
}

fn resolve_thinking_controls(
    request: &ChatRequest,
    format: ChatTemplateFormat,
) -> Result<ResolvedThinkingControls, String> {
    let top_thinking = match &request.thinking {
        Some(v) if !v.is_null() => Some(parse_top_thinking_param(v)?),
        _ => None,
    };
    let top_effort = match &request.reasoning_effort {
        Some(v) if !v.is_null() => Some(parse_effort_value(v, "reasoning_effort")?),
        _ => None,
    };
    let (kw_enable, kw_mode, kw_preserve, kw_effort) =
        if let Some(kwargs) = &request.chat_template_kwargs {
            let kw_th = match &kwargs.thinking {
                Some(v) if !v.is_null() => Some(parse_top_thinking_param(v)?),
                _ => None,
            };
            let en = match &kwargs.enable_thinking {
                Some(v) if !v.is_null() => {
                    Some(parse_bool_field(v, "chat_template_kwargs.enable_thinking")?)
                }
                _ => None,
            };
            let pres = match &kwargs.preserve_thinking {
                Some(v) if !v.is_null() => Some(parse_bool_field(
                    v,
                    "chat_template_kwargs.preserve_thinking",
                )?),
                _ => None,
            };
            let eff = match &kwargs.reasoning_effort {
                Some(v) if !v.is_null() => Some(parse_effort_value(
                    v,
                    "chat_template_kwargs.reasoning_effort",
                )?),
                _ => None,
            };
            (kw_th.or(en), kwargs.thinking_mode.as_deref(), pres, eff)
        } else {
            (None, None, None, None)
        };

    if format == ChatTemplateFormat::HyV4Flash {
        let mode_toggle = match kw_mode {
            Some("thinking") => Some(true),
            Some("chat") => Some(false),
            Some(other) => {
                return Err(format!(
                    "invalid chat_template_kwargs.thinking_mode `{other}`"
                ));
            }
            None => None,
        };
        let resolved_enable = kw_enable.or(mode_toggle).or(top_thinking);
        let raw_eff = kw_effort.as_deref().or(top_effort.as_deref());
        let final_eff =
            xe_tokenizer::normalize_hy4_thinking(resolved_enable, raw_eff, ThinkingMode::Thinking)
                .map_err(|e| e.to_string())?;
        let preserve = kw_preserve.or_else(|| {
            request
                .chat_template_kwargs
                .as_ref()
                .and_then(|k| k.drop_thinking.map(|d| !d))
        });
        return Ok(ResolvedThinkingControls {
            mode: if final_eff == "no_think" {
                ThinkingMode::Chat
            } else {
                ThinkingMode::Thinking
            },
            effort: Some(final_eff.to_owned()),
            enable_thinking: Some(final_eff != "no_think"),
            preserve_thinking: preserve,
        });
    }

    if format == ChatTemplateFormat::Qwen4 {
        let mode_toggle = match kw_mode {
            Some("thinking") => Some(true),
            Some("chat") => Some(false),
            Some(other) => {
                return Err(format!(
                    "invalid chat_template_kwargs.thinking_mode `{other}`"
                ));
            }
            None => None,
        };
        let resolved_enable = kw_enable.or(mode_toggle).or(top_thinking);
        // Check resolved `enable_thinking` strictly against `chat_template_kwargs.reasoning_effort`.
        if kw_effort.is_some() {
            let eff = normalize_qwen4_thinking(
                resolved_enable,
                kw_effort.as_deref(),
                ThinkingMode::Thinking,
            )
            .map_err(|e| e.to_string())?;
            return Ok(ResolvedThinkingControls {
                mode: if eff == "off" {
                    ThinkingMode::Chat
                } else {
                    ThinkingMode::Thinking
                },
                effort: Some(eff.to_owned()),
                enable_thinking: resolved_enable,
                preserve_thinking: Some(kw_preserve.unwrap_or_else(|| {
                    request
                        .chat_template_kwargs
                        .as_ref()
                        .and_then(|k| k.drop_thinking.map(|d| !d))
                        .unwrap_or(true)
                })),
            });
        }
        // Validate top-level `reasoning_effort` if provided.
        let validated_top = match top_effort.as_deref() {
            Some(raw) => Some(
                normalize_qwen4_thinking(None, Some(raw), ThinkingMode::Thinking)
                    .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let final_effort = match (resolved_enable, validated_top) {
            (Some(false), Some(eff)) if eff != "off" => {
                if top_thinking == Some(false) && kw_enable.is_none() {
                    // Top-level `thinking={"type":"disabled"}` with no `chat_template_kwargs.reasoning_effort`
                    // disables thinking cleanly per SGLang Qwen4 cookbook §3.1.
                    "off"
                } else {
                    return Err(format!(
                        "conflicting thinking settings for Qwen4: enable_thinking=false with reasoning_effort={eff:?}"
                    ));
                }
            }
            (Some(true), Some("off")) => {
                return Err(
                    "conflicting thinking settings for Qwen4: enable_thinking=true with reasoning_effort='off'"
                        .to_owned(),
                );
            }
            (Some(false), _) => "off",
            (Some(true), Some(eff)) => eff,
            (Some(true), None) => "high",
            (None, Some(eff)) => eff,
            (None, None) => "high",
        };
        let preserve = kw_preserve.unwrap_or_else(|| {
            request
                .chat_template_kwargs
                .as_ref()
                .and_then(|k| k.drop_thinking.map(|d| !d))
                .unwrap_or(true)
        });
        return Ok(ResolvedThinkingControls {
            mode: if final_effort == "off" {
                ThinkingMode::Chat
            } else {
                ThinkingMode::Thinking
            },
            effort: Some(final_effort.to_owned()),
            enable_thinking: Some(final_effort != "off"),
            preserve_thinking: Some(preserve),
        });
    }

    if let Some(mode_str) = kw_mode {
        let mode = match mode_str {
            "thinking" => ThinkingMode::Thinking,
            "chat" => ThinkingMode::Chat,
            other => {
                return Err(format!(
                    "invalid chat_template_kwargs.thinking_mode `{other}`"
                ));
            }
        };
        return Ok(ResolvedThinkingControls {
            mode,
            effort: top_effort.or(kw_effort),
            enable_thinking: kw_enable.or(top_thinking),
            preserve_thinking: kw_preserve,
        });
    }
    if let Some(enable) = kw_enable.or(top_thinking) {
        return Ok(ResolvedThinkingControls {
            mode: if enable {
                ThinkingMode::Thinking
            } else {
                ThinkingMode::Chat
            },
            effort: top_effort.or(kw_effort),
            enable_thinking: Some(enable),
            preserve_thinking: kw_preserve,
        });
    }
    let merged_effort = top_effort.or(kw_effort);
    if let Some(ref effort) = merged_effort {
        if matches!(effort.trim().to_ascii_lowercase().as_str(), "none" | "off") {
            return Ok(ResolvedThinkingControls {
                mode: ThinkingMode::Chat,
                effort: merged_effort,
                enable_thinking: None,
                preserve_thinking: kw_preserve,
            });
        }
        return Ok(ResolvedThinkingControls {
            mode: ThinkingMode::Thinking,
            effort: merged_effort,
            enable_thinking: None,
            preserve_thinking: kw_preserve,
        });
    }
    Ok(ResolvedThinkingControls {
        mode: ThinkingMode::Chat,
        effort: None,
        enable_thinking: None,
        preserve_thinking: kw_preserve,
    })
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let request_id = extract_request_id(&headers, &state);
    if let Some(response) = authorize_bearer(&headers, &state) {
        return with_request_id(response, &request_id);
    }
    let identity = state.identity.clone();
    let response = chat_completions_authorized(state, headers, body, request_id).await;
    with_identity_headers(response, &identity)
}

async fn chat_completions_authorized(
    state: Arc<AppState>,
    headers: HeaderMap,
    body: Body,
    request_id: String,
) -> Response {
    let traceparent = extract_traceparent(&headers).map(str::to_owned);
    let kv_pull_hint_tokens = extract_kv_pull_hint_tokens(&headers);

    let raw_bytes = match axum::body::to_bytes(body, MAX_HTTP_BODY_BYTES).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return with_request_id(
                error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "invalid_request_error",
                    "payload_too_large",
                    "request body exceeds maximum size of 64 MiB",
                ),
                &request_id,
            );
        }
    };
    let request: ChatRequest = match serde_json::from_slice(&raw_bytes) {
        Ok(parsed) => parsed,
        Err(err) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_json",
                    &format!("invalid chat completion JSON body: {err}"),
                ),
                &request_id,
            );
        }
    };

    if let Some(response) = lifecycle_error(&state) {
        return with_request_id(response, &request_id);
    }
    if let Some(model) = request.model.as_deref()
        && model != state.served_model_name
    {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "model_not_found",
                &format!(
                    "model `{model}` is not served by this replica (`{}`)",
                    state.served_model_name
                ),
            ),
            &request_id,
        );
    }
    if let Some(response) = reject_unsupported(&request) {
        return with_request_id(response, &request_id);
    }
    let sampling = match resolve_sampling_params(&request, &state) {
        Ok(sampling) => sampling,
        Err(response) => return with_request_id(response, &request_id),
    };
    let stops = match normalise_stops(request.stop.clone()) {
        Ok(stops) => stops,
        Err(response) => return with_request_id(response, &request_id),
    };
    if request.messages.is_empty() {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "messages must not be empty",
            ),
            &request_id,
        );
    }
    let template_format = state.template_format();
    let thinking_controls = match resolve_thinking_controls(&request, template_format) {
        Ok(ctrl) => ctrl,
        Err(message) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    &message,
                ),
                &request_id,
            );
        }
    };
    let thinking_mode = thinking_controls.mode;
    let allow_parallel = request.parallel_tool_calls.unwrap_or(true);
    let split_thinking = thinking_mode == ThinkingMode::Thinking;
    let resolved_tool_choice =
        match validate_tools_and_choice(request.tools.as_deref(), request.tool_choice.as_ref()) {
            Ok(choice) => choice,
            Err(error) => {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        &error.to_string(),
                    ),
                    &request_id,
                );
            }
        };
    let tool_calling_active = !matches!(resolved_tool_choice, ResolvedToolChoice::None);
    let compiled_schema = if let Some(rf) = request.response_format.as_ref() {
        match parse_response_format(rf) {
            Ok((_fmt, compiled)) => compiled,
            Err(error) => {
                return with_request_id(
                    error_response(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_parameter",
                        &error.to_string(),
                    ),
                    &request_id,
                );
            }
        }
    } else {
        None
    };
    if compiled_schema.is_some() && tool_calling_active {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_parameter",
                "response_format json_object/json_schema cannot be combined with active tools",
            ),
            &request_id,
        );
    }
    let constraint: Option<Box<dyn TokenConstraint>> = if let Some(compiled) = compiled_schema {
        let vocab = state.tokenizer.constraint_index();
        let shared_schema = vocab.intern_schema(compiled);
        Some(
            Box::new(StructuredTokenConstraint(StructuredOutputConstraint::new(
                shared_schema,
                vocab,
                split_thinking,
            ))) as Box<dyn TokenConstraint>,
        )
    } else if template_format == ChatTemplateFormat::Qwen4
        && matches!(
            resolved_tool_choice,
            ResolvedToolChoice::Required | ResolvedToolChoice::Function(_)
        )
    {
        let vocab = state.tokenizer.constraint_index();
        let tools_slice = request.tools.as_deref().unwrap_or(&[]);
        Qwen4ToolChoiceConstraint::build(
            &state.tokenizer,
            &vocab,
            tools_slice,
            &resolved_tool_choice,
            split_thinking,
            allow_parallel,
        )
        .map(|c| Box::new(Qwen4ToolTokenConstraint(c)) as Box<dyn TokenConstraint>)
    } else {
        None
    };
    let drop_thinking = request
        .chat_template_kwargs
        .as_ref()
        .and_then(|k| k.drop_thinking)
        .unwrap_or(true);
    let options = ChatTemplateOptions {
        format: template_format,
        thinking_mode,
        reasoning_effort: thinking_controls.effort,
        drop_thinking,
        preserve_thinking: thinking_controls.preserve_thinking,
        enable_thinking: thinking_controls.enable_thinking,
        tools: request.tools.clone(),
        tool_choice: request.tool_choice.clone(),
        deepseek_tool_suffix: request
            .chat_template_kwargs
            .as_ref()
            .is_some_and(|k| k.deepseek_tool_suffix),
        parallel_tool_calls: allow_parallel,
        ..ChatTemplateOptions::default()
    };
    // Keep readiness probes and streaming frames runnable during long CPU prefills.
    let large_body = raw_bytes.len() >= 16 * 1024;
    drop(raw_bytes);
    let result = if large_body {
        let permit = LONG_CHAT_SLOTS
            .acquire()
            .await
            .expect("static semaphore remains open");
        let tokenizer = state.tokenizer.clone();
        let messages = request.messages;
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            tokenizer.encode_chat_for_serving(&messages, &options)
        });
        match task.await {
            Ok(result) => result,
            Err(_) => {
                return with_request_id(
                    error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "tokenization_failed",
                        "chat tokenizer worker failed",
                    ),
                    &request_id,
                );
            }
        }
    } else {
        state
            .tokenizer
            .encode_chat_for_serving(&request.messages, &options)
    };
    let encoded = match result {
        Ok(encoded) => encoded,
        Err(error) => {
            return with_request_id(
                error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_parameter",
                    &error.to_string(),
                ),
                &request_id,
            );
        }
    };
    let prompt_tokens = encoded.token_ids.len();
    let max_new_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if let Err(error) =
        state
            .tokenizer
            .validate_lengths(prompt_tokens, max_new_tokens, state.max_model_len)
    {
        let code = match error {
            TokenizerError::ContextLengthExceeded { .. } => "context_length_exceeded",
            _ => "invalid_parameter",
        };
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                code,
                &error.to_string(),
            ),
            &request_id,
        );
    }
    let page_demand =
        request_kv_page_demand(prompt_tokens, max_new_tokens, state.page_block_tokens);
    let capacity = state.num_kv_pages.load(Ordering::Acquire);
    if page_demand > state.max_pages_per_seq || page_demand > capacity {
        return with_request_id(
            error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "context_length_exceeded",
                &format!(
                    "request requires {page_demand} KV pages, exceeding max_pages_per_seq={} or num_kv_pages={}",
                    state.max_pages_per_seq, capacity
                ),
            ),
            &request_id,
        );
    }

    let Some(handle) = state.handle() else {
        return with_request_id(
            error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                unavailable_code(state.phase()),
                "engine is not ready",
            ),
            &request_id,
        );
    };

    let stream_mode = request.stream.unwrap_or(false);
    let include_usage = request
        .stream_options
        .as_ref()
        .is_some_and(|options| options.include_usage);
    let prompt_ids: Vec<i32> = encoded.token_ids.iter().map(|id| *id as i32).collect();
    let (cache_key_tokens, multimodal_payload) = if encoded.multimodal.is_empty() {
        (None, None)
    } else {
        let arch = match state.tokenizer.multimodal_config().map(|c| c.architecture) {
            Some(VisionArchitecture::DeepSeekV41) => "deepseek_v41",
            Some(VisionArchitecture::Qwen4Vl) | None => "qwen4_vl",
        };
        let manifest = StagedMmManifestSpec {
            architecture: arch,
            prompt_len: prompt_ids.len(),
            mrope_position_delta: encoded.multimodal.mrope_position_delta,
            items: encoded
                .multimodal
                .items
                .into_iter()
                .map(|item| StagedMmItemSpec {
                    modality: match item.modality {
                        MediaModality::Image => "image",
                        MediaModality::Video => "video",
                    },
                    content_hash: item.content_hash,
                    token_offset: item.token_offset,
                    num_vision_tokens: item.num_vision_tokens,
                    span_start: item.span_start,
                    span_end: item.span_end,
                    grid_thw: item.grid_thw,
                    llm_grid_hw: item.llm_grid_hw,
                    timestamps: item.timestamps,
                    frame_token_offsets: item.frame_token_offsets,
                    frame_bytes: item.frame_bytes,
                })
                .collect(),
        };
        let staged = match stage_multimodal_payload(&manifest) {
            Ok(payload) => payload,
            Err(err) => {
                return with_request_id(
                    error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "multimodal_staging_failed",
                        &format!("failed to stage multimodal payload: {err}"),
                    ),
                    &request_id,
                );
            }
        };
        (Some(encoded.cache_key_tokens), Some(staged))
    };

    if stream_mode {
        let (tx, rx) = mpsc::channel::<LoopEvent>(SSE_CHANNEL_CAPACITY);
        let overflowed = Arc::new(AtomicBool::new(false));
        let assigned_loop_id = Arc::new(AtomicU64::new(0));
        let sink: xe_scheduler::EventSink = {
            let overflowed = Arc::clone(&overflowed);
            let assigned_loop_id = Arc::clone(&assigned_loop_id);
            let handle_for_sink = handle.clone();
            Arc::new(move |event: LoopEvent| {
                if tx.try_send(event).is_err() {
                    overflowed.store(true, Ordering::Release);
                    let id = assigned_loop_id.load(Ordering::Acquire);
                    if id != 0 {
                        handle_for_sink.cancel(id);
                    }
                }
            })
        };

        let (loop_request_id, guard) = match submit_request_async(
            &handle,
            SubmitRequest {
                prompt_tokens: prompt_ids,
                cache_key_tokens,
                multimodal: multimodal_payload,
                max_new_tokens,
                sampling,
                constraint,
                kv_pull_hint_tokens,
                sink,
            },
        )
        .await
        {
            Ok((id, guard)) => {
                assigned_loop_id.store(id, Ordering::Release);
                if overflowed.load(Ordering::Acquire) {
                    handle.cancel(id);
                }
                (id, guard)
            }
            Err(err) => return with_request_id(map_submit_error(err), &request_id),
        };

        println!(
            "xengine_serve request_id={request_id} traceparent={:?} loop_id={loop_request_id} prompt_tokens={prompt_tokens} max_tokens={max_new_tokens} stream=true stops={} seed={:?} user={:?}",
            traceparent,
            stops.len(),
            request.seed,
            request.user
        );

        let created = now_secs();
        let model = state.served_model_name.clone();
        let decoder = StreamDecoder::new(&state.tokenizer, stops);
        let initial_state = StreamState {
            rx,
            decoder,
            guard,
            handle,
            tokenizer: state.tokenizer.clone(),
            loop_id: loop_request_id,
            req_id: request_id.clone(),
            model,
            created,
            include_usage,
            prompt_tokens,
            enable_logprobs: request.logprobs.unwrap_or(false),
            top_logprobs_requested: request.top_logprobs.is_some(),
            buffered_logprobs: Vec::new(),
            tool_parser: tool_calling_active.then(|| {
                let mut parser =
                    ToolCallStreamParser::new_with_tools(template_format, request.tools.clone());
                if !allow_parallel {
                    parser.set_max_calls(1);
                }
                parser
            }),
            reasoning: ReasoningSplitter::for_format(template_format, split_thinking),
            track_reasoning_tokens: split_thinking,
            reasoning_tokens: 0,
            sent_role: false,
            sent_done: false,
        };

        let event_stream = stream::unfold(initial_state, |mut s| async move {
            if s.sent_done {
                return None;
            }
            let mut payloads: Vec<String> = Vec::new();
            match s.rx.recv().await {
                Some(LoopEvent::Token {
                    token,
                    logprob,
                    cached_tokens,
                    ..
                }) => {
                    if !s.sent_role {
                        payloads.push(format!(
                            "data: {}\n\n",
                            chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                json!({"role": "assistant", "content": ""}),
                                None,
                                None,
                            )
                        ));
                        s.sent_role = true;
                    }
                    let was_in_reasoning = s.reasoning.is_in_reasoning();
                    let delta = s.decoder.push(token);
                    if s.enable_logprobs {
                        s.buffered_logprobs.push(format_logprob_item(
                            &s.tokenizer,
                            token,
                            logprob.as_ref(),
                            s.top_logprobs_requested,
                        ));
                    }
                    if !delta.text.is_empty() {
                        emit_generated_text(&mut s, &delta.text, &mut payloads);
                    }
                    if was_in_reasoning {
                        s.reasoning_tokens += 1;
                    }
                    if delta.finished == Some(TokenizerFinishReason::StopString) {
                        s.guard.disarm();
                        s.handle.complete_stop(s.loop_id);
                        flush_reasoning_and_tools(&mut s, &mut payloads);
                        let stop_reason = if s
                            .tool_parser
                            .as_ref()
                            .is_some_and(|p| p.emitted_tool_calls() > 0)
                        {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        payloads.push(format!(
                            "data: {}\n\n",
                            chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                json!({}),
                                Some(stop_reason),
                                None
                            )
                        ));
                        if s.include_usage {
                            payloads.push(format!(
                                "data: {}\n\n",
                                usage_chunk_json(
                                    &s.req_id,
                                    &s.model,
                                    s.created,
                                    s.prompt_tokens,
                                    s.decoder.token_count(),
                                    s.track_reasoning_tokens.then_some(s.reasoning_tokens),
                                    cached_tokens,
                                )
                            ));
                        }
                        payloads.push("data: [DONE]\n\n".to_owned());
                        s.sent_done = true;
                        return Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s));
                    }
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                Some(LoopEvent::Finished {
                    reason,
                    cached_tokens,
                    ..
                }) => {
                    s.guard.disarm();
                    if !s.sent_role {
                        payloads.push(format!(
                            "data: {}\n\n",
                            chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                json!({"role": "assistant", "content": ""}),
                                None,
                                None,
                            )
                        ));
                    }
                    let tail = s.decoder.finish(finish_reason_to_tokenizer(reason));
                    if !tail.text.is_empty() {
                        emit_generated_text(&mut s, &tail.text, &mut payloads);
                    }
                    flush_reasoning_and_tools(&mut s, &mut payloads);
                    let stopped_by_stop_str =
                        tail.finished == Some(TokenizerFinishReason::StopString);
                    if !stopped_by_stop_str
                        && reason == LoopFinishReason::StopToken
                        && let Some(err) = s.tool_parser.as_ref().and_then(|p| p.qwen4_error())
                    {
                        payloads.push(format!(
                            "data: {}\n\n",
                            json!({
                                "error": {
                                    "message": err.message(),
                                    "type": err.code(),
                                    "code": 500,
                                }
                            })
                        ));
                        payloads.push("data: [DONE]\n\n".to_owned());
                        s.sent_done = true;
                        return Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s));
                    }
                    let base_reason = if stopped_by_stop_str {
                        "stop"
                    } else {
                        finish_reason_text(reason)
                    };
                    let final_reason = if !matches!(base_reason, "length" | "cancelled" | "failed")
                        && s.tool_parser
                            .as_ref()
                            .is_some_and(|p| p.emitted_tool_calls() > 0)
                    {
                        "tool_calls"
                    } else {
                        base_reason
                    };
                    payloads.push(format!(
                        "data: {}\n\n",
                        chunk_json(
                            &s.req_id,
                            &s.model,
                            s.created,
                            json!({}),
                            Some(final_reason),
                            None
                        )
                    ));
                    if s.include_usage {
                        payloads.push(format!(
                            "data: {}\n\n",
                            usage_chunk_json(
                                &s.req_id,
                                &s.model,
                                s.created,
                                s.prompt_tokens,
                                s.decoder.token_count(),
                                s.track_reasoning_tokens.then_some(s.reasoning_tokens),
                                cached_tokens,
                            )
                        ));
                    }
                    payloads.push("data: [DONE]\n\n".to_owned());
                    s.sent_done = true;
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                Some(LoopEvent::Failed { message, .. }) => {
                    s.guard.disarm();
                    payloads.push(format!(
                        "data: {}\n\n",
                        error_body("server_error", "engine_faulted", &message)
                    ));
                    payloads.push("data: [DONE]\n\n".to_owned());
                    s.sent_done = true;
                    Some((Ok::<_, std::convert::Infallible>(bytes_from(payloads)), s))
                }
                None => {
                    s.guard.disarm();
                    None
                }
            }
        });
        let mut response = Response::new(Body::from_stream(event_stream));
        response.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        response
            .headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return with_request_id(response, &request_id);
    }

    // Non-streaming: unbounded receiver prevents silent token drops on fast bursts.
    let (tx, mut rx) = mpsc::unbounded_channel::<LoopEvent>();
    let sink: xe_scheduler::EventSink = Arc::new(move |event: LoopEvent| {
        let _ = tx.send(event);
    });
    let (loop_request_id, mut guard) = match submit_request_async(
        &handle,
        SubmitRequest {
            prompt_tokens: prompt_ids,
            cache_key_tokens,
            multimodal: multimodal_payload,
            max_new_tokens,
            sampling,
            constraint,
            kv_pull_hint_tokens,
            sink,
        },
    )
    .await
    {
        Ok(pair) => pair,
        Err(err) => return with_request_id(map_submit_error(err), &request_id),
    };

    println!(
        "xengine_serve request_id={request_id} traceparent={:?} loop_id={loop_request_id} prompt_tokens={prompt_tokens} max_tokens={max_new_tokens} stream=false stops={} seed={:?} user={:?}",
        traceparent,
        stops.len(),
        request.seed,
        request.user
    );

    let created = now_secs();
    let model = state.served_model_name.clone();
    let mut decoder = StreamDecoder::new(&state.tokenizer, stops);
    let enable_logprobs = request.logprobs.unwrap_or(false);
    let top_logprobs_requested = request.top_logprobs.is_some();
    let mut logprobs_content = Vec::new();
    let mut text = String::new();
    let mut reasoning_tracker = ReasoningSplitter::for_format(template_format, split_thinking);
    let mut reasoning_tokens = 0usize;
    let mut finish_reason_str = "length";
    let mut stopped_by_stop_string = false;
    let mut cached_tokens = 0usize;
    let mut failure: Option<String> = None;

    while let Some(event) = rx.recv().await {
        match event {
            LoopEvent::Token {
                token,
                logprob,
                cached_tokens: token_cached_tokens,
                ..
            } => {
                cached_tokens = token_cached_tokens;
                if enable_logprobs {
                    logprobs_content.push(format_logprob_item(
                        &state.tokenizer,
                        token,
                        logprob.as_ref(),
                        top_logprobs_requested,
                    ));
                }
                let was_in_reasoning = reasoning_tracker.is_in_reasoning();
                let delta = decoder.push(token);
                if !delta.text.is_empty() {
                    let _ = reasoning_tracker.push(&delta.text);
                }
                if was_in_reasoning {
                    reasoning_tokens += 1;
                }
                text.push_str(&delta.text);
                if delta.finished == Some(TokenizerFinishReason::StopString) {
                    guard.armed = false;
                    handle.complete_stop(loop_request_id);
                    finish_reason_str = "stop";
                    stopped_by_stop_string = true;
                    break;
                }
            }
            LoopEvent::Finished {
                reason: finished,
                cached_tokens: finished_cached_tokens,
                ..
            } => {
                guard.armed = false;
                cached_tokens = finished_cached_tokens;
                let tail = decoder.finish(finish_reason_to_tokenizer(finished));
                text.push_str(&tail.text);
                if tail.finished == Some(TokenizerFinishReason::StopString) {
                    stopped_by_stop_string = true;
                    finish_reason_str = "stop";
                } else {
                    finish_reason_str = finish_reason_text(finished);
                }
                break;
            }
            LoopEvent::Failed { message, .. } => {
                guard.armed = false;
                failure = Some(message);
                break;
            }
        }
    }
    guard.armed = false;
    if let Some(message) = failure {
        return with_request_id(
            error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "engine_faulted",
                &message,
            ),
            &request_id,
        );
    }
    let completion_tokens = decoder.token_count();
    let logprobs_payload = if enable_logprobs {
        Some(json!({
            "content": logprobs_content,
        }))
    } else {
        None
    };
    let (message_payload, finish_reason_str, tool_parse_err) = assistant_message(
        &text,
        split_thinking,
        tool_calling_active,
        allow_parallel,
        template_format,
        request.tools.as_deref(),
        finish_reason_str,
    );
    if !stopped_by_stop_string
        && finish_reason_str == "stop"
        && let Some(err) = tool_parse_err
    {
        return with_request_id(
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.code(),
                err.code(),
                &err.message(),
            ),
            &request_id,
        );
    }
    let body = json!({
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message_payload,
            "logprobs": logprobs_payload,
            "finish_reason": finish_reason_str,
        }],
        "usage": usage_json(
            prompt_tokens,
            completion_tokens,
            split_thinking.then_some(reasoning_tokens),
            cached_tokens,
        ),
    });
    with_request_id(Json(body).into_response(), &request_id)
}

fn assistant_message(
    text: &str,
    thinking: bool,
    tool_calling_active: bool,
    allow_parallel: bool,
    template_format: ChatTemplateFormat,
    tools: Option<&[ToolDefinition]>,
    finish_reason: &str,
) -> (Value, String, Option<Qwen4ToolError>) {
    let (reasoning, visible) = split_reasoning_content_for_format(template_format, text, thinking);
    let (content_text, calls, tool_err) = if tool_calling_active {
        let (parsed, q4_err) = parse_tool_calls_with_tools(template_format, &visible, tools);
        let mut calls = parsed.tool_calls;
        if !allow_parallel {
            calls.truncate(1);
        }
        (parsed.content, calls, q4_err)
    } else {
        (visible, Vec::new(), None)
    };
    let finish_reason =
        if !calls.is_empty() && !matches!(finish_reason, "length" | "cancelled" | "failed") {
            "tool_calls".to_owned()
        } else {
            finish_reason.to_owned()
        };
    let content_val = if !calls.is_empty() && content_text.trim().is_empty() {
        Value::Null
    } else {
        Value::String(content_text)
    };
    let mut message = json!({
        "role": "assistant",
        "content": content_val,
    });
    if let Some(reasoning) = reasoning {
        message["reasoning_content"] = Value::String(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = json!(calls);
    }
    (message, finish_reason, tool_err)
}

fn take_logprobs(s: &mut StreamState) -> Option<Value> {
    if s.enable_logprobs {
        Some(json!({
            "content": std::mem::take(&mut s.buffered_logprobs),
        }))
    } else {
        None
    }
}

fn emit_pieces(s: &mut StreamState, pieces: Vec<ReasoningPiece>, payloads: &mut Vec<String>) {
    for piece in pieces {
        match piece {
            ReasoningPiece::Reasoning(text) => {
                if text.is_empty() {
                    continue;
                }
                let logprobs = take_logprobs(s);
                payloads.push(format!(
                    "data: {}\n\n",
                    chunk_json(
                        &s.req_id,
                        &s.model,
                        s.created,
                        json!({"reasoning_content": text}),
                        None,
                        logprobs,
                    )
                ));
            }
            ReasoningPiece::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                if let Some(events) = s.tool_parser.as_mut().map(|parser| parser.push(&text)) {
                    emit_stream_tool_events(s, events, payloads);
                } else {
                    let logprobs = take_logprobs(s);
                    payloads.push(format!(
                        "data: {}\n\n",
                        chunk_json(
                            &s.req_id,
                            &s.model,
                            s.created,
                            json!({"content": text}),
                            None,
                            logprobs,
                        )
                    ));
                }
            }
        }
    }
}

fn emit_generated_text(s: &mut StreamState, text: &str, payloads: &mut Vec<String>) {
    let pieces = s.reasoning.push(text);
    emit_pieces(s, pieces, payloads);
}

fn flush_reasoning_and_tools(s: &mut StreamState, payloads: &mut Vec<String>) {
    let pieces = s.reasoning.finish();
    emit_pieces(s, pieces, payloads);
    if let Some(flushed) = s.tool_parser.as_mut().map(|parser| parser.finish()) {
        emit_stream_tool_events(s, flushed, payloads);
    }
}

fn emit_stream_tool_events(
    s: &mut StreamState,
    events: Vec<StreamToolEvent>,
    payloads: &mut Vec<String>,
) {
    for ev in events {
        match ev {
            StreamToolEvent::Content(text) => {
                if text.is_empty() {
                    continue;
                }
                let logprobs_chunk = if s.enable_logprobs {
                    Some(json!({
                        "content": std::mem::take(&mut s.buffered_logprobs),
                    }))
                } else {
                    None
                };
                payloads.push(format!(
                    "data: {}\n\n",
                    chunk_json(
                        &s.req_id,
                        &s.model,
                        s.created,
                        json!({"content": text}),
                        None,
                        logprobs_chunk,
                    )
                ));
            }
            StreamToolEvent::ToolCall { index, call } => {
                payloads.push(format!(
                    "data: {}\n\n",
                    chunk_json(
                        &s.req_id,
                        &s.model,
                        s.created,
                        json!({
                            "tool_calls": [{
                                "index": index,
                                "id": call.id,
                                "type": call.kind,
                                "function": {
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                }
                            }]
                        }),
                        None,
                        None,
                    )
                ));
            }
        }
    }
}

async fn submit_request_async(
    handle: &ServeLoopHandle,
    request: SubmitRequest,
) -> std::result::Result<(u64, CancelGuard), SubmitError> {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let guard_handle = handle.clone();
    handle.submit_with_reply(request, move |res| {
        let guarded = res.map(|request_id| {
            let guard = CancelGuard::new(guard_handle, request_id);
            (request_id, guard)
        });
        let _ = reply_tx.send(guarded);
    })?;
    reply_rx
        .await
        .unwrap_or_else(|_| Err(SubmitError::Unavailable(handle.state())))
}

fn map_submit_error(error: SubmitError) -> Response {
    match error {
        SubmitError::Overloaded => error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "engine_overloaded",
            "xengine waiting queue or slot pool is full",
        ),
        SubmitError::InvalidDemand(msg) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "context_length_exceeded",
            &msg,
        ),
        SubmitError::Unavailable(state) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            unavailable_code(state),
            "xengine is not accepting new requests",
        ),
    }
}

fn finish_reason_to_tokenizer(reason: LoopFinishReason) -> TokenizerFinishReason {
    match reason {
        LoopFinishReason::Length => TokenizerFinishReason::Length,
        LoopFinishReason::StopToken => TokenizerFinishReason::StopToken,
        LoopFinishReason::Cancelled => TokenizerFinishReason::Cancelled,
        LoopFinishReason::Failed => TokenizerFinishReason::Failed,
    }
}

fn bytes_from(payloads: Vec<String>) -> Bytes {
    Bytes::from(payloads.concat())
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Run `xengine serve`.
pub fn run(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let args = ServeArgs::parse(argv)?;
    let mut tokenizer = Tokenizer::from_model_dir(&args.model_dir)?;
    if args.disable_vision {
        tokenizer.disable_multimodal();
    }
    let identity = RuntimeIdentity::from_runtime();
    let git_sha = identity.commit_sha().unwrap_or("unknown").to_owned();
    let num_kv_pages = args.resolved_num_kv_pages() as usize;
    let max_pages_per_seq = args.resolved_max_pages_per_seq() as usize;

    let state = Arc::new(AppState {
        phase: Arc::new(AtomicU8::new(EngineState::Starting as u8)),
        handle: Mutex::new(None),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: args.api_key.clone(),
        enable_hot_reload: args.enable_hot_reload,
        allow_remote_metrics: args.allow_remote_metrics,
        tokenizer,
        served_model_name: args.served_model_name.clone(),
        tokenizer_mode: args.tokenizer_mode.clone(),
        enable_prefix_caching: args.enable_prefix_caching,
        speculative_enabled: args.speculative.enabled(),
        max_model_len: args.max_model_len,
        page_block_tokens: args.page_block_tokens as usize,
        max_pages_per_seq,
        num_kv_pages: AtomicUsize::new(num_kv_pages),
        created_at: now_secs(),
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::with_ep_config(
            &args.ep_placement_scope,
            args.ep_active_extra_replicas,
        )),
        identity,
    });

    // Cap HTTP worker threads to avoid scattering lightweight SSE framing across dozens
    // of NUMA-remote cores and contending with the latency-critical `xengine-serve-loop` thread.
    let http_worker_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .clamp(2, MAX_HTTP_WORKERS);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(http_worker_threads)
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let address: SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
        let listener = tokio::net::TcpListener::bind(address).await?;
        let bound = listener.local_addr()?;
        let admin_listener = if let Some(admin_port) = args.admin_port {
            let admin_addr = SocketAddr::from(([127, 0, 0, 1], admin_port));
            Some(tokio::net::TcpListener::bind(admin_addr).await?)
        } else {
            None
        };
        let admin_bound = match &admin_listener {
            Some(listener) => Some(listener.local_addr()?),
            None => None,
        };
        println!(
            "xengine_serve git_sha={git_sha} instance_id={} version_status={} listening={bound} admin_listening={admin_bound:?} auth_enabled={} model={} model_dir={} world_size={} page_block_tokens={} kv_page_limit={num_kv_pages} max_model_len={} max_seqs={} max_step_tokens={} kv_cache_dtype={} enable_prefix_caching={}",
            state.identity.instance_id(),
            state.identity.version_status(),
            args.api_key.is_some(),
            args.served_model_name,
            args.model_dir.display(),
            args.world_size,
            args.page_block_tokens,
            args.max_model_len,
            args.max_seqs,
            args.max_step_tokens,
            args.kv_cache_dtype,
            args.enable_prefix_caching,
        );

        // Pre-warm `VocabConstraintIndex` in parallel with GPU/NPU worker startup so the first
        // structured-output / JSON tool-calling request never pays multi-second cold BPE indexing.
        let warmup_state = Arc::clone(&state);
        std::thread::Builder::new()
            .name("xengine-vocab-index-warmup".to_owned())
            .spawn(move || {
                let _ = warmup_state.tokenizer.constraint_index();
            })?;

        // Launch GPU workers after HTTP listener binds so Nebula observes `Starting`
        // (`/livez == 200`, `/health == 503`, `/v1/models == 503`).
        let (launch_done_tx, launch_done_rx) = oneshot::channel::<()>();
        let exit_thread_pair = Arc::new((Mutex::new(false), Condvar::new()));
        let launch_exit_pair = Arc::clone(&exit_thread_pair);
        let launch_state = Arc::clone(&state);
        let launch_args = args.clone();
        let tokio_handle = tokio::runtime::Handle::current();
        let launch_join_handle = std::thread::Builder::new()
            .name("xengine-engine-launch".to_owned())
            .spawn(move || {
                launch_engine(
                    launch_state,
                    launch_args,
                    launch_done_tx,
                    launch_exit_pair,
                    tokio_handle,
                )
            })?;

        let (admin_stop_tx, mut admin_stop_rx) = watch::channel(false);
        let admin_task = if let Some(admin_listener) = admin_listener {
            let admin_app = admin_loopback_router(Arc::clone(&state))
                .into_make_service_with_connect_info::<SocketAddr>();
            Some(tokio::spawn(async move {
                let _ = axum::serve(admin_listener, admin_app)
                    .with_graceful_shutdown(async move {
                        let _ = admin_stop_rx.changed().await;
                    })
                    .await;
            }))
        } else {
            None
        };

        let launch_done_rx = Arc::new(tokio::sync::Mutex::new(Some(launch_done_rx)));
        let shutdown_launch_rx = Arc::clone(&launch_done_rx);
        let shutdown_state = Arc::clone(&state);
        let drain_timeout = args.drain_timeout;
        let app = router_with_ops(Arc::clone(&state), args.admin_port.is_none())
            .into_make_service_with_connect_info::<SocketAddr>();
        let serve_res = axum::serve(listener, app)
            .tcp_nodelay(true)
            .with_graceful_shutdown(async move {
                wait_for_shutdown_signal().await;
                println!(
                    "xengine_serve sigterm: draining (timeout={}s)",
                    drain_timeout.as_secs()
                );
                shutdown_state
                    .shutdown_requested
                    .store(true, Ordering::Release);
                request_drain(&shutdown_state);
                if let Some(rx) = shutdown_launch_rx.lock().await.take() {
                    let _ = rx.await;
                }
                if let Some(handle) = shutdown_state.handle() {
                    handle.drain();
                    let deadline = Instant::now() + drain_timeout;
                    loop {
                        if shutdown_state.phase() == EngineState::Faulted {
                            break;
                        }
                        let metrics = handle.metrics();
                        let pending = metrics.waiting.load(Ordering::Relaxed)
                            + metrics.running.load(Ordering::Relaxed);
                        if pending == 0 {
                            break;
                        }
                        if Instant::now() >= deadline {
                            println!("xengine_serve drain timeout with pending={pending}");
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                    // Shut down `ServeLoop` before `with_graceful_shutdown` returns so any
                    // remaining SSE streams drop their event channels immediately when
                    // `drain_timeout` expires instead of holding `axum::serve` open.
                    handle.shutdown();
                    let _ = tokio::task::spawn_blocking(move || {
                        handle.join(Duration::from_secs(30))
                    })
                    .await;
                }
            })
            .await;

        // Unconditional idempotent teardown on both graceful signal exit and `axum::serve` errors
        // so `xengine-engine-launch`, `admin_task`, and SHM worker segments never leak.
        state.shutdown_requested.store(true, Ordering::Release);
        request_drain(&state);
        let _ = admin_stop_tx.send(true);
        if let Some(rx) = launch_done_rx.lock().await.take() {
            let _ = rx.await;
        }
        if let Some(handle) = state.handle() {
            handle.shutdown();
            let _ = tokio::task::spawn_blocking(move || handle.join(Duration::from_secs(30))).await;
        }
        {
            let (lock, cvar) = &*exit_thread_pair;
            let mut stop = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *stop = true;
            cvar.notify_all();
        }
        if let Some(admin_task) = admin_task {
            let _ = admin_task.await;
        }
        let _ = tokio::task::spawn_blocking(move || {
            let _ = launch_join_handle.join();
        })
        .await;
        serve_res?;
        Ok(())
    })
}

fn launch_engine(
    state: Arc<AppState>,
    args: ServeArgs,
    launch_done_tx: oneshot::Sender<()>,
    exit_thread_pair: Arc<(Mutex<bool>, Condvar)>,
    tokio_handle: tokio::runtime::Handle,
) {
    let config = args.engine_config(Some(Arc::clone(&state.shutdown_requested)));
    let is_dsv41 = is_deepseek_v41_dir(&args.model_dir);
    let is_qwen4 = cli::is_qwen4_exp_dir(&args.model_dir);
    let is_hy4 = cli::is_hy4_flash_dir(&args.model_dir);
    let is_sail = std::env::var("XENGINE_BACKEND")
        .ok()
        .is_some_and(|v| v.eq_ignore_ascii_case("sail"));
    let is_ascend = xe_scheduler::is_effective_ascend_backend_from_env();
    let mixed = match args.max_mixed_step_tokens {
        Some(0) => None,
        Some(explicit) => Some(explicit),
        None if is_dsv41 => Some(3072usize.saturating_mul(args.attention_dp_width.max(1))),
        None if is_qwen4 && is_sail => Some(4096),
        None => None,
    };
    let spec_mixed_prefill = args.spec_mixed_prefill || (is_qwen4 && is_sail && mixed.is_some());
    let eos_token_ids = state.tokenizer.eos_token_ids().to_vec();
    let (apc_pages_per_node, apc_recurrent_checkpoints) =
        args.resolved_apc_geometry().unwrap_or((0, 0));
    match ServingEngine::launch(config) {
        Ok(mut engine) => {
            if state.shutdown_requested.load(Ordering::Acquire) {
                let _ = engine.shutdown();
                let _ = launch_done_tx.send(());
                return;
            }
            let (pages, swa_pages) = engine.kv_page_counts();
            state.num_kv_pages.store(pages, Ordering::Release);
            eprintln!("xengine_serve num_kv_pages={pages} swa_kv_pages={swa_pages}");
            engine.set_retention_table(Some(Arc::clone(&state.retention)));
            if apc_pages_per_node > 0 {
                if let Err(error) = engine
                    .enable_prefix_caching(apc_pages_per_node, apc_recurrent_checkpoints as usize)
                {
                    let _ = engine.shutdown();
                    if !state.shutdown_requested.load(Ordering::Acquire) {
                        eprintln!("xengine_serve prefix caching initialization failed: {error}");
                        state.set_phase(EngineState::Faulted);
                    }
                    let _ = launch_done_tx.send(());
                    return;
                }
                engine
                    .set_prefix_soft_pin_max_depth_tokens(args.dram_tier.soft_pin_max_depth_tokens);
                engine.set_prefix_eviction_policy(args.apc_eviction_policy);
                if let Some(ref endpoint) = args.kv_events_endpoint {
                    let topic = args
                        .kv_events_topic
                        .clone()
                        .unwrap_or_else(|| format!("{}/0", args.served_model_name));
                    let publisher = KvEventPublisher::spawn(
                        endpoint.clone(),
                        topic,
                        args.page_block_tokens,
                        Arc::clone(&state.kv_events_dropped),
                        &tokio_handle,
                    );
                    engine.set_prefix_event_sink(Some(publisher.sink()));
                }
                if is_dsv41 && swa_pages > 0 {
                    if args.dram_tier.is_enabled() && args.dram_tier.swa_skip_replay_blocks == 0 {
                        let _ = engine.shutdown();
                        if !state.shutdown_requested.load(Ordering::Acquire) {
                            eprintln!(
                                "xengine_serve: XENGINE_SWA_KV_PAGES ({swa_pages}) cannot be combined with --dram-kv-blocks > 0 when XENGINE_DRAM_SKIP_SWA=0"
                            );
                            state.set_phase(EngineState::Faulted);
                        }
                        let _ = launch_done_tx.send(());
                        return;
                    }
                    let min_active_swa = 3 * args.max_seqs as usize;
                    if swa_pages <= min_active_swa {
                        let _ = engine.shutdown();
                        if !state.shutdown_requested.load(Ordering::Acquire) {
                            eprintln!(
                                "xengine_serve: XENGINE_SWA_KV_PAGES ({swa_pages}) must exceed 3 * max_seqs ({min_active_swa})"
                            );
                            state.set_phase(EngineState::Faulted);
                        }
                        let _ = launch_done_tx.send(());
                        return;
                    }
                    let safe_cap = swa_pages - min_active_swa;
                    engine.set_swa_safe_capacity(Some(safe_cap));
                }
            }
            if args.dram_tier.is_enabled()
                && let Err(error) = engine.enable_dram_kv_cache(args.dram_tier)
            {
                let _ = engine.shutdown();
                if !state.shutdown_requested.load(Ordering::Acquire) {
                    eprintln!("xengine_serve Host DRAM KV tier initialization failed: {error}");
                    state.set_phase(EngineState::Faulted);
                }
                let _ = launch_done_tx.send(());
                return;
            }
            if args.shared_l2.is_enabled()
                && let Err(error) = engine.enable_shared_l2(args.shared_l2.clone())
            {
                let _ = engine.shutdown();
                if !state.shutdown_requested.load(Ordering::Acquire) {
                    eprintln!("xengine_serve Shared L2 KV initialization failed: {error}");
                    state.set_phase(EngineState::Faulted);
                }
                let _ = launch_done_tx.send(());
                return;
            }
            engine.set_max_mixed_step_tokens(mixed);
            engine.set_spec_mixed_prefill(spec_mixed_prefill);
            if let Some(wait_ms) = args.max_prefill_coalesce_wait_ms {
                engine.set_max_prefill_coalesce_wait_ms(wait_ms);
            }
            let mut idle_burst_gap_us = 0u64;
            if is_qwen4 && is_ascend && args.attention_dp_width == 1 {
                let first_gap = Duration::from_micros(2_000);
                let inter_gap = Duration::from_micros(2_000);
                engine.set_idle_burst_gaps(first_gap, inter_gap);
                idle_burst_gap_us = inter_gap.as_micros() as u64;
            } else if is_qwen4
                && is_sail
                && args.enable_prefix_caching
                && args.attention_dp_width == 1
            {
                // 10 ms covers 60K+ concurrent HTTP/JSON/tokenization arrival jitter so
                // shared-prefix bursts coalesce into a single prefill wave instead of
                // splitting across two ~110 ms prefill steps; steady c=1 warm traffic
                // bypasses this wait via BurstHistory::should_probe_apc_burst().
                let gap = Duration::from_millis(10);
                engine.set_adaptive_idle_burst_gap(gap);
                idle_burst_gap_us = gap.as_micros() as u64;
            }
            engine.set_prefill_scheduling_policy(args.prefill_policy);
            engine.set_prefill_chunk_align(if is_dsv41 || is_hy4 { 4 } else { 1 });
            engine.set_attention_dp_width(args.attention_dp_width);
            engine.set_device_token_overlap(
                std::env::var("XENGINE_DECODE_DEVICE_TOKENS").map_or(true, |v| v != "0"),
            );
            let online = OnlineConfig {
                eos_token_ids,
                max_waiting_requests: args.max_waiting_requests,
            };
            let handle = spawn_serve_loop_with_state(engine, online, Arc::clone(&state.phase));
            publish_launched_handle(&state, handle);
            println!(
                "xengine_serve engine ready (mixed_step_tokens={mixed:?}, enable_prefix_caching={}, apc_pages_per_node={apc_pages_per_node}, apc_recurrent_checkpoints={apc_recurrent_checkpoints}, idle_burst_gap_us={idle_burst_gap_us})",
                apc_pages_per_node > 0
            );
            let _ = launch_done_tx.send(());
            // Release `Arc<AppState>` before keeping this spawning thread alive until shutdown
            // completes (`PR_SET_PDEATHSIG` on Linux tracks the spawning thread's lifetime).
            drop(state);
            let (lock, cvar) = &*exit_thread_pair;
            let mut stop = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            while !*stop {
                stop = cvar
                    .wait(stop)
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
            }
        }
        Err(error) => {
            if !state.shutdown_requested.load(Ordering::Acquire) {
                eprintln!("xengine_serve engine launch failed: {error}");
                state.set_phase(EngineState::Faulted);
            }
            let _ = launch_done_tx.send(());
        }
    }
}

async fn wait_for_shutdown_signal() {
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("install SIGTERM handler");
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .expect("install SIGINT handler");
    tokio::select! {
        _ = terminate.recv() => {}
        _ = interrupt.recv() => {}
    }
}

#[cfg(test)]
mod tests;
