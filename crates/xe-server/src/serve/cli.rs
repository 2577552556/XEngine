// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;

pub const SERVE_USAGE: &str = "xengine serve — persistent OpenAI-compatible HTTP/SSE engine\n\
Usage: xengine serve --model-dir <PATH> [OPTIONS]\n\
  --model-dir PATH               Model weights & tokenizer.json directory (required)\n\
  --served-model-name ID         Model ID exposed on /v1/models (default: directory basename)\n\
  --host IP                      Bind address (default: 127.0.0.1)\n\
  --port PORT                    Bind port (default: 43537)\n\
  --api-key TOKEN                Optional Bearer token for /v1/*, /admin/* & /metrics (or XENGINE_API_KEY)\n\
  --admin-port PORT              Optional loopback-only port (127.0.0.1:PORT) for /admin/* & /metrics\n\
  --enable-hot-reload            Enable POST /admin/hot-reload weight-resident worker code reload (default: disabled)\n\
  --allow-remote-metrics         Allow unauthenticated non-loopback GET /metrics (default: enabled)\n\
  --no-allow-remote-metrics      Restrict unauthenticated GET /metrics to loopback (or XENGINE_ALLOW_REMOTE_METRICS=0)\n\
  --world-size N                 GPU TP workers, 1..=16 (default: 8)\n\
  --attention-dp-width N         Attention DP group width, 1|2|4 (auto on Ascend DP2xTP4)\n\
  --gpu-memory-utilization F     KV page calibration factor in (0.0, 1.0] (default: 0.95)\n\
  --max-model-len N              Max total prompt + output tokens (default: 32768)\n\
  --max-seqs N                   Max concurrent sequences, 1..=128 (default: 128)\n\
  --max-step-tokens N            Max tokens per step >= max-seqs (default: 4096)\n\
  --max-prefill-chunk N          Max prefill chunk tokens (default: 2048)\n\
  --page-block-tokens N          Physical KV page size (default: 128 on deepseek_v41, 16 otherwise)\n\
  --num-kv-pages N               Explicit physical KV pages per GPU (overrides calibration)\n\
  --kv-cache-dtype DTYPE         KV dtype auto|fp8|bf16 (default: auto)\n\
  --tokenizer-mode MODE          auto | deepseek_v41 | chatml | qwen4 | hy_v4_flash (default: auto)\n\
  --enable-prefix-caching        Enable Automatic Prefix Caching (APC, default: enabled)\n\
  --no-enable-prefix-caching     Disable Automatic Prefix Caching (APC)\n\
  --apc-gdn-node-tokens N        GDN hybrid APC node granularity: 64..8192 pow2 (auto by max_model_len)\n\
  --apc-eviction-policy MODE     APC leaf eviction policy: lru | recency-soft-pin | legacy-soft-pin (default: lru)\n\
  --kv-events-endpoint ADDR      Optional ZeroMQ PUB endpoint for BlockStored/BlockRemoved events\n\
  --kv-events-topic TOPIC        ZeroMQ topic (default: <served-model-name>/0)\n\
  --dram-kv-blocks N             Host DRAM KV blocks per GPU (default: 0 = disabled; enables Exclusive DRAM + sm_h2d)\n\
  --kv-loading-area-ratio F      HBM fraction reserved for DRAM->HBM reloads in (0.0, 0.5] (default: 0.10)\n\
  --max-waiting-requests N       Bounded HTTP waiting queue depth (default: 1024)\n\
  --prefill-policy MODE          Waiting prefill policy: srpt | fifo (default: srpt)\n\
  --prefill-starvation-cap-ms N  Max wait (ms) before long prompt preempts SRPT (default: 60000, 0=off)\n\
  --max-consecutive-prefills N   Max standalone prefill steps before decode (default: 1, 0=prefill-first)\n\
  --dynamic-prefill-budget       Scale mixed-step budget from --max-mixed-step-tokens to --max-step-tokens (default on srpt)\n\
  --no-dynamic-prefill-budget    Keep mixed-step prefill budget fixed at --max-mixed-step-tokens\n\
  --drain-timeout-secs N         SIGTERM drain grace period in seconds (default: 30)\n\
  --python PATH                  Python executable for GPU workers\n\
  --worker-root PATH             Python xengine_worker package root\n\
  --ready-timeout-secs N         Worker initialization timeout (default: 1800)\n\
  --step-timeout-secs N          Per-step timeout (default: 300)\n\
  --max-mixed-step-tokens N      Piggyback mixed-step cap (default: 3072 on deepseek_v41, 0=off)\n\
  --spec-mixed-prefill           Allow piggybacking prefill onto speculative verify steps\n\
  --max-prefill-coalesce-wait-ms N Max wait (ms) to coalesce prefills while decodes run (default: 25)\n\
  --allreduce-blocks N           SHM AllReduce CUDA blocks (default: 8)\n\
  --allreduce-threads N          SHM AllReduce threads/block (default: 256)\n\
  --ep-placement-scope MODE      EP expert placement scope: group | node (default: group)\n\
  --ep-active-extra-replicas N   Active redundant expert slots per rank in node scope (default: 0)\n\
  --shared-l2-backend BACKEND    Cross-node Shared L2 KV backend: nebula_kv | file_mock | mooncake\n\
  --shared-l2-master ADDR        Nebula KV URL (http://host:port), Mooncake host:port, or file_mock dir\n\
  --shared-l2-metadata-server URL Mooncake HTTP/etcd metadata server URL\n\
  --shared-l2-protocol PROTO     Shared L2 transport protocol: rdma | tcp | http | https (default: rdma)\n\
  --shared-l2-rdma-devices CSV   Optional comma-separated RDMA devices (default: auto-discover)\n\
  --shared-l2-local-hostname IP  Optional local advertise IP/hostname for Shared L2\n\
  --shared-l2-segment-mb MB      Per-node Shared L2 segment contribution in MiB (default: 4096)\n\
  --shared-l2-min-pull-tokens N  Min uncached tokens before Shared L2 pull probe (default: 512)\n\
  --speculative-method METHOD    none | ngram | mtp | dspark | dfly2 (default: none)\n\
  --num-speculative-tokens K     Draft tokens per verify step, 1..=7\n\
  --spec-high-batch-threshold N  Active batch threshold for reduced speculative width (default: 0 = off)\n\
  --spec-high-batch-tokens K     Draft tokens per step when batch >= threshold (default: 0 = off)\n\
  --spec-adaptive-policy PATH    Optional Evolith adaptive draft policy JSON (or XENGINE_SPEC_ADAPTIVE_POLICY)\n\
  --spec-adaptive-approval-registry PATH Optional trusted policy approval registry JSON (or XENGINE_SPEC_ADAPTIVE_APPROVAL_REGISTRY)\n\
  --spec-adaptive-actual-wheel PATH Wheel required for active policies (or XENGINE_ACTUAL_WHEEL_PATH)\n\
  --hardware NAME                Optional hardware identity override for policy verification (or XENGINE_HARDWARE)\n\
  --prompt-lookup-max N          Maximum ngram suffix window (default: 5)\n\
  --prompt-lookup-min N          Minimum ngram suffix window (default: 2)\n";

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

/// Redacted Bearer API token wrapper so `{args:?}` never leaks credentials into logs.
#[derive(Clone, PartialEq, Eq)]
pub struct SecretToken(String);

impl SecretToken {
    pub fn new(raw: String) -> Self {
        Self(raw)
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }
}

impl fmt::Debug for SecretToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\"[REDACTED]\"")
    }
}

/// Parsed `xengine serve` arguments (contract: `nebula/docs/dev/xengine.md` §2.1/§2.2).
#[derive(Debug, Clone)]
pub struct ServeArgs {
    pub model_dir: PathBuf,
    pub served_model_name: String,
    pub host: String,
    pub port: u16,
    pub api_key: Option<SecretToken>,
    pub admin_port: Option<u16>,
    pub enable_hot_reload: bool,
    pub allow_remote_metrics: bool,
    pub world_size: u32,
    pub attention_dp_width: usize,
    pub gpu_memory_utilization: f64,
    pub max_model_len: usize,
    pub max_seqs: u32,
    pub max_step_tokens: u32,
    pub max_prefill_chunk: usize,
    pub page_block_tokens: u32,
    pub num_kv_pages: Option<u32>,
    pub kv_cache_dtype: String,
    pub tokenizer_mode: String,
    pub enable_prefix_caching: bool,
    pub apc_gdn_node_tokens: u32,
    pub apc_eviction_policy: xe_scheduler::PrefixEvictionPolicy,
    pub kv_events_endpoint: Option<String>,
    pub kv_events_topic: Option<String>,
    pub max_waiting_requests: usize,
    pub drain_timeout: Duration,
    pub python: String,
    pub worker_root: PathBuf,
    pub adaptive_wheel: Option<PathBuf>,
    pub ready_timeout: Duration,
    pub step_timeout: Duration,
    pub max_mixed_step_tokens: Option<usize>,
    pub spec_mixed_prefill: bool,
    pub max_prefill_coalesce_wait_ms: Option<u64>,
    pub prefill_policy: xe_scheduler::PrefillSchedulingPolicy,
    pub dram_tier: xe_scheduler::DramTierConfig,
    pub allreduce_blocks: u32,
    pub allreduce_threads: u32,
    pub allreduce_blocks_explicit: bool,
    pub allreduce_threads_explicit: bool,
    pub speculative: SpeculativeConfig,
    pub swa_kv_pages_env: Option<usize>,
    pub disable_vision: bool,
    pub backend_env: Option<String>,
    pub ep_placement_scope: String,
    pub ep_active_extra_replicas: u32,
    pub shared_l2: xe_scheduler::SharedL2Config,
}

fn default_python_executable() -> String {
    if let Ok(env_py) = std::env::var("XENGINE_PYTHON")
        && !env_py.trim().is_empty()
    {
        return env_py;
    }
    for candidate in ["/opt/venv/bin/python", "/usr/bin/python3"] {
        if Path::new(candidate).is_file() {
            return candidate.to_owned();
        }
    }
    "python3".to_owned()
}

fn default_worker_root() -> PathBuf {
    if let Ok(env_root) = std::env::var("XENGINE_WORKER_ROOT")
        && !env_root.trim().is_empty()
    {
        return PathBuf::from(env_root);
    }
    for candidate in ["./worker", "/workspace/worker"] {
        let path = PathBuf::from(candidate);
        if path.join("xengine_worker").is_dir() {
            return path;
        }
    }
    PathBuf::from("./worker")
}

/// Validate CLI flags, ensuring no flag is missing its value and no unknown option is ignored.
pub fn validate_known_flags(argv: &[String]) -> Result<BTreeMap<String, String>, String> {
    const VALUE_FLAGS: &[&str] = &[
        "--model-dir",
        "--served-model-name",
        "--host",
        "--port",
        "--api-key",
        "--admin-port",
        "--world-size",
        "--attention-dp-width",
        "--gpu-memory-utilization",
        "--max-model-len",
        "--max-seqs",
        "--max-step-tokens",
        "--max-prefill-chunk",
        "--page-block-tokens",
        "--apc-gdn-node-tokens",
        "--apc-eviction-policy",
        "--kv-events-endpoint",
        "--kv-events-topic",
        "--num-kv-pages",
        "--kv-cache-dtype",
        "--tokenizer-mode",
        "--max-waiting-requests",
        "--drain-timeout-secs",
        "--python",
        "--worker-root",
        "--ready-timeout-secs",
        "--step-timeout-secs",
        "--max-mixed-step-tokens",
        "--max-prefill-coalesce-wait-ms",
        "--prefill-policy",
        "--prefill-starvation-cap-ms",
        "--max-consecutive-prefills",
        "--prefill-chunk-share",
        "--prefill-chunk-share-allowance",
        "--dram-kv-blocks",
        "--kv-loading-area-ratio",
        "--kv-soft-pin-max-depth-tokens",
        "--allreduce-blocks",
        "--allreduce-threads",
        "--ep-placement-scope",
        "--ep-active-extra-replicas",
        "--shared-l2-backend",
        "--shared-l2-master",
        "--shared-l2-metadata-server",
        "--shared-l2-protocol",
        "--shared-l2-rdma-devices",
        "--shared-l2-local-hostname",
        "--shared-l2-segment-mb",
        "--shared-l2-min-pull-tokens",
        "--speculative-method",
        "--num-speculative-tokens",
        "--max-spec-batch-size",
        "--spec-high-batch-threshold",
        "--spec-high-batch-tokens",
        "--spec-adaptive-policy",
        "--spec-adaptive-approval-registry",
        "--spec-adaptive-actual-wheel",
        "--hardware",
        "--prompt-lookup-max",
        "--prompt-lookup-min",
    ];
    const BOOL_FLAGS: &[&str] = &[
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--allow-remote-metrics",
        "--no-allow-remote-metrics",
        "--dynamic-prefill-budget",
        "--no-dynamic-prefill-budget",
        "--spec-mixed-prefill",
        "--disable-vision",
        "--no-disable-vision",
        "--enable-hot-reload",
        "--no-enable-hot-reload",
    ];
    let mut values = BTreeMap::new();
    let mut index = 0;
    while index < argv.len() {
        let flag = argv[index].as_str();
        if flag == "--no-enable-prefix-caching" {
            values.insert("--enable-prefix-caching".to_owned(), "false".to_owned());
            index += 1;
            continue;
        }
        if flag == "--enable-prefix-caching" {
            values.insert("--enable-prefix-caching".to_owned(), "true".to_owned());
            index += 1;
            continue;
        }
        if flag == "--allow-remote-metrics" {
            values.insert("--allow-remote-metrics".to_owned(), "true".to_owned());
            index += 1;
            continue;
        }
        if flag == "--no-allow-remote-metrics" {
            values.insert("--allow-remote-metrics".to_owned(), "false".to_owned());
            index += 1;
            continue;
        }
        if flag == "--dynamic-prefill-budget" {
            values.insert("--dynamic-prefill-budget".to_owned(), "true".to_owned());
            index += 1;
            continue;
        }
        if flag == "--no-dynamic-prefill-budget" {
            values.insert("--dynamic-prefill-budget".to_owned(), "false".to_owned());
            index += 1;
            continue;
        }
        if flag == "--spec-mixed-prefill" {
            values.insert("--spec-mixed-prefill".to_owned(), "true".to_owned());
            index += 1;
            continue;
        }
        if flag == "--disable-vision" {
            values.insert("--disable-vision".to_owned(), "true".to_owned());
            index += 1;
            continue;
        }
        if flag == "--no-disable-vision" {
            values.insert("--disable-vision".to_owned(), "false".to_owned());
            index += 1;
            continue;
        }
        if flag == "--enable-hot-reload" {
            values.insert("--enable-hot-reload".to_owned(), "true".to_owned());
            index += 1;
            continue;
        }
        if flag == "--no-enable-hot-reload" {
            values.insert("--enable-hot-reload".to_owned(), "false".to_owned());
            index += 1;
            continue;
        }
        if !flag.starts_with("--") {
            return Err(format!("unexpected positional argument `{flag}`"));
        }
        if !VALUE_FLAGS.contains(&flag) {
            return Err(format!("unknown option `{flag}` for `serve`"));
        }
        let Some(value) = argv.get(index + 1) else {
            return Err(format!("missing value for `{flag}`"));
        };
        let is_known_flag = VALUE_FLAGS.contains(&value.as_str())
            || BOOL_FLAGS.contains(&value.as_str())
            || matches!(value.as_str(), "--help" | "-h");
        if is_known_flag || (flag != "--api-key" && value.starts_with("--")) {
            return Err(format!("missing value for `{flag}` (got `{value}`)"));
        }
        values.insert(flag.to_owned(), value.clone());
        index += 2;
    }
    Ok(values)
}

fn parse_map_number<T: std::str::FromStr>(
    values: &BTreeMap<String, String>,
    name: &str,
    default: T,
) -> Result<T, String> {
    match values.get(name) {
        None => Ok(default),
        Some(raw) => raw
            .parse()
            .map_err(|_| format!("invalid value `{raw}` for {name}")),
    }
}

/// Runtime identity context used to verify adaptive draft policy artifacts.
#[derive(Debug, Clone, Default)]
pub(crate) struct AdaptivePolicyRuntimeContext {
    pub env_policy_path: Option<String>,
    pub env_approval_registry_path: Option<String>,
    pub env_hardware: Option<String>,
    pub engine_revision: Option<String>,
    pub wheel_sha256: Option<String>,
    pub actual_wheel_path: Option<String>,
    pub actual_wheel_sha256: Option<String>,
    pub auto_probe_wheel_sha256: bool,
}

fn probe_runtime_hardware(is_ascend_backend: bool, is_ascend_950_host: bool) -> Option<String> {
    if is_ascend_backend {
        return Some(
            if is_ascend_950_host {
                "Ascend 950PR"
            } else {
                "Ascend 910"
            }
            .to_owned(),
        );
    }
    let entries = std::fs::read_dir("/proc/driver/nvidia/gpus").ok()?;
    let mut gpu_dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .collect();
    gpu_dirs.sort();
    for dir in gpu_dirs {
        let info_path = dir.join("information");
        if let Ok(raw) = std::fs::read_to_string(info_path) {
            for line in raw.lines() {
                if let Some(model) = line.strip_prefix("Model:") {
                    let trimmed = model.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_owned());
                    }
                }
            }
        }
    }
    None
}

fn resolve_runtime_engine_revision() -> String {
    xe_wire::BUILD_GIT_SHA
        .map(str::to_owned)
        .unwrap_or_else(|| version::ENGINE_VERSION.to_owned())
}

fn is_hex_sha256(raw: &str) -> bool {
    raw.len() == 64 && raw.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn read_pinned_evokernels_sha256(worker_root: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(worker_root.join("third_party/evokernels.sha256")).ok()?;
    let token = raw.split_whitespace().next()?.trim();
    if is_hex_sha256(token) {
        Some(token.to_ascii_lowercase())
    } else {
        None
    }
}

pub(crate) fn compute_wheel_file_sha256(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    use std::io::Read as _;

    let meta = std::fs::metadata(path).map_err(|err| {
        format!(
            "failed to stat actual loaded wheel artifact `{}`: {err}",
            path.display()
        )
    })?;
    if !meta.is_file() {
        return Err(format!(
            "actual loaded wheel artifact `{}` is not a regular file",
            path.display()
        ));
    }
    if meta.len() == 0 {
        return Err(format!(
            "actual loaded wheel artifact `{}` is empty (0 bytes)",
            path.display()
        ));
    }
    let mut file = std::fs::File::open(path).map_err(|err| {
        format!(
            "failed to open actual loaded wheel artifact `{}`: {err}",
            path.display()
        )
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total_bytes = 0u64;
    loop {
        let n = file.read(&mut buf).map_err(|err| {
            format!(
                "failed to read actual loaded wheel artifact `{}`: {err}",
                path.display()
            )
        })?;
        if n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    if total_bytes == 0 {
        return Err(format!(
            "actual loaded wheel artifact `{}` is empty (0 bytes)",
            path.display()
        ));
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    Ok(hex)
}

fn resolve_actual_wheel_sha256(
    actual_wheel_path: Option<&Path>,
    env_actual_wheel_sha256: Option<&str>,
) -> Result<Option<String>, String> {
    let preverified_sha = match env_actual_wheel_sha256 {
        Some(raw) => {
            if !is_hex_sha256(raw) {
                return Err(format!(
                    "invalid `XENGINE_ACTUAL_WHEEL_SHA256` `{raw}` (expected 64 hex chars)"
                ));
            }
            Some(raw.to_ascii_lowercase())
        }
        None => None,
    };
    if let Some(wheel_path) = actual_wheel_path {
        let computed = compute_wheel_file_sha256(wheel_path)?;
        if let Some(ref preverified) = preverified_sha
            && !computed.eq_ignore_ascii_case(preverified)
        {
            return Err(format!(
                "actual loaded wheel artifact `{}` SHA-256 `{computed}` disagrees with `XENGINE_ACTUAL_WHEEL_SHA256` `{preverified}`",
                wheel_path.display()
            ));
        }
        return Ok(Some(computed));
    }
    // An environment digest can corroborate the artifact but cannot replace it.
    Ok(None)
}

impl ServeArgs {
    pub fn parse(argv: &[String]) -> Result<Self, String> {
        let env_api_key = std::env::var("XENGINE_API_KEY").ok();
        let env_remote_metrics = std::env::var("XENGINE_ALLOW_REMOTE_METRICS")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| {
                !matches!(
                    v.trim(),
                    "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
                )
            });
        let env_swa_kv_pages = std::env::var("XENGINE_SWA_KV_PAGES").ok();
        let env_disable_vision = std::env::var("XENGINE_DISABLE_VISION")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(|v| {
                !matches!(
                    v.trim(),
                    "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
                )
            });
        let env_backend = resolve_runtime_backend(
            std::env::var("XENGINE_BACKEND").ok().as_deref(),
            host_has_ascend_npu(),
        );
        let (env_ascend_dp_attn, env_ascend_dp_size) =
            xe_scheduler::parse_ascend_dp_env_from_process()?;
        let is_ascend_950 = host_has_ascend_950_npu();
        let is_ascend_backend = xe_scheduler::is_ascend_backend_name(env_backend.as_deref());
        let env_hardware = std::env::var("XENGINE_HARDWARE")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| probe_runtime_hardware(is_ascend_backend, is_ascend_950));
        let actual_wheel_path = std::env::var("XENGINE_ACTUAL_WHEEL_PATH")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let actual_wheel_sha256 = std::env::var("XENGINE_ACTUAL_WHEEL_SHA256")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let adaptive_ctx = AdaptivePolicyRuntimeContext {
            env_policy_path: std::env::var("XENGINE_SPEC_ADAPTIVE_POLICY").ok(),
            env_approval_registry_path: std::env::var("XENGINE_SPEC_ADAPTIVE_APPROVAL_REGISTRY")
                .ok(),
            env_hardware,
            engine_revision: Some(resolve_runtime_engine_revision()),
            wheel_sha256: None,
            actual_wheel_path,
            actual_wheel_sha256,
            auto_probe_wheel_sha256: true,
        };
        Self::parse_with_adaptive_runtime_context(
            argv,
            env_api_key.as_deref(),
            env_remote_metrics,
            env_swa_kv_pages.as_deref(),
            env_disable_vision,
            env_backend.as_deref(),
            env_ascend_dp_attn,
            env_ascend_dp_size,
            is_ascend_950,
            &adaptive_ctx,
        )
    }

    #[cfg(test)]
    pub fn parse_with_env(
        argv: &[String],
        env_api_key: Option<&str>,
        env_remote_metrics: Option<bool>,
    ) -> Result<Self, String> {
        Self::parse_with_all_env(argv, env_api_key, env_remote_metrics, None)
    }

    #[cfg(test)]
    pub fn parse_with_all_env(
        argv: &[String],
        env_api_key: Option<&str>,
        env_remote_metrics: Option<bool>,
        env_swa_kv_pages: Option<&str>,
    ) -> Result<Self, String> {
        Self::parse_with_runtime_env(
            argv,
            env_api_key,
            env_remote_metrics,
            env_swa_kv_pages,
            None,
            None,
        )
    }

    #[cfg(test)]
    pub fn parse_with_runtime_env(
        argv: &[String],
        env_api_key: Option<&str>,
        env_remote_metrics: Option<bool>,
        env_swa_kv_pages: Option<&str>,
        env_disable_vision: Option<bool>,
        env_backend: Option<&str>,
    ) -> Result<Self, String> {
        Self::parse_with_ascend_dp_env(
            argv,
            env_api_key,
            env_remote_metrics,
            env_swa_kv_pages,
            env_disable_vision,
            env_backend,
            true,
            0,
            false,
        )
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "CLI runtime environment bundle for deterministic test injection"
    )]
    pub(crate) fn parse_with_ascend_dp_env(
        argv: &[String],
        env_api_key: Option<&str>,
        env_remote_metrics: Option<bool>,
        env_swa_kv_pages: Option<&str>,
        env_disable_vision: Option<bool>,
        env_backend: Option<&str>,
        env_ascend_dp_attn: bool,
        env_ascend_dp_size: usize,
        is_ascend_950_host: bool,
    ) -> Result<Self, String> {
        Self::parse_with_ascend_dp_env_and_adaptive_policy(
            argv,
            env_api_key,
            env_remote_metrics,
            env_swa_kv_pages,
            env_disable_vision,
            env_backend,
            env_ascend_dp_attn,
            env_ascend_dp_size,
            is_ascend_950_host,
            None,
        )
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "CLI runtime environment bundle for deterministic test injection"
    )]
    pub(crate) fn parse_with_ascend_dp_env_and_adaptive_policy(
        argv: &[String],
        env_api_key: Option<&str>,
        env_remote_metrics: Option<bool>,
        env_swa_kv_pages: Option<&str>,
        env_disable_vision: Option<bool>,
        env_backend: Option<&str>,
        env_ascend_dp_attn: bool,
        env_ascend_dp_size: usize,
        is_ascend_950_host: bool,
        env_spec_adaptive_policy: Option<&str>,
    ) -> Result<Self, String> {
        let adaptive_ctx = AdaptivePolicyRuntimeContext {
            env_policy_path: env_spec_adaptive_policy.map(str::to_owned),
            ..AdaptivePolicyRuntimeContext::default()
        };
        Self::parse_with_adaptive_runtime_context(
            argv,
            env_api_key,
            env_remote_metrics,
            env_swa_kv_pages,
            env_disable_vision,
            env_backend,
            env_ascend_dp_attn,
            env_ascend_dp_size,
            is_ascend_950_host,
            &adaptive_ctx,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "CLI runtime environment bundle for deterministic test injection"
    )]
    pub(crate) fn parse_with_adaptive_runtime_context(
        argv: &[String],
        env_api_key: Option<&str>,
        env_remote_metrics: Option<bool>,
        env_swa_kv_pages: Option<&str>,
        env_disable_vision: Option<bool>,
        env_backend: Option<&str>,
        env_ascend_dp_attn: bool,
        env_ascend_dp_size: usize,
        is_ascend_950_host: bool,
        adaptive_ctx: &AdaptivePolicyRuntimeContext,
    ) -> Result<Self, String> {
        let values = validate_known_flags(argv)?;
        let model_dir_raw = values
            .get("--model-dir")
            .ok_or_else(|| "--model-dir is required for `serve`".to_owned())?;
        let model_dir = PathBuf::from(model_dir_raw);
        let served_model_name = values
            .get("--served-model-name")
            .cloned()
            .unwrap_or_else(|| {
                model_dir
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "xengine".to_owned())
            });
        let world_size: u32 = parse_map_number(&values, "--world-size", 8u32)?;
        if !(1..=16).contains(&world_size) {
            return Err(format!("--world-size {world_size} must be in 1..=16"));
        }
        let max_model_len: usize = parse_map_number(&values, "--max-model-len", 32_768)?;
        if max_model_len == 0 {
            return Err("--max-model-len must be positive".to_owned());
        }
        let is_dsv41 = is_deepseek_v41_dir(&model_dir);
        let is_hy4 = is_hy4_flash_dir(&model_dir);
        let default_page_block = if is_dsv41 || is_hy4 { 128 } else { 16 };
        let page_block_tokens: u32 =
            parse_map_number(&values, "--page-block-tokens", default_page_block)?;
        if page_block_tokens == 0 {
            return Err("--page-block-tokens must be positive".to_owned());
        }
        let max_seqs: u32 = parse_map_number(&values, "--max-seqs", 128)?;
        if max_seqs == 0 || max_seqs > MAX_DECODE_GRAPH_SEQS {
            return Err(format!(
                "--max-seqs {max_seqs} is outside supported decode CUDA Graph range 1..={MAX_DECODE_GRAPH_SEQS}"
            ));
        }
        let normalized_backend = env_backend
            .map(|b| b.trim().to_ascii_lowercase())
            .filter(|b| !b.is_empty());
        let is_ascend_backend = xe_scheduler::is_ascend_backend_name(normalized_backend.as_deref());
        let is_dcu_backend = xe_scheduler::is_dcu_backend_name(normalized_backend.as_deref());
        let auto_dp_width = if is_dsv41 && is_ascend_backend {
            resolve_ascend_attention_dp_width(
                env_ascend_dp_size,
                world_size,
                env_ascend_dp_attn,
                is_ascend_950_host,
            )?
        } else {
            1usize
        };
        let attention_dp_width: usize =
            parse_map_number(&values, "--attention-dp-width", auto_dp_width)?;
        if !matches!(attention_dp_width, 1 | 2 | 4)
            || (world_size as usize) % attention_dp_width != 0
        {
            return Err(format!(
                "--attention-dp-width ({attention_dp_width}) must be 1, 2, or 4 and divide --world-size ({world_size})"
            ));
        }
        if is_ascend_backend {
            validate_ascend_attention_dp_width_for_model(world_size, attention_dp_width, is_dsv41)
                .map_err(|err| format!("--attention-dp-width ({attention_dp_width}): {err}"))?;
        }
        let max_prefill_chunk: usize = parse_map_number(&values, "--max-prefill-chunk", 2048usize)?;
        if max_prefill_chunk == 0 {
            return Err("--max-prefill-chunk must be positive".to_owned());
        }
        let default_step_tokens =
            xe_scheduler::default_step_tokens_for_dp(max_prefill_chunk, attention_dp_width);
        let max_step_tokens: u32 =
            parse_map_number(&values, "--max-step-tokens", default_step_tokens)?;
        if max_step_tokens < max_seqs {
            return Err(format!(
                "--max-step-tokens ({max_step_tokens}) must be >= --max-seqs ({max_seqs})"
            ));
        }
        let gpu_memory_utilization: f64 =
            parse_map_number(&values, "--gpu-memory-utilization", 0.95_f64)?;
        if !(0.0..=1.0).contains(&gpu_memory_utilization) || gpu_memory_utilization == 0.0 {
            return Err("--gpu-memory-utilization must be in (0.0, 1.0]".to_owned());
        }
        let num_kv_pages = values
            .get("--num-kv-pages")
            .map(|raw| raw.parse::<u32>())
            .transpose()
            .map_err(|_| "--num-kv-pages must be a positive integer".to_owned())?;
        if num_kv_pages == Some(0) {
            return Err("--num-kv-pages must be positive".to_owned());
        }
        let kv_cache_dtype = values
            .get("--kv-cache-dtype")
            .cloned()
            .unwrap_or_else(|| "auto".to_owned());
        if !matches!(
            kv_cache_dtype.as_str(),
            "auto" | "fp8" | "fp8_e4m3" | "bf16" | "bfloat16"
        ) {
            return Err(format!("unsupported --kv-cache-dtype `{kv_cache_dtype}`"));
        }
        if is_dsv41 && !matches!(kv_cache_dtype.as_str(), "auto" | "fp8" | "fp8_e4m3") {
            return Err(format!(
                "--kv-cache-dtype `{kv_cache_dtype}` is incompatible with deepseek_v41 runner (uses fp8_ds_mla; pass `auto` or `fp8`)"
            ));
        }
        if !is_dsv41 && !matches!(kv_cache_dtype.as_str(), "auto" | "bf16" | "bfloat16") {
            return Err(format!(
                "--kv-cache-dtype `{kv_cache_dtype}` is incompatible with BF16 model runner (pass `auto` or `bf16`)"
            ));
        }
        let tokenizer_mode = values
            .get("--tokenizer-mode")
            .cloned()
            .unwrap_or_else(|| "auto".to_owned());
        if !matches!(
            tokenizer_mode.as_str(),
            "auto" | "deepseek_v41" | "chatml" | "qwen4" | "hy_v4_flash" | "hy4_flash"
        ) {
            return Err(format!("unsupported --tokenizer-mode `{tokenizer_mode}`"));
        }
        let explicit_enable_apc =
            values.get("--enable-prefix-caching").map(String::as_str) == Some("true");
        let is_qwen4 = is_qwen4_exp_dir(&model_dir);
        let is_qwen35_moe = is_qwen35_moe_dir(&model_dir);
        let apc_unsupported_reason: Option<&'static str> = if is_hy4 {
            Some(
                "--enable-prefix-caching is not supported on hy_v4_flash (decoupled SWA ring + Indexed MLA pools); omit it or pass --no-enable-prefix-caching",
            )
        } else if is_dcu_backend && !(is_qwen4 || is_qwen35_moe) {
            Some(
                "--enable-prefix-caching is not yet supported on non-Qwen4/Qwen3.5-MoE Hygon DCU models (GDN/Conv recurrent state restore unverified); omit it or pass --no-enable-prefix-caching",
            )
        } else {
            None
        };
        if explicit_enable_apc && let Some(reason) = apc_unsupported_reason {
            return Err(reason.to_owned());
        }
        let enable_prefix_caching = if apc_unsupported_reason.is_some() {
            false
        } else {
            values
                .get("--enable-prefix-caching")
                .is_none_or(|raw| raw == "true")
        };
        let default_apc_gdn_node_tokens: u32 = if max_model_len > 1_048_576 {
            8192
        } else if max_model_len > 524_288 {
            4096
        } else if max_model_len > 262_144 {
            2048
        } else if max_model_len > 131_072 {
            1024
        } else if max_model_len > 65_536 {
            512
        } else if max_model_len > 32_768 {
            256
        } else {
            xe_kv::GDN_FINE_GRAINED_TOKENS
        };
        let apc_gdn_node_tokens: u32 = parse_map_number(
            &values,
            "--apc-gdn-node-tokens",
            default_apc_gdn_node_tokens,
        )?;
        if !matches!(
            apc_gdn_node_tokens,
            64 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192
        ) {
            return Err(format!(
                "--apc-gdn-node-tokens must be one of 64, 128, 256, 512, 1024, 2048, 4096, 8192 (got {apc_gdn_node_tokens})"
            ));
        }
        let explicit_soft_pin_depth = values.contains_key("--kv-soft-pin-max-depth-tokens");
        let apc_eviction_policy = match values.get("--apc-eviction-policy") {
            Some(raw) => xe_scheduler::PrefixEvictionPolicy::parse_str(raw).ok_or_else(|| {
                format!(
                    "--apc-eviction-policy must be one of lru, recency-soft-pin, legacy-soft-pin (got '{raw}')"
                )
            })?,
            None if explicit_soft_pin_depth => xe_scheduler::PrefixEvictionPolicy::RecencySoftPin,
            // Wave 36A 8x5090 5-phase ablation: StrictLru (still honoring explicit control-plane
            // PinRoot / BranchAcquire entries) cut P2 4x74K unhit leaf evictions by 94.5%
            // (145 -> 8, preserving 4/4 warm active tails at 73.7K), P3 shared hot recomp by
            // 51.1%, and P4 agent20 c=4 recomp by 60.5% (99,471 -> 39,337, Output TPS +10.2%).
            None => xe_scheduler::PrefixEvictionPolicy::StrictLru,
        };
        let kv_events_endpoint = values
            .get("--kv-events-endpoint")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let kv_events_topic = values
            .get("--kv-events-topic")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        let max_waiting_requests: usize =
            parse_map_number(&values, "--max-waiting-requests", 1024)?;
        if max_waiting_requests == 0 {
            return Err("--max-waiting-requests must be positive".to_owned());
        }
        let prefill_policy = {
            let mut policy = match values
                .get("--prefill-policy")
                .map(String::as_str)
                .unwrap_or("srpt")
            {
                "srpt" => xe_scheduler::PrefillSchedulingPolicy::default(),
                "fifo" => xe_scheduler::PrefillSchedulingPolicy::fifo(),
                other => {
                    return Err(format!(
                        "unsupported --prefill-policy `{other}` (expected `srpt` or `fifo`)"
                    ));
                }
            };
            if let Some(raw) = values.get("--prefill-starvation-cap-ms") {
                policy.starvation_cap_ms = raw.parse::<u64>().map_err(|_| {
                    format!("invalid value `{raw}` for --prefill-starvation-cap-ms")
                })?;
            }
            if let Some(raw) = values.get("--max-consecutive-prefills") {
                policy.max_consecutive_prefills = raw
                    .parse::<usize>()
                    .map_err(|_| format!("invalid value `{raw}` for --max-consecutive-prefills"))?;
            }
            if let Some(raw) = values.get("--dynamic-prefill-budget") {
                policy.dynamic_budget_enabled = raw == "true";
            }
            if let Some(raw) = values.get("--prefill-chunk-share") {
                let v = raw
                    .parse::<f64>()
                    .map_err(|_| format!("invalid value `{raw}` for --prefill-chunk-share"))?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(format!(
                        "--prefill-chunk-share must be in [0.0, 1.0] (got {v})"
                    ));
                }
                policy.chunk_share_ratio = v;
            }
            if let Some(raw) = values.get("--prefill-chunk-share-allowance") {
                let v = raw.parse::<f64>().map_err(|_| {
                    format!("invalid value `{raw}` for --prefill-chunk-share-allowance")
                })?;
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(format!(
                        "--prefill-chunk-share-allowance must be in [0.0, 1.0] (got {v})"
                    ));
                }
                policy.chunk_share_allowance = v;
            }
            policy
        };
        let dram_kv_blocks: usize = parse_map_number(&values, "--dram-kv-blocks", 0usize)?;
        let kv_loading_area_ratio: f64 = parse_map_number(
            &values,
            "--kv-loading-area-ratio",
            xe_scheduler::DEFAULT_LOADING_AREA_RATIO,
        )?;
        let kv_soft_pin_max_depth_tokens: usize = parse_map_number(
            &values,
            "--kv-soft-pin-max-depth-tokens",
            xe_scheduler::DEFAULT_SOFT_PIN_MAX_DEPTH_TOKENS,
        )?;
        if dram_kv_blocks > 0 && !enable_prefix_caching {
            return Err("--dram-kv-blocks requires --enable-prefix-caching".to_owned());
        }
        let dram_skip_swa = !matches!(
            std::env::var("XENGINE_DRAM_SKIP_SWA")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "false" | "no" | "off"
        );
        let swa_skip_replay_blocks = if dram_kv_blocks > 0 && dram_skip_swa && is_dsv41 {
            1
        } else {
            0
        };
        let dram_tier =
            xe_scheduler::DramTierConfig::enabled(dram_kv_blocks, kv_loading_area_ratio)
                .map_err(|err| err.to_string())?
                .with_soft_pin_max_depth_tokens(kv_soft_pin_max_depth_tokens)
                .with_swa_skip_replay_blocks(swa_skip_replay_blocks);
        let drain_timeout_secs: u64 = parse_map_number(&values, "--drain-timeout-secs", 30)?;
        let ready_timeout_secs: u64 = parse_map_number(&values, "--ready-timeout-secs", 1800u64)?;
        let step_timeout_secs: u64 = parse_map_number(&values, "--step-timeout-secs", 300u64)?;
        if ready_timeout_secs == 0 || step_timeout_secs == 0 {
            return Err("--ready-timeout-secs and --step-timeout-secs must be positive".to_owned());
        }
        let auto_qwen4_ascend_mtp = !values.contains_key("--speculative-method")
            && is_qwen4
            && is_ascend_backend
            && model_has_qwen4_mtp(&model_dir)
            && max_step_tokens >= max_seqs.saturating_mul(4);
        let speculative_method = match values
            .get("--speculative-method")
            .map(String::as_str)
            .unwrap_or(if auto_qwen4_ascend_mtp { "mtp" } else { "none" })
        {
            "none" => SpeculativeMethod::None,
            "ngram" => SpeculativeMethod::Ngram,
            "mtp" => SpeculativeMethod::Mtp,
            "dspark" => SpeculativeMethod::Dspark,
            "dfly2" | "dfly" => SpeculativeMethod::Dfly2,
            other => return Err(format!("unsupported --speculative-method `{other}`")),
        };
        if speculative_method == SpeculativeMethod::None
            && values.contains_key("--num-speculative-tokens")
        {
            return Err(
                "--num-speculative-tokens requires --speculative-method dspark, dfly2, mtp, or ngram"
                    .to_owned(),
            );
        }
        if speculative_method == SpeculativeMethod::None
            && values.contains_key("--max-spec-batch-size")
        {
            return Err(
                "--max-spec-batch-size requires --speculative-method dspark, dfly2, mtp, or ngram"
                    .to_owned(),
            );
        }
        if speculative_method == SpeculativeMethod::None
            && (values.contains_key("--spec-high-batch-threshold")
                || values.contains_key("--spec-high-batch-tokens"))
        {
            return Err(
                "--spec-high-batch-threshold and --spec-high-batch-tokens require --speculative-method"
                    .to_owned(),
            );
        }
        if speculative_method == SpeculativeMethod::None
            && values.contains_key("--spec-adaptive-policy")
        {
            return Err("--spec-adaptive-policy requires --speculative-method".to_owned());
        }
        if speculative_method != SpeculativeMethod::Ngram
            && (values.contains_key("--prompt-lookup-max")
                || values.contains_key("--prompt-lookup-min"))
        {
            return Err(
                "--prompt-lookup-max and --prompt-lookup-min require --speculative-method ngram"
                    .to_owned(),
            );
        }
        let default_k = match speculative_method {
            SpeculativeMethod::None => 0,
            SpeculativeMethod::Dspark | SpeculativeMethod::Dfly2 => 5,
            SpeculativeMethod::Ngram => 3,
            SpeculativeMethod::Mtp => {
                if is_qwen4_exp_dir(&model_dir) {
                    3
                } else {
                    1
                }
            }
        };
        let num_speculative_tokens: usize =
            parse_map_number(&values, "--num-speculative-tokens", default_k)?;
        let is_sm120_or_cuda =
            matches!(normalized_backend.as_deref(), None | Some("cuda" | "sm120"));
        let default_max_spec_batch =
            if is_dsv41 && speculative_method == SpeculativeMethod::Dspark && !is_ascend_backend {
                12usize
            } else if is_qwen4
                && speculative_method == SpeculativeMethod::Mtp
                && is_sm120_or_cuda
                && world_size == 8
                && num_speculative_tokens == 3
                && is_qwen4_nvfp4_dir(&model_dir)
            {
                // Wave 31 AB/BA on 8x RTX 5090 (Qwen3.8-Flash-Next NVFP4, TP8, MTP-3):
                // cap=2 keeps verify rows (2*4=8) inside b12x direct_micro (<=8) while preserving
                // c=1 MTP-3 latency (3.70ms) and c=32 BASE throughput (+32.5% vs uncapped MTP-3).
                // Scoped strictly to the measured TP8 NVFP4 MTP-3 regime; pass
                // --max-spec-batch-size 0 to uncap or set an explicit cap for other configs.
                2usize
            } else {
                0usize
            };
        let allow_stochastic_verify = ((is_qwen4 && speculative_method == SpeculativeMethod::Mtp)
            || (is_dsv41 && speculative_method == SpeculativeMethod::Dspark))
            && !is_ascend_backend
            && !is_dcu_backend
            && !matches!(normalized_backend.as_deref(), Some("sail" | "ppu"));
        let effective_policy_backend = normalized_backend.as_deref().unwrap_or("sm120");
        let worker_root = values
            .get("--worker-root")
            .map(PathBuf::from)
            .unwrap_or_else(default_worker_root);
        let expected_hardware = values
            .get("--hardware")
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                adaptive_ctx
                    .env_hardware
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
            });
        let expected_wheel_sha256 = adaptive_ctx
            .wheel_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                if adaptive_ctx.auto_probe_wheel_sha256 {
                    read_pinned_evokernels_sha256(&worker_root)
                } else {
                    None
                }
            });
        let approval_registry_path =
            if let Some(cli_reg) = values.get("--spec-adaptive-approval-registry") {
                let trimmed = cli_reg.trim();
                if trimmed.is_empty() {
                    return Err("--spec-adaptive-approval-registry must not be empty".to_owned());
                }
                Some(PathBuf::from(trimmed))
            } else {
                adaptive_ctx
                    .env_approval_registry_path
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
            };
        let actual_wheel_path = if let Some(cli_wheel) = values.get("--spec-adaptive-actual-wheel")
        {
            let trimmed = cli_wheel.trim();
            if trimmed.is_empty() {
                return Err("--spec-adaptive-actual-wheel must not be empty".to_owned());
            }
            Some(PathBuf::from(trimmed))
        } else {
            adaptive_ctx
                .actual_wheel_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        };
        let env_actual_wheel_sha256 = adaptive_ctx
            .actual_wheel_sha256
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let actual_wheel_sha256 =
            resolve_actual_wheel_sha256(actual_wheel_path.as_deref(), env_actual_wheel_sha256)?;
        let adaptive_expectations = xe_scheduler::AdaptiveDraftPolicyExpectations {
            model: Some(served_model_name.clone()),
            backend: Some(effective_policy_backend.to_owned()),
            hardware: expected_hardware,
            tp_size: Some((world_size as usize) / attention_dp_width),
            engine_revision: adaptive_ctx.engine_revision.clone(),
            wheel_sha256: expected_wheel_sha256,
            actual_wheel_sha256,
            approval_registry_path,
            allow_advisory_shadow: false,
        };
        let adaptive_policy = if let Some(cli_policy_path) = values.get("--spec-adaptive-policy") {
            let trimmed = cli_policy_path.trim();
            if trimmed.is_empty() {
                return Err("--spec-adaptive-policy must not be empty".to_owned());
            }
            xe_scheduler::AdaptiveDraftPolicy::load_from_json_file(
                Path::new(trimmed),
                &adaptive_expectations,
            )
            .map_err(|err| format!("--spec-adaptive-policy `{trimmed}`: {err}"))?
        } else if speculative_method != SpeculativeMethod::None
            && let Some(env_policy_path) = adaptive_ctx
                .env_policy_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
        {
            let (policy, fallback_reason) =
                xe_scheduler::AdaptiveDraftPolicy::load_from_json_file_or_fallback(
                    Path::new(env_policy_path),
                    &adaptive_expectations,
                );
            if let Some(reason) = fallback_reason {
                eprintln!(
                    "xengine serve: ignoring XENGINE_SPEC_ADAPTIVE_POLICY={env_policy_path:?} \
                     and falling back to static speculative draft width: {reason}"
                );
            }
            policy
        } else {
            xe_scheduler::AdaptiveDraftPolicy::default()
        };
        let speculative = SpeculativeConfig {
            method: speculative_method,
            num_speculative_tokens,
            prompt_lookup_max: parse_map_number(&values, "--prompt-lookup-max", 5)?,
            prompt_lookup_min: parse_map_number(&values, "--prompt-lookup-min", 2)?,
            max_spec_batch_size: parse_map_number(
                &values,
                "--max-spec-batch-size",
                default_max_spec_batch,
            )?,
            high_batch_threshold: parse_map_number(&values, "--spec-high-batch-threshold", 0usize)?,
            high_batch_num_tokens: parse_map_number(&values, "--spec-high-batch-tokens", 0usize)?,
            allow_stochastic_verify,
            adaptive: adaptive_policy,
        };
        speculative.validate()?;
        if speculative_method == SpeculativeMethod::Dspark && !is_dsv41 {
            return Err("--speculative-method dspark requires a deepseek_v41 model".to_owned());
        }
        if speculative_method == SpeculativeMethod::Dfly2 && !is_hy4 {
            return Err("--speculative-method dfly2 requires a hy_v4_flash model".to_owned());
        }
        if speculative_method == SpeculativeMethod::Mtp && (is_dsv41 || is_hy4) {
            return Err("--speculative-method mtp requires a Qwen3.5 or Qwen4 runner".to_owned());
        }
        if is_dcu_backend
            && speculative.enabled()
            && !((is_qwen4 && speculative_method == SpeculativeMethod::Mtp)
                || (is_qwen35_moe
                    && matches!(
                        speculative_method,
                        SpeculativeMethod::Ngram | SpeculativeMethod::Mtp
                    )))
        {
            return Err(format!(
                "--speculative-method {} is not supported for this model on Hygon DCU backend (supported: none, mtp on Qwen4/Qwen3.5-MoE, or ngram on Qwen3.5-MoE)",
                speculative_method.as_str()
            ));
        }
        if speculative.enabled()
            && max_step_tokens < max_seqs * (speculative.num_speculative_tokens as u32 + 1)
        {
            return Err(
                "--max-step-tokens must be at least max-seqs * (num-speculative-tokens + 1)"
                    .to_owned(),
            );
        }
        let port = parse_map_number(&values, "--port", 43537u16)?;
        let admin_port = values
            .get("--admin-port")
            .map(|raw| raw.parse::<u16>())
            .transpose()
            .map_err(|_| "--admin-port must be a valid TCP port (0..=65535)".to_owned())?;
        if let Some(ap) = admin_port
            && ap != 0
            && ap == port
        {
            return Err(format!(
                "--admin-port ({ap}) must differ from --port ({port})"
            ));
        }
        let api_key = if let Some(cli_key) = values.get("--api-key") {
            let trimmed = cli_key.trim();
            if trimmed.is_empty() {
                return Err("--api-key must not be empty".to_owned());
            }
            Some(SecretToken::new(trimmed.to_owned()))
        } else {
            env_api_key
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(|v| SecretToken::new(v.to_owned()))
        };
        let enable_hot_reload = match values.get("--enable-hot-reload").map(String::as_str) {
            Some("true") => true,
            Some("false") => false,
            _ => std::env::var("XENGINE_ENABLE_HOT_RELOAD")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .is_some_and(|v| {
                    !matches!(
                        v.trim(),
                        "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
                    )
                }),
        };
        let allow_remote_metrics = match values.get("--allow-remote-metrics").map(String::as_str) {
            Some("true") => true,
            Some("false") => false,
            _ => env_remote_metrics.unwrap_or(true),
        };
        let swa_kv_pages_env = match env_swa_kv_pages
            .map(str::trim)
            .filter(|raw| !raw.is_empty())
        {
            Some(raw) => Some(raw.parse::<usize>().map_err(|_| {
                format!("invalid XENGINE_SWA_KV_PAGES={raw:?}: must be a non-negative integer")
            })?),
            None => None,
        };
        let disable_vision = match values.get("--disable-vision").map(String::as_str) {
            Some("true") => true,
            Some("false") => false,
            _ => env_disable_vision.unwrap_or(false),
        };
        let ep_placement_scope = values
            .get("--ep-placement-scope")
            .cloned()
            .or_else(|| std::env::var("XENGINE_EP_PLACEMENT_SCOPE").ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "group".to_owned());
        if !matches!(ep_placement_scope.as_str(), "group" | "node") {
            return Err(format!(
                "invalid --ep-placement-scope `{ep_placement_scope}` (expected `group` or `node`)"
            ));
        }
        let ep_active_extra_replicas: u32 = match values.get("--ep-active-extra-replicas") {
            Some(raw) => raw.parse::<u32>().map_err(|_| {
                format!("invalid --ep-active-extra-replicas `{raw}`: expected non-negative integer")
            })?,
            None => match std::env::var("XENGINE_EP_ACTIVE_EXTRA_REPLICAS") {
                Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<u32>().map_err(|_| {
                    format!(
                        "invalid XENGINE_EP_ACTIVE_EXTRA_REPLICAS={raw:?}: expected non-negative integer"
                    )
                })?,
                _ => 0,
            },
        };
        let shared_l2_backend = values
            .get("--shared-l2-backend")
            .cloned()
            .or_else(|| std::env::var("XENGINE_SHARED_L2_BACKEND").ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();
        let shared_l2_master = values
            .get("--shared-l2-master")
            .cloned()
            .or_else(|| std::env::var("XENGINE_SHARED_L2_MASTER").ok())
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let shared_l2_metadata_server = values
            .get("--shared-l2-metadata-server")
            .cloned()
            .or_else(|| std::env::var("XENGINE_SHARED_L2_METADATA_SERVER").ok())
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let shared_l2_protocol = values
            .get("--shared-l2-protocol")
            .cloned()
            .or_else(|| std::env::var("XENGINE_SHARED_L2_PROTOCOL").ok())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "rdma".to_owned());
        let shared_l2_rdma_devices = values
            .get("--shared-l2-rdma-devices")
            .cloned()
            .or_else(|| std::env::var("XENGINE_SHARED_L2_RDMA_DEVICES").ok())
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let shared_l2_local_hostname = values
            .get("--shared-l2-local-hostname")
            .cloned()
            .or_else(|| std::env::var("XENGINE_SHARED_L2_LOCAL_HOSTNAME").ok())
            .map(|s| s.trim().to_owned())
            .unwrap_or_default();
        let shared_l2_segment_mb: u64 = match values.get("--shared-l2-segment-mb") {
            Some(raw) => raw.parse::<u64>().map_err(|_| {
                format!("invalid --shared-l2-segment-mb `{raw}`: expected non-negative integer")
            })?,
            None => match std::env::var("XENGINE_SHARED_L2_SEGMENT_MB") {
                Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<u64>().map_err(|_| {
                    format!(
                        "invalid XENGINE_SHARED_L2_SEGMENT_MB={raw:?}: expected non-negative integer"
                    )
                })?,
                _ => xe_scheduler::DEFAULT_SHARED_L2_SEGMENT_MB,
            },
        };
        let shared_l2_min_pull_tokens: usize = match values.get("--shared-l2-min-pull-tokens") {
            Some(raw) => raw.parse::<usize>().map_err(|_| {
                format!("invalid --shared-l2-min-pull-tokens `{raw}`: expected non-negative integer")
            })?,
            None => match std::env::var("XENGINE_SHARED_L2_MIN_PULL_TOKENS") {
                Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<usize>().map_err(|_| {
                    format!(
                        "invalid XENGINE_SHARED_L2_MIN_PULL_TOKENS={raw:?}: expected non-negative integer"
                    )
                })?,
                _ => xe_scheduler::DEFAULT_SHARED_L2_MIN_PULL_TOKENS,
            },
        };
        let shared_l2_model_key = std::env::var("XENGINE_SHARED_L2_MODEL_KEY")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                format!(
                    "{}:b{}:{}",
                    served_model_name,
                    page_block_tokens,
                    if is_dsv41 { "mla_noswa" } else { "full" }
                )
            });
        let shared_l2 = xe_scheduler::SharedL2Config {
            backend: shared_l2_backend,
            master_addr: shared_l2_master,
            metadata_server: shared_l2_metadata_server,
            protocol: shared_l2_protocol,
            rdma_devices: shared_l2_rdma_devices,
            local_hostname: shared_l2_local_hostname,
            segment_mb: shared_l2_segment_mb,
            local_buffer_mb: xe_scheduler::DEFAULT_SHARED_L2_LOCAL_BUFFER_MB,
            model_key: shared_l2_model_key,
            min_pull_tokens: shared_l2_min_pull_tokens,
            probe_on_miss: !matches!(
                std::env::var("XENGINE_SHARED_L2_PROBE_ON_MISS")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "0" | "false" | "no" | "off"
            ),
            swa_skip_replay_blocks: usize::from(is_dsv41),
        };
        shared_l2.validate().map_err(|err| err.to_string())?;
        let args = Self {
            model_dir,
            served_model_name,
            host: values
                .get("--host")
                .cloned()
                .unwrap_or_else(|| "127.0.0.1".to_owned()),
            port,
            api_key,
            admin_port,
            enable_hot_reload,
            allow_remote_metrics,
            world_size,
            attention_dp_width,
            gpu_memory_utilization,
            max_model_len,
            max_seqs,
            max_step_tokens,
            max_prefill_chunk,
            page_block_tokens,
            num_kv_pages,
            kv_cache_dtype,
            tokenizer_mode,
            enable_prefix_caching,
            apc_gdn_node_tokens,
            apc_eviction_policy,
            kv_events_endpoint,
            kv_events_topic,
            max_waiting_requests,
            drain_timeout: Duration::from_secs(drain_timeout_secs),
            python: values
                .get("--python")
                .cloned()
                .unwrap_or_else(default_python_executable),
            worker_root,
            adaptive_wheel: actual_wheel_path,
            ready_timeout: Duration::from_secs(ready_timeout_secs),
            step_timeout: Duration::from_secs(step_timeout_secs),
            max_mixed_step_tokens: values
                .get("--max-mixed-step-tokens")
                .map(|raw| raw.parse::<usize>())
                .transpose()
                .map_err(|_| "--max-mixed-step-tokens must be an integer".to_owned())?,
            spec_mixed_prefill: values
                .get("--spec-mixed-prefill")
                .is_some_and(|v| v == "true"),
            max_prefill_coalesce_wait_ms: values
                .get("--max-prefill-coalesce-wait-ms")
                .map(|raw| raw.parse::<u64>())
                .transpose()
                .map_err(|_| "--max-prefill-coalesce-wait-ms must be an integer".to_owned())?,
            prefill_policy,
            dram_tier,
            allreduce_blocks: parse_map_number(&values, "--allreduce-blocks", 8u32)?,
            allreduce_threads: parse_map_number(&values, "--allreduce-threads", 256u32)?,
            allreduce_blocks_explicit: values.contains_key("--allreduce-blocks"),
            allreduce_threads_explicit: values.contains_key("--allreduce-threads"),
            speculative,
            swa_kv_pages_env,
            disable_vision,
            backend_env: normalized_backend,
            ep_placement_scope,
            ep_active_extra_replicas,
            shared_l2,
        };
        if is_dsv41
            && let Some(explicit) = args.swa_kv_pages_env
            && explicit > 0
        {
            if args.dram_tier.is_enabled() && args.dram_tier.swa_skip_replay_blocks == 0 {
                return Err(
                    "XENGINE_SWA_KV_PAGES > 0 cannot be combined with --dram-kv-blocks > 0 when XENGINE_DRAM_SKIP_SWA=0"
                        .to_owned(),
                );
            }
            let min_active_swa = 3 * args.max_seqs as usize;
            if explicit <= min_active_swa {
                return Err(format!(
                    "XENGINE_SWA_KV_PAGES ({explicit}) must exceed 3 * max_seqs ({min_active_swa})"
                ));
            }
            let num_kv = args.resolved_num_kv_pages() as usize;
            if explicit >= num_kv {
                return Err(format!(
                    "XENGINE_SWA_KV_PAGES ({explicit}) must be strictly less than resolved num_kv_pages ({num_kv})"
                ));
            }
        }
        let _ = args.resolved_apc_geometry()?;
        Ok(args)
    }

    /// Resolve `(pages_per_prefix_node, num_recurrent_checkpoints)` for Automatic Prefix Caching.
    pub fn resolved_apc_geometry(&self) -> Result<(usize, u32), String> {
        if !self.enable_prefix_caching {
            return Ok((0, 0));
        }
        if is_deepseek_v41_dir(&self.model_dir) {
            if self.page_block_tokens != 128 {
                return Err(format!(
                    "--enable-prefix-caching on deepseek_v41 requires --page-block-tokens 128 (got {})",
                    self.page_block_tokens
                ));
            }
            Ok((1, 0))
        } else if is_hy4_flash_dir(&self.model_dir) {
            Err(
                "--enable-prefix-caching is not supported on hy_v4_flash (decoupled SWA ring + Indexed MLA pools); omit it or pass --no-enable-prefix-caching"
                    .to_owned(),
            )
        } else {
            let gdn_node_tokens = self.apc_gdn_node_tokens;
            if self.page_block_tokens > gdn_node_tokens
                || gdn_node_tokens % self.page_block_tokens != 0
            {
                return Err(format!(
                    "--enable-prefix-caching on hybrid GDN runner requires --page-block-tokens dividing --apc-gdn-node-tokens {gdn_node_tokens} (got {})",
                    self.page_block_tokens
                ));
            }
            let default_ckpts = match self.world_size {
                1 => 63,
                _ => 255,
            };
            let max_ckpts = std::env::var("XENGINE_APC_RECURRENT_CHECKPOINTS")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
                .map(|v| v.clamp(1, 255))
                .unwrap_or(default_ckpts);
            Ok((
                (gdn_node_tokens / self.page_block_tokens) as usize,
                max_ckpts,
            ))
        }
    }

    fn decoupled_swa_default_enabled(&self) -> bool {
        is_deepseek_v41_dir(&self.model_dir)
            && (!self.dram_tier.is_enabled() || self.dram_tier.swa_skip_replay_blocks > 0)
            && self.swa_kv_pages_env != Some(0)
    }

    pub fn resolved_num_kv_pages(&self) -> u32 {
        self.num_kv_pages.unwrap_or_else(|| {
            let base = if is_deepseek_v41_dir(&self.model_dir) {
                if self.world_size <= 4 {
                    if self.decoupled_swa_default_enabled() {
                        2_048.0
                    } else {
                        1_024.0
                    }
                } else if self.decoupled_swa_default_enabled() {
                    10_240.0
                } else if self.speculative.method == SpeculativeMethod::Dspark {
                    2_560.0
                } else {
                    4_096.0
                }
            } else if is_hy4_flash_dir(&self.model_dir) {
                4_096.0
            } else if self
                .backend_env
                .as_deref()
                .is_some_and(|b| matches!(b, "sail" | "ppu"))
            {
                match self.world_size {
                    1 => 4_096.0,
                    2 => {
                        if self.disable_vision {
                            229_376.0
                        } else {
                            196_608.0
                        }
                    }
                    _ => 262_144.0,
                }
            } else {
                let generic = match self.world_size {
                    1 => 4_096.0,
                    2 => 16_384.0,
                    4 => 32_768.0,
                    _ => 49_152.0,
                };
                // A replicated BF16 vision tower (Qwen4/Qwen3.8 ViT, ~0.8 GiB per rank) is
                // resident for the life of the process, so reserve 1/12 of the default KV pool
                // for it. Calibrated on 8-die Ascend 910C Qwen3.8-Flash-Next TP=8: 49,152 pages
                // OOM at 32 concurrent text requests with vision loaded, 45,056 restores the
                // text-only HBM headroom.
                if !self.disable_vision && model_has_vision_tower(&self.model_dir) {
                    generic - generic / VISION_KV_RESERVE_DIVISOR
                } else {
                    generic
                }
            };
            let scaled = (self.gpu_memory_utilization / 0.95) * base;
            (scaled.round() as u32).max(128)
        })
    }

    /// Resolved decoupled SWA 128-token KV page count for DeepSeek-V4.1 (`0` = disabled / uniform).
    pub fn resolved_swa_kv_pages(&self) -> usize {
        if !is_deepseek_v41_dir(&self.model_dir) {
            return 0;
        }
        let num_kv = self.resolved_num_kv_pages() as usize;
        if let Some(explicit) = self.swa_kv_pages_env {
            return if explicit > 0 && explicit < num_kv {
                explicit
            } else {
                0
            };
        }
        if self.dram_tier.is_enabled() && self.dram_tier.swa_skip_replay_blocks == 0 {
            return 0;
        }
        let base_swa = if self.speculative.method == SpeculativeMethod::Dspark {
            1_536.0
        } else {
            2_048.0
        };
        let min_active = 2 * self.max_seqs as usize + 128;
        let scaled = ((self.gpu_memory_utilization / 0.95) * base_swa).round() as usize;
        let swa = scaled.max(min_active);
        if swa < num_kv { swa } else { 0 }
    }

    pub fn resolved_max_pages_per_seq(&self) -> u32 {
        self.max_model_len
            .div_ceil(self.page_block_tokens as usize)
            .max(1) as u32
    }

    pub(super) fn engine_config(&self, cancel_flag: Option<Arc<AtomicBool>>) -> EngineConfig {
        let max_pages_per_seq = self.resolved_max_pages_per_seq();
        let num_kv_pages = self.resolved_num_kv_pages();
        let (_, num_recurrent_checkpoints) = self.resolved_apc_geometry().unwrap_or((0, 0));
        EngineConfig {
            shm_name: unique_shm_name(&self.served_model_name),
            geometry: ShmGeometry {
                world_size: self.world_size,
                max_seqs: self.max_seqs,
                max_step_tokens: self.max_step_tokens,
                max_decoder_rows: self.max_step_tokens,
                max_pages_per_seq,
                page_block_tokens: self.page_block_tokens,
                spec_verify_width: if self.speculative.enabled() {
                    self.speculative.num_speculative_tokens as u32 + 1
                } else {
                    6
                },
            },
            max_prefill_chunk: self.max_prefill_chunk,
            steps: 1,
            token_counts: vec![1],
            speculative: self.speculative.clone(),
            launch: WorkerLaunchConfig {
                python_executable: PathBuf::from(&self.python),
                worker_root: self.worker_root.clone(),
                adaptive_wheel: self.adaptive_wheel.clone(),
                hidden_size: 5120,
                output_features: 129_280,
                router_experts: 384,
                router_top_k: 6,
                allreduce_blocks: self.allreduce_blocks,
                allreduce_threads: self.allreduce_threads,
                allreduce_blocks_explicit: self.allreduce_blocks_explicit,
                allreduce_threads_explicit: self.allreduce_threads_explicit,
                model_dir: Some(self.model_dir.clone()),
                num_kv_pages,
                num_recurrent_checkpoints,
                dram_kv_blocks: self.dram_tier.num_dram_blocks,
                swa_kv_pages: self.resolved_swa_kv_pages(),
                kv_calibration: (self.num_kv_pages.is_none()
                    && is_deepseek_v41_dir(&self.model_dir)
                    && matches!(
                        self.backend_env.as_deref(),
                        None | Some("auto" | "cuda" | "sm120")
                    ))
                .then_some(xe_scheduler::KvCalibration {
                    utilization: self.gpu_memory_utilization,
                    auto_swa: self.swa_kv_pages_env.is_none(),
                }),
                max_model_len: Some(self.max_model_len),
                disable_vision: self.disable_vision,
                ep_placement_scope: self.ep_placement_scope.clone(),
                ep_active_extra_replicas: self.ep_active_extra_replicas,
                shared_l2: self.shared_l2.clone(),
                attention_dp_width: self.attention_dp_width,
                cancel_flag,
            },
            ready_timeout: self.ready_timeout,
            step_timeout: self.step_timeout,
            heartbeat_timeout: DEFAULT_HEARTBEAT_TIMEOUT,
        }
    }
}

pub(super) fn is_deepseek_v41_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| kind == "deepseek_v41")
}

pub(super) fn is_qwen35_moe_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| kind == "qwen3_5_moe")
}

pub(super) fn is_qwen4_exp_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| xe_tokenizer::is_qwen4_model_type(&kind))
}

/// Whether `model_dir` is a Qwen4 checkpoint declaring MTP layers in `config.json`
/// and (when a safetensors weight index is present) containing MTP fusion weights.
pub(super) fn model_has_qwen4_mtp(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    let Some(value) = std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    else {
        return false;
    };
    let is_qwen4 = value
        .get("model_type")
        .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
        .and_then(Value::as_str)
        .is_some_and(xe_tokenizer::is_qwen4_model_type);
    if !is_qwen4 {
        return false;
    }
    let mtp_layers = value
        .get("mtp_num_hidden_layers")
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("mtp_num_hidden_layers"))
        })
        .or_else(|| value.get("mtp").and_then(|m| m.get("num_hidden_layers")))
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("mtp"))
                .and_then(|m| m.get("num_hidden_layers"))
        })
        .and_then(Value::as_u64)
        .unwrap_or(0);
    if mtp_layers == 0 {
        return false;
    }
    for index_name in [
        "model.safetensors.index.json",
        "quant_model_weights.safetensors.index.json",
    ] {
        let index_path = model_dir.join(index_name);
        if index_path.is_file() {
            return std::fs::read_to_string(&index_path)
                .ok()
                .is_some_and(|raw| raw.contains("\"mtp.pre_fc_norm_embedding.weight\""));
        }
    }
    true
}

pub(super) fn is_qwen4_nvfp4_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    let Some(value) = std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
    else {
        return false;
    };
    let is_qwen4 = value
        .get("model_type")
        .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
        .and_then(|kind| kind.as_str())
        .is_some_and(xe_tokenizer::is_qwen4_model_type);
    if !is_qwen4 {
        return false;
    }
    let Some(qc) = value
        .get("quantization_config")
        .or_else(|| {
            value
                .get("text_config")
                .and_then(|tc| tc.get("quantization_config"))
        })
        .and_then(Value::as_object)
    else {
        return false;
    };
    if qc
        .get("quant_algo")
        .and_then(Value::as_str)
        .is_some_and(|algo| algo.eq_ignore_ascii_case("NVFP4"))
    {
        return true;
    }
    if qc
        .get("quantized_layers")
        .and_then(Value::as_object)
        .is_some_and(|layers| {
            layers.values().any(|entry| {
                entry
                    .get("quant_algo")
                    .and_then(Value::as_str)
                    .is_some_and(|algo| algo.eq_ignore_ascii_case("NVFP4"))
            })
        })
    {
        return true;
    }
    qc.get("config_groups")
        .and_then(Value::as_object)
        .is_some_and(|groups| {
            groups.values().any(|group| {
                group
                    .get("weights")
                    .and_then(Value::as_object)
                    .is_some_and(|w| {
                        w.get("num_bits").and_then(Value::as_u64) == Some(4)
                            && w.get("type")
                                .and_then(Value::as_str)
                                .is_some_and(|t| t.eq_ignore_ascii_case("float"))
                    })
            })
        })
}

pub(super) fn is_hy4_flash_dir(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("model_type")
                .or_else(|| value.get("text_config").and_then(|tc| tc.get("model_type")))
                .and_then(|kind| kind.as_str())
                .map(str::to_owned)
        })
        .is_some_and(|kind| xe_tokenizer::is_hy4_flash_model_type(&kind))
}

/// Fraction (1/N) of the generic default KV page pool reserved for a resident vision tower.
pub(super) const VISION_KV_RESERVE_DIVISOR: f64 = 12.0;

/// Whether `config.json` declares a non-empty top-level `vision_config` (and is not marked
/// `language_model_only`), mirroring the worker's `Qwen4VisionConfig.from_model_dir` gate, i.e.
/// the worker will load a resident vision tower unless vision is disabled.
pub(super) fn model_has_vision_tower(model_dir: &Path) -> bool {
    let config = model_dir.join("config.json");
    std::fs::read_to_string(config)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .is_some_and(|value| {
            let lm_only = value
                .get("language_model_only")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let has_vc = value
                .get("vision_config")
                .and_then(Value::as_object)
                .is_some_and(|obj| !obj.is_empty());
            has_vc && !lm_only
        })
}

pub(crate) use xe_scheduler::{
    host_has_ascend_950_npu, host_has_ascend_npu, resolve_ascend_attention_dp_width,
    resolve_runtime_backend, validate_ascend_attention_dp_width_for_model,
};

pub(super) fn unique_shm_name(label: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or(0);
    let safe: String = label
        .chars()
        .take(16)
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect();
    format!("xengine_srv_{safe}_{}_{nanos:x}", std::process::id())
}
