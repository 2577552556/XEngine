// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

use super::*;
use std::io::{Read, Write};
use std::net::TcpStream;

const TINY_TOKENIZER: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "[UNK]": 0, "hello": 1, "world": 2, "!": 3, "hi": 4, "Capital": 5, "France": 6, "?": 7,
          "<think>": 8, "</think>": 9, "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
          "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14
        },
        "unk_token": "[UNK]"
      }
    }"#;

struct TempModelDir(PathBuf);

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_tokenizer() -> Tokenizer {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_tok_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    std::fs::write(dir.0.join("tokenizer.json"), TINY_TOKENIZER).expect("write tokenizer");
    Tokenizer::from_model_dir(&dir.0).expect("load tiny tokenizer")
}

fn test_state(phase: EngineState, handle: Option<ServeLoopHandle>) -> Arc<AppState> {
    let phase_arc = if let Some(ref h) = handle {
        h.set_state(phase);
        h.state_arc()
    } else {
        Arc::new(AtomicU8::new(phase as u8))
    };
    Arc::new(AppState {
        phase: phase_arc,
        handle: Mutex::new(handle),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    })
}

async fn spawn_server(state: Arc<AppState>) -> SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let address = listener.local_addr().expect("addr");
    tokio::spawn(async move {
        let svc = router(state).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(listener, svc).await;
    });
    address
}

fn http(
    address: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    headers: &[(&str, &str)],
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(address).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("timeout");
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n");
    for (name, value) in headers {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    if let Some(body) = body {
        request.push_str("Content-Type: application/json\r\n");
        request.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    request.push_str("\r\n");
    if let Some(body) = body {
        request.push_str(body);
    }
    stream.write_all(request.as_bytes()).expect("write");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read");
    let text = String::from_utf8_lossy(&raw).into_owned();
    let status = text
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    (status, head.to_owned(), body.to_owned())
}

fn chat_body(content: &str, stream: bool, extra: &str) -> String {
    format!(r#"{{"messages":[{{"role":"user","content":"{content}"}}],"stream":{stream}{extra}}}"#)
}

#[test]
fn cli_parser_enforces_nebula_contract_flags_and_model_defaults() {
    let parse = |items: &[&str]| {
        let raw: Vec<String> = items.iter().copied().map(str::to_owned).collect();
        ServeArgs::parse_with_runtime_env(&raw, None, None, None, None, None)
    };
    assert!(parse(&["--model-dir"]).is_err(), "missing value must fail");
    assert!(
        parse(&["--model-dir", "/tmp/m", "--page-block-tokens", "0"]).is_err(),
        "zero page_block_tokens must fail"
    );
    assert!(
        parse(&["--model-dir", "/tmp/m", "--page-block-tokens", "24"]).is_err(),
        "hybrid APC requires page_block_tokens dividing apc_gdn_node_tokens"
    );
    assert!(
        parse(&["--model-dir", "/tmp/m", "--apc-gdn-node-tokens", "96"]).is_err(),
        "apc_gdn_node_tokens must be 64 or 128"
    );
    assert!(
        parse(&["--model-dir", "/tmp/m", "--world-size", "32"]).is_err(),
        "world_size > 16 must fail"
    );
    assert!(
        parse(&["--model-dir", "/tmp/qwen35", "--kv-cache-dtype", "fp8",]).is_err(),
        "fp8 kv_cache_dtype must fail loudly on BF16 model runner"
    );
    let default_apc = parse(&["--model-dir", "/tmp/qwen35"]).expect("default qwen args");
    assert!(default_apc.enable_prefix_caching);
    assert_eq!(default_apc.apc_gdn_node_tokens, 128);
    assert_eq!(default_apc.resolved_apc_geometry().expect("apc"), (8, 255));
    let apc_64 = parse(&["--model-dir", "/tmp/qwen35", "--apc-gdn-node-tokens", "64"])
        .expect("64-token hybrid GDN APC");
    assert_eq!(apc_64.resolved_apc_geometry().expect("apc64"), (4, 255));
    let apc_512 = parse(&["--model-dir", "/tmp/qwen35", "--apc-gdn-node-tokens", "512"])
        .expect("512-token hybrid GDN APC");
    assert_eq!(apc_512.resolved_apc_geometry().expect("apc512"), (32, 255));
    let apc_64k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "65536"])
        .expect("64k auto apc node tokens");
    assert_eq!(apc_64k.apc_gdn_node_tokens, 256);
    assert_eq!(apc_64k.resolved_apc_geometry().expect("apc64k"), (16, 255));
    let apc_128k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "131072"])
        .expect("128k auto apc node tokens");
    assert_eq!(apc_128k.apc_gdn_node_tokens, 512);
    assert_eq!(
        apc_128k.resolved_apc_geometry().expect("apc128k"),
        (32, 255)
    );
    let apc_256k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "262144"])
        .expect("256k auto apc node tokens");
    assert_eq!(apc_256k.apc_gdn_node_tokens, 1024);
    assert_eq!(
        apc_256k.resolved_apc_geometry().expect("apc256k"),
        (64, 255)
    );
    let apc_512k = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "524288"])
        .expect("512k auto apc node tokens");
    assert_eq!(apc_512k.apc_gdn_node_tokens, 2048);
    assert_eq!(
        apc_512k.resolved_apc_geometry().expect("apc512k"),
        (128, 255)
    );
    let apc_1m = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "1048576"])
        .expect("1m auto apc node tokens");
    assert_eq!(apc_1m.apc_gdn_node_tokens, 4096);
    assert_eq!(apc_1m.resolved_apc_geometry().expect("apc1m"), (256, 255));
    let apc_2m = parse(&["--model-dir", "/tmp/qwen35", "--max-model-len", "2097152"])
        .expect("2m auto apc node tokens");
    assert_eq!(apc_2m.apc_gdn_node_tokens, 8192);
    assert_eq!(apc_2m.resolved_apc_geometry().expect("apc2m"), (512, 255));
    let apc_128k_explicit = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--max-model-len",
        "131072",
        "--apc-gdn-node-tokens",
        "128",
    ])
    .expect("128k explicit apc node tokens");
    assert_eq!(apc_128k_explicit.apc_gdn_node_tokens, 128);
    let with_kv_events = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--kv-events-endpoint",
        "tcp://127.0.0.1:5557",
        "--kv-events-topic",
        "qwen35/0",
    ])
    .expect("kv events flags");
    assert_eq!(
        with_kv_events.kv_events_endpoint.as_deref(),
        Some("tcp://127.0.0.1:5557")
    );
    assert_eq!(with_kv_events.kv_events_topic.as_deref(), Some("qwen35/0"));
    assert_eq!(
        default_apc
            .engine_config(None)
            .launch
            .num_recurrent_checkpoints,
        255
    );

    let ok = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--enable-prefix-caching",
        "--no-enable-prefix-caching",
        "--kv-cache-dtype",
        "bf16",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.95",
    ])
    .expect("valid qwen args");
    assert!(!ok.enable_prefix_caching);
    assert_eq!(ok.resolved_apc_geometry().expect("disabled apc"), (0, 0));
    assert_eq!(ok.page_block_tokens, 16);
    assert_eq!(ok.resolved_num_kv_pages(), 49_152);
    assert_eq!(ok.resolved_swa_kv_pages(), 0);
    assert_eq!(ok.engine_config(None).launch.swa_kv_pages, 0);
    assert_eq!(ok.engine_config(None).launch.max_model_len, Some(16_384));
    assert_eq!(ok.engine_config(None).launch.num_recurrent_checkpoints, 0);

    let reenabled = parse(&[
        "--model-dir",
        "/tmp/qwen35",
        "--no-enable-prefix-caching",
        "--enable-prefix-caching",
    ])
    .expect("last flag wins");
    assert!(reenabled.enable_prefix_caching);

    let dsv41_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_dsv41_cfg_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dsv41_dir.0).expect("dsv41 temp dir");
    std::fs::write(
        dsv41_dir.0.join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .expect("write dsv41 config");
    let dsv41_path = dsv41_dir.0.to_str().expect("utf8 path");
    assert!(
        parse(&["--model-dir", dsv41_path, "--kv-cache-dtype", "bf16"]).is_err(),
        "bf16 kv_cache_dtype must fail loudly on deepseek_v41 runner"
    );
    assert!(
        parse(&["--model-dir", dsv41_path, "--page-block-tokens", "64"]).is_err(),
        "deepseek_v41 APC requires 128-token pages"
    );
    let dsv41_ok =
        parse(&["--model-dir", dsv41_path, "--kv-cache-dtype", "fp8"]).expect("dsv41 fp8 ok");
    assert!(dsv41_ok.enable_prefix_caching);
    assert_eq!(dsv41_ok.page_block_tokens, 128);
    assert_eq!(dsv41_ok.resolved_apc_geometry().expect("dsv41 apc"), (1, 0));
    let auto = dsv41_ok
        .engine_config(None)
        .launch
        .kv_calibration
        .expect("auto KV");
    assert!(auto.auto_swa);
    assert_eq!(auto.utilization, dsv41_ok.gpu_memory_utilization);
    assert_eq!(dsv41_ok.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_ok.resolved_swa_kv_pages(), 2_048);
    assert_eq!(dsv41_ok.engine_config(None).launch.swa_kv_pages, 2_048);
    let dsv41_small =
        parse(&["--model-dir", dsv41_path, "--num-kv-pages", "1024"]).expect("dsv41 small kv ok");
    assert!(
        dsv41_small
            .engine_config(None)
            .launch
            .kv_calibration
            .is_none()
    );
    assert_eq!(dsv41_small.resolved_num_kv_pages(), 1_024);
    assert_eq!(dsv41_small.resolved_swa_kv_pages(), 0);
    let dsv41_dram =
        parse(&["--model-dir", dsv41_path, "--dram-kv-blocks", "1024"]).expect("dsv41 dram ok");
    assert_eq!(dsv41_dram.dram_tier.swa_skip_replay_blocks, 1);
    assert_eq!(dsv41_dram.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_dram.resolved_swa_kv_pages(), 2_048);
    let dsv41_dspark = parse(&[
        "--model-dir",
        dsv41_path,
        "--speculative-method",
        "dspark",
        "--num-speculative-tokens",
        "5",
        "--max-consecutive-prefills",
        "0",
    ])
    .expect("dsv41 dspark ok");
    assert_eq!(dsv41_dspark.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_dspark.resolved_swa_kv_pages(), 1_536);
    assert_eq!(dsv41_dspark.prefill_policy.max_consecutive_prefills, 0);
    let parse_backend = |argv: &[&str], backend: Option<&str>| {
        let raw: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        ServeArgs::parse_with_runtime_env(&raw, None, None, None, None, backend)
    };
    let dsv41_cuda_dspark = parse_backend(
        &[
            "--model-dir",
            dsv41_path,
            "--speculative-method",
            "dspark",
            "--num-speculative-tokens",
            "5",
        ],
        None,
    )
    .expect("dsv41 non-ascend dspark ok");
    assert_eq!(dsv41_cuda_dspark.speculative.max_spec_batch_size, 12);
    let dsv41_ascend_dspark = parse_backend(
        &[
            "--model-dir",
            dsv41_path,
            "--speculative-method",
            "dspark",
            "--num-speculative-tokens",
            "4",
        ],
        Some("ascend"),
    )
    .expect("dsv41 ascend dspark ok");
    assert_eq!(
        dsv41_ascend_dspark.speculative.max_spec_batch_size, 0,
        "Ascend 910C DSpark must default max_spec_batch_size to 0 (uncapped)"
    );
    let dsv41_ascend_explicit = parse_backend(
        &[
            "--model-dir",
            dsv41_path,
            "--speculative-method",
            "dspark",
            "--max-spec-batch-size",
            "16",
        ],
        Some("ascend"),
    )
    .expect("dsv41 ascend explicit max_spec_batch_size ok");
    assert_eq!(dsv41_ascend_explicit.speculative.max_spec_batch_size, 16);

    // SM120 / CUDA Qwen4 NVFP4 TP8 MTP-3 defaults max_spec_batch_size to 2 (keeps 2*4=8 verify
    // rows inside b12x direct_micro), while explicit `--max-spec-batch-size 0`, non-NVFP4,
    // non-TP8, non-MTP-3, and Ascend/SAIL stay uncapped (0).
    let qwen4_nvfp4_dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_qwen4_nvfp4_mtp_cap_{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&qwen4_nvfp4_dir.0).expect("create qwen4 nvfp4 temp dir");
    std::fs::write(
        qwen4_nvfp4_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","quantization_config":{"quant_method":"modelopt","quant_algo":"MIXED_PRECISION","quantized_layers":{"model.language_model.layers.0.mlp.experts":{"quant_algo":"NVFP4","group_size":16}}},"text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48}}"#,
    )
    .expect("write qwen4 nvfp4 config");
    let qwen4_nvfp4_path = qwen4_nvfp4_dir.0.to_str().expect("utf8 qwen4 nvfp4 path");
    let qwen4_sm120_tp8_mtp3 = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 tp8 mtp3 ok");
    assert_eq!(qwen4_sm120_tp8_mtp3.speculative.num_speculative_tokens, 3);
    assert_eq!(qwen4_sm120_tp8_mtp3.speculative.max_spec_batch_size, 2);
    let qwen4_sm120_uncapped = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
            "--max-spec-batch-size",
            "0",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 mtp uncapped ok");
    assert_eq!(qwen4_sm120_uncapped.speculative.max_spec_batch_size, 0);
    let qwen4_sm120_tp4_mtp3 = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "4",
            "--speculative-method",
            "mtp",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 tp4 mtp3 ok");
    assert_eq!(qwen4_sm120_tp4_mtp3.speculative.max_spec_batch_size, 0);
    let qwen4_sm120_tp8_mtp2 = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "2",
        ],
        Some("sm120"),
    )
    .expect("qwen4 sm120 tp8 mtp2 ok");
    assert_eq!(qwen4_sm120_tp8_mtp2.speculative.max_spec_batch_size, 0);
    let qwen4_sail_mtp = parse_backend(
        &[
            "--model-dir",
            qwen4_nvfp4_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
        ],
        Some("sail"),
    )
    .expect("qwen4 sail mtp ok");
    assert_eq!(qwen4_sail_mtp.speculative.max_spec_batch_size, 0);

    let qwen4_bf16_dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_qwen4_bf16_mtp_cap_{}",
        std::process::id()
    )));
    std::fs::create_dir_all(&qwen4_bf16_dir.0).expect("create qwen4 bf16 temp dir");
    std::fs::write(
        qwen4_bf16_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","hidden_size":2560,"num_hidden_layers":48}}"#,
    )
    .expect("write qwen4 bf16 config");
    let qwen4_bf16_path = qwen4_bf16_dir.0.to_str().expect("utf8 qwen4 bf16 path");
    let qwen4_bf16_tp8_mtp3 = parse_backend(
        &[
            "--model-dir",
            qwen4_bf16_path,
            "--world-size",
            "8",
            "--speculative-method",
            "mtp",
        ],
        Some("sm120"),
    )
    .expect("qwen4 bf16 sm120 tp8 mtp3 ok");
    assert_eq!(qwen4_bf16_tp8_mtp3.speculative.max_spec_batch_size, 0);
    assert_eq!(
        cli::resolve_runtime_backend(None, true).as_deref(),
        Some("ascend")
    );
    assert_eq!(
        cli::resolve_runtime_backend(Some("auto"), true).as_deref(),
        Some("ascend")
    );
    assert_eq!(
        cli::resolve_runtime_backend(Some("cuda"), true).as_deref(),
        Some("cuda")
    );
    assert_eq!(cli::resolve_runtime_backend(None, false), None);
    assert!(
        parse(&[
            "--model-dir",
            dsv41_path,
            "--max-consecutive-prefills",
            "abc"
        ])
        .is_err()
    );

    let parse_with_swa_env = |argv: &[&str], swa_env: Option<&str>| {
        let raw: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        ServeArgs::parse_with_all_env(&raw, None, None, swa_env)
    };
    let dsv41_swa_zero = parse_with_swa_env(&["--model-dir", dsv41_path], Some("0"))
        .expect("XENGINE_SWA_KV_PAGES=0 disables decoupled SWA");
    assert_eq!(dsv41_swa_zero.resolved_num_kv_pages(), 4_096);
    assert_eq!(dsv41_swa_zero.resolved_swa_kv_pages(), 0);
    assert_eq!(dsv41_swa_zero.engine_config(None).launch.swa_kv_pages, 0);

    let dsv41_dspark_swa_zero = parse_with_swa_env(
        &["--model-dir", dsv41_path, "--speculative-method", "dspark"],
        Some("0"),
    )
    .expect("XENGINE_SWA_KV_PAGES=0 with dspark");
    assert_eq!(dsv41_dspark_swa_zero.resolved_num_kv_pages(), 2_560);
    assert_eq!(dsv41_dspark_swa_zero.resolved_swa_kv_pages(), 0);

    let dsv41_swa_1024 = parse_with_swa_env(&["--model-dir", dsv41_path], Some("1024"))
        .expect("XENGINE_SWA_KV_PAGES=1024 ok");
    assert_eq!(dsv41_swa_1024.resolved_num_kv_pages(), 10_240);
    assert_eq!(dsv41_swa_1024.resolved_swa_kv_pages(), 1_024);

    let dsv41_scaled = parse(&[
        "--model-dir",
        dsv41_path,
        "--gpu-memory-utilization",
        "0.5",
        "--max-seqs",
        "128",
    ])
    .expect("dsv41 scaled ok");
    // 0.5 / 0.95 * 2048 = 1078 > min_active = 2 * 128 + 128 = 384
    assert_eq!(dsv41_scaled.resolved_swa_kv_pages(), 1_078);
    let dsv41_clamped = parse(&[
        "--model-dir",
        dsv41_path,
        "--gpu-memory-utilization",
        "0.15",
        "--max-seqs",
        "128",
    ])
    .expect("dsv41 min_active clamp ok");
    // 0.15 / 0.95 * 2048 = 323 < min_active = 384
    assert_eq!(dsv41_clamped.resolved_swa_kv_pages(), 384);

    for bad_env in ["abc", "-1", "256", "10240", "12000"] {
        assert!(
            parse_with_swa_env(&["--model-dir", dsv41_path], Some(bad_env)).is_err(),
            "XENGINE_SWA_KV_PAGES={bad_env:?} must fail loudly"
        );
    }
    let dsv41_swa_and_dram = parse_with_swa_env(
        &["--model-dir", dsv41_path, "--dram-kv-blocks", "1024"],
        Some("1024"),
    )
    .expect("XENGINE_SWA_KV_PAGES > 0 coexists with --dram-kv-blocks > 0 under SWA-skip L2");
    assert_eq!(dsv41_swa_and_dram.resolved_swa_kv_pages(), 1024);
    assert_eq!(dsv41_swa_and_dram.dram_tier.swa_skip_replay_blocks, 1);

    // Issue #196: Qwen4 enables real hybrid-GDN APC (8 pages/node, 255 recurrent checkpoints)
    // and never silently accepts `--enable-prefix-caching` only to turn it off.
    let qwen4_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_apc_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen4_dir.0).expect("qwen4 temp dir");
    std::fs::write(
        qwen4_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .expect("write qwen4 config");
    let qwen4_path = qwen4_dir.0.to_str().expect("utf8 path");
    let qwen4_apc =
        parse(&["--model-dir", qwen4_path, "--enable-prefix-caching"]).expect("qwen4 apc ok");
    assert!(qwen4_apc.enable_prefix_caching);
    assert_eq!(
        qwen4_apc.resolved_apc_geometry().expect("qwen4 apc"),
        (8, 255)
    );
    assert_eq!(
        qwen4_apc
            .engine_config(None)
            .launch
            .num_recurrent_checkpoints,
        255
    );
    let qwen4_tp1 = parse(&[
        "--model-dir",
        qwen4_path,
        "--world-size",
        "1",
        "--enable-prefix-caching",
    ])
    .expect("qwen4 tp1 ok");
    assert_eq!(
        qwen4_tp1.resolved_apc_geometry().expect("qwen4 tp1 apc"),
        (8, 63)
    );
    assert_eq!(qwen4_tp1.resolved_num_kv_pages(), 4_096);
    let qwen4_tp2_128k = parse(&[
        "--model-dir",
        qwen4_path,
        "--world-size",
        "2",
        "--max-model-len",
        "131072",
        "--enable-prefix-caching",
    ])
    .expect("qwen4 tp2 128k ok");
    assert_eq!(
        qwen4_tp2_128k
            .resolved_apc_geometry()
            .expect("qwen4 tp2 128k apc"),
        (32, 255)
    );
    // SAIL backend scales default KV pool to match 96 GiB PPU-ZW810E headroom,
    // and `--disable-vision` / `XENGINE_DISABLE_VISION` unlocks extra TP=2 pages.
    let parse_sail = |args: &[&str], env_disable_vision: Option<bool>| {
        let raw: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
        ServeArgs::parse_with_runtime_env(&raw, None, None, None, env_disable_vision, Some("sail"))
    };
    let sail_tp2 =
        parse_sail(&["--model-dir", qwen4_path, "--world-size", "2"], None).expect("sail tp2 ok");
    assert!(!sail_tp2.disable_vision);
    assert_eq!(sail_tp2.resolved_num_kv_pages(), 196_608);
    assert!(!sail_tp2.engine_config(None).launch.disable_vision);

    let sail_tp2_novis = parse_sail(
        &[
            "--model-dir",
            qwen4_path,
            "--world-size",
            "2",
            "--disable-vision",
        ],
        None,
    )
    .expect("sail tp2 --disable-vision ok");
    assert!(sail_tp2_novis.disable_vision);
    assert_eq!(sail_tp2_novis.resolved_num_kv_pages(), 229_376);
    assert!(sail_tp2_novis.engine_config(None).launch.disable_vision);

    let sail_tp2_env_novis = parse_sail(
        &["--model-dir", qwen4_path, "--world-size", "2"],
        Some(true),
    )
    .expect("sail tp2 env disable vision ok");
    assert!(sail_tp2_env_novis.disable_vision);
    assert_eq!(sail_tp2_env_novis.resolved_num_kv_pages(), 229_376);

    let sail_tp2_cli_re_enable = parse_sail(
        &[
            "--model-dir",
            qwen4_path,
            "--world-size",
            "2",
            "--no-disable-vision",
        ],
        Some(true),
    )
    .expect("sail tp2 --no-disable-vision ok");
    assert!(!sail_tp2_cli_re_enable.disable_vision);
    assert_eq!(sail_tp2_cli_re_enable.resolved_num_kv_pages(), 196_608);

    let sail_tp4 =
        parse_sail(&["--model-dir", qwen4_path, "--world-size", "4"], None).expect("sail tp4 ok");
    assert_eq!(sail_tp4.resolved_num_kv_pages(), 262_144);
    let sail_tp8 =
        parse_sail(&["--model-dir", qwen4_path, "--world-size", "8"], None).expect("sail tp8 ok");
    assert_eq!(sail_tp8.resolved_num_kv_pages(), 262_144);
    let qwen4_no_apc =
        parse(&["--model-dir", qwen4_path, "--no-enable-prefix-caching"]).expect("qwen4 no-apc");
    assert!(!qwen4_no_apc.enable_prefix_caching);
    assert_eq!(
        qwen4_no_apc.resolved_apc_geometry().expect("qwen4 no-apc"),
        (0, 0)
    );
    assert_eq!(
        qwen4_no_apc
            .engine_config(None)
            .launch
            .num_recurrent_checkpoints,
        0
    );

    // Resident vision tower (non-SAIL generic default, e.g. Ascend/SM120 Qwen4): reserve 1/12
    // of the default KV pool so high-concurrency text traffic keeps text-only HBM headroom.
    // Calibrated on 8-die Ascend 910C Qwen3.8-Flash-Next TP=8 (49,152 OOM at c32, 45,056 fits).
    let qwen4_vis_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_vis_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen4_vis_dir.0).expect("qwen4 vision temp dir");
    std::fs::write(
        qwen4_vis_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","vision_config":{"model_type":"qwen4_moe_vision","depth":27}}"#,
    )
    .expect("write qwen4 vision config");
    let qwen4_vis_path = qwen4_vis_dir.0.to_str().expect("utf8 path");
    assert!(cli::model_has_vision_tower(&qwen4_vis_dir.0));
    assert!(!cli::model_has_vision_tower(&qwen4_dir.0));

    let qwen4_vis_tp8 = parse(&["--model-dir", qwen4_vis_path]).expect("qwen4 vision tp8 ok");
    assert!(!qwen4_vis_tp8.disable_vision);
    assert_eq!(qwen4_vis_tp8.resolved_num_kv_pages(), 45_056);
    let qwen4_vis_tp2 =
        parse(&["--model-dir", qwen4_vis_path, "--world-size", "2"]).expect("qwen4 vision tp2 ok");
    assert_eq!(qwen4_vis_tp2.resolved_num_kv_pages(), 15_019);
    let qwen4_vis_scaled = parse(&[
        "--model-dir",
        qwen4_vis_path,
        "--gpu-memory-utilization",
        "0.5",
    ])
    .expect("qwen4 vision scaled ok");
    // 0.5 / 0.95 * 45056 = 23713.7
    assert_eq!(qwen4_vis_scaled.resolved_num_kv_pages(), 23_714);
    let qwen4_vis_explicit = parse(&["--model-dir", qwen4_vis_path, "--num-kv-pages", "49152"])
        .expect("qwen4 vision explicit pages ok");
    assert_eq!(qwen4_vis_explicit.resolved_num_kv_pages(), 49_152);

    let qwen4_vis_cli_off = parse(&["--model-dir", qwen4_vis_path, "--disable-vision"])
        .expect("qwen4 --disable-vision ok");
    assert!(qwen4_vis_cli_off.disable_vision);
    assert_eq!(qwen4_vis_cli_off.resolved_num_kv_pages(), 49_152);
    let qwen4_vis_env_off = ServeArgs::parse_with_runtime_env(
        &["--model-dir".to_owned(), qwen4_vis_path.to_owned()],
        None,
        None,
        None,
        Some(true),
        None,
    )
    .expect("qwen4 XENGINE_DISABLE_VISION ok");
    assert!(qwen4_vis_env_off.disable_vision);
    assert_eq!(qwen4_vis_env_off.resolved_num_kv_pages(), 49_152);

    let qwen4_lm_only_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_lm_only_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen4_lm_only_dir.0).expect("qwen4 lm-only temp dir");
    std::fs::write(
        qwen4_lm_only_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_moe","language_model_only":true,"vision_config":{"depth":27}}"#,
    )
    .expect("write qwen4 lm-only config");
    assert!(!cli::model_has_vision_tower(&qwen4_lm_only_dir.0));
    let qwen4_lm_only = parse(&[
        "--model-dir",
        qwen4_lm_only_dir.0.to_str().expect("utf8 path"),
    ])
    .expect("qwen4 lm-only ok");
    assert_eq!(qwen4_lm_only.resolved_num_kv_pages(), 49_152);

    // Unsupported APC model (`hy_v4_flash`): omitted flag resolves honestly to false,
    // while explicit `--enable-prefix-caching` fails fast instead of silently disabling.
    let hy4_dir =
        TempModelDir(std::env::temp_dir().join(format!("xengine_hy4_apc_{}", std::process::id())));
    std::fs::create_dir_all(&hy4_dir.0).expect("hy4 temp dir");
    std::fs::write(
        hy4_dir.0.join("config.json"),
        r#"{"model_type":"hy_v4_flash"}"#,
    )
    .expect("write hy4 config");
    let hy4_path = hy4_dir.0.to_str().expect("utf8 path");
    let hy4_default = parse(&["--model-dir", hy4_path]).expect("hy4 default ok");
    assert!(!hy4_default.enable_prefix_caching);
    assert_eq!(
        hy4_default.resolved_apc_geometry().expect("hy4 default"),
        (0, 0)
    );
    assert!(
        parse(&["--model-dir", hy4_path, "--enable-prefix-caching"]).is_err(),
        "explicit --enable-prefix-caching on hy_v4_flash must fail loudly"
    );

    // Hygon DCU backend: non-Qwen4 models (e.g. Qwen3.5) keep APC & speculative decoding
    // fail-stop, while Qwen4-35B-A3B supports verified Hybrid APC + adaptive MTP-1/2/3.
    let dcu_default = parse_backend(&["--model-dir", "/tmp/m"], Some("dcu")).expect("dcu ok");
    assert!(!dcu_default.enable_prefix_caching);
    assert_eq!(
        dcu_default.resolved_apc_geometry().expect("dcu default"),
        (0, 0)
    );
    assert!(
        parse_backend(
            &["--model-dir", "/tmp/m", "--enable-prefix-caching"],
            Some("dcu"),
        )
        .is_err(),
        "explicit --enable-prefix-caching on non-Qwen4 dcu must fail loudly"
    );
    assert!(
        parse_backend(
            &[
                "--model-dir",
                "/tmp/m",
                "--speculative-method",
                "mtp",
                "--num-speculative-tokens",
                "3",
            ],
            Some("dcu"),
        )
        .is_err(),
        "explicit --speculative-method mtp on non-Qwen4 dcu must fail loudly"
    );

    let dcu_q4_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_dcu_q4_cli_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dcu_q4_dir.0).expect("dcu q4 temp dir");
    std::fs::write(
        dcu_q4_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_moe","num_hidden_layers":40,"text_config":{"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}}"#,
    )
    .expect("write dcu q4 config");
    let dcu_q4_path = dcu_q4_dir.0.to_str().expect("utf8 path");
    let dcu_q4_apc_mtp = parse_backend(
        &[
            "--model-dir",
            dcu_q4_path,
            "--enable-prefix-caching",
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--max-spec-batch-size",
            "8",
        ],
        Some("dcu"),
    )
    .expect("qwen4 dcu supports Hybrid APC and adaptive MTP");

    let ascend_q4_apc_mtp = parse_backend(
        &[
            "--model-dir",
            dcu_q4_path,
            "--world-size",
            "8",
            "--enable-prefix-caching",
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "1",
        ],
        Some("ascend"),
    )
    .expect("qwen4 ascend supports Hybrid APC and MTP");
    assert!(ascend_q4_apc_mtp.enable_prefix_caching);
    assert_eq!(
        ascend_q4_apc_mtp
            .resolved_apc_geometry()
            .expect("qwen4 ascend apc"),
        (8, 255)
    );
    let ascend_q4_default_apc = parse_backend(
        &["--model-dir", dcu_q4_path, "--world-size", "8"],
        Some("ascend"),
    )
    .expect("qwen4 ascend default apc");
    assert!(ascend_q4_default_apc.enable_prefix_caching);
    assert_eq!(
        ascend_q4_default_apc.speculative.method,
        SpeculativeMethod::None,
        "qwen4 checkpoint without MTP config stays non-speculative by default"
    );

    // Qwen4 checkpoints with MTP config + ModelSlim index auto-enable MTP-3 on Ascend,
    // while explicit `--speculative-method none`, non-Ascend backends, missing MTP weights,
    // and insufficient `--max-step-tokens` stay disabled.
    let ascend_q4_mtp_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_ascend_q4_auto_mtp_{}", std::process::id())),
    );
    std::fs::create_dir_all(&ascend_q4_mtp_dir.0).expect("ascend q4 mtp temp dir");
    std::fs::write(
        ascend_q4_mtp_dir.0.join("config.json"),
        r#"{"model_type":"qwen4_exp","text_config":{"model_type":"qwen4_exp_text","mtp_num_hidden_layers":1,"mtp":{"hybrid":true,"num_hidden_layers":1}}}"#,
    )
    .expect("write ascend q4 mtp config");
    std::fs::write(
        ascend_q4_mtp_dir
            .0
            .join("quant_model_weights.safetensors.index.json"),
        r#"{"weight_map":{"mtp.pre_fc_norm_embedding.weight":"quant_model_weights-00066-of-00066.safetensors"}}"#,
    )
    .expect("write ascend q4 modelslim index");
    let ascend_q4_mtp_path = ascend_q4_mtp_dir.0.to_str().expect("utf8 path");
    let ascend_auto_mtp = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--max-seqs",
            "64",
        ],
        Some("ascend"),
    )
    .expect("ascend qwen4 mtp auto-default");
    assert_eq!(ascend_auto_mtp.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(ascend_auto_mtp.speculative.num_speculative_tokens, 3);
    assert_eq!(ascend_auto_mtp.speculative.max_spec_batch_size, 0);

    let ascend_explicit_none = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--speculative-method",
            "none",
        ],
        Some("ascend"),
    )
    .expect("explicit --speculative-method none must override auto MTP");
    assert_eq!(
        ascend_explicit_none.speculative.method,
        SpeculativeMethod::None
    );

    let cuda_no_auto_mtp = parse_backend(
        &["--model-dir", ascend_q4_mtp_path, "--world-size", "8"],
        Some("sm120"),
    )
    .expect("non-ascend keeps explicit opt-in default");
    assert_eq!(cuda_no_auto_mtp.speculative.method, SpeculativeMethod::None);

    let ascend_small_step = parse_backend(
        &[
            "--model-dir",
            ascend_q4_mtp_path,
            "--world-size",
            "8",
            "--max-seqs",
            "64",
            "--max-step-tokens",
            "128",
        ],
        Some("ascend"),
    )
    .expect("small --max-step-tokens avoids auto MTP validation error");
    assert_eq!(
        ascend_small_step.speculative.method,
        SpeculativeMethod::None
    );

    std::fs::write(
        ascend_q4_mtp_dir
            .0
            .join("quant_model_weights.safetensors.index.json"),
        r#"{"weight_map":{"model.language_model.embed_tokens.weight":"quant_model_weights-00001-of-00066.safetensors"}}"#,
    )
    .expect("rewrite index without mtp weight");
    let ascend_missing_mtp_weights = parse_backend(
        &["--model-dir", ascend_q4_mtp_path, "--world-size", "8"],
        Some("ascend"),
    )
    .expect("missing mtp weights in index disables auto MTP");
    assert_eq!(
        ascend_missing_mtp_weights.speculative.method,
        SpeculativeMethod::None
    );
    assert!(dcu_q4_apc_mtp.enable_prefix_caching);
    assert_eq!(dcu_q4_apc_mtp.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(dcu_q4_apc_mtp.speculative.num_speculative_tokens, 3);
    assert_eq!(dcu_q4_apc_mtp.speculative.max_spec_batch_size, 8);
    assert!(!dcu_q4_apc_mtp.speculative.allow_stochastic_verify);
    assert!(
        parse_backend(
            &["--model-dir", dcu_q4_path, "--speculative-method", "ngram",],
            Some("dcu"),
        )
        .is_err(),
        "unsupported --speculative-method ngram on Qwen4 dcu must still fail loudly"
    );

    // Explicit vs default `--allreduce-blocks` / `--allreduce-threads` tracking (Issue #200):
    // Omitted flags keep explicit=false so SAIL runners honor XENGINE_SAIL_AR_* / policy JSON,
    // while explicitly passing even default numeric values (8 / 256) marks explicit=true.
    let ar_default = parse(&["--model-dir", "/tmp/m"]).expect("ar default ok");
    assert_eq!(ar_default.allreduce_blocks, 8);
    assert_eq!(ar_default.allreduce_threads, 256);
    assert!(!ar_default.allreduce_blocks_explicit);
    assert!(!ar_default.allreduce_threads_explicit);
    let ar_default_launch = ar_default.engine_config(None).launch;
    assert!(!ar_default_launch.allreduce_blocks_explicit);
    assert!(!ar_default_launch.allreduce_threads_explicit);

    let ar_explicit_same = parse(&[
        "--model-dir",
        "/tmp/m",
        "--allreduce-blocks",
        "8",
        "--allreduce-threads",
        "256",
    ])
    .expect("ar explicit default values ok");
    assert_eq!(ar_explicit_same.allreduce_blocks, 8);
    assert_eq!(ar_explicit_same.allreduce_threads, 256);
    assert!(ar_explicit_same.allreduce_blocks_explicit);
    assert!(ar_explicit_same.allreduce_threads_explicit);
    let ar_explicit_launch = ar_explicit_same.engine_config(None).launch;
    assert!(ar_explicit_launch.allreduce_blocks_explicit);
    assert!(ar_explicit_launch.allreduce_threads_explicit);

    let ar_blocks_only =
        parse(&["--model-dir", "/tmp/m", "--allreduce-blocks", "64"]).expect("ar blocks only ok");
    assert_eq!(ar_blocks_only.allreduce_blocks, 64);
    assert!(ar_blocks_only.allreduce_blocks_explicit);
    assert!(!ar_blocks_only.allreduce_threads_explicit);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn startup_publication_and_drain_during_starting_plus_early_stream_fault() {
    // 1) Drain requested while still `Starting` (`handle == None`):
    //    - `/health` stays 503 `starting` until `publish_launched_handle` finishes.
    //    - `publish_launched_handle` preserves `Draining` (never clobbers to `Ready`)
    //      and immediately drains the handle so new requests get `503 engine_draining`.
    let starting_state = test_state(EngineState::Starting, None);
    let addr = spawn_server(starting_state.clone()).await;
    let (drain_status, _, _) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!(drain_status, 200);
    let (health_before, _, body_before) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(health_before, 503);
    assert!(body_before.contains("starting"), "{body_before}");

    let mock_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    publish_launched_handle(&starting_state, mock_handle.clone());
    assert_eq!(starting_state.phase(), EngineState::Draining);
    assert!(starting_state.handle().is_some());

    let (health_after, _, body_after) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(health_after, 200);
    assert!(body_after.contains("draining"), "{body_after}");

    let chat = chat_body("hi", false, "");
    let (chat_code, _, chat_err) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/v1/chat/completions", Some(&chat), &[])
    })
    .await
    .expect("join");
    assert_eq!(chat_code, 503);
    assert!(chat_err.contains("engine_draining"), "{chat_err}");

    mock_handle.shutdown();
    let _ = mock_handle.join(Duration::from_secs(2));

    // 2) Normal `Starting -> Ready` publication + streaming failure before first token:
    //    SSE emits ONLY `engine_faulted` + `[DONE]` without an empty assistant role chunk.
    let fail0_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1],
        fail_after: Some(0),
        ..Default::default()
    });
    fail0_handle.set_state(EngineState::Starting);
    let ready_state = Arc::new(AppState {
        phase: fail0_handle.state_arc(),
        handle: Mutex::new(None),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    publish_launched_handle(&ready_state, fail0_handle.clone());
    assert_eq!(ready_state.phase(), EngineState::Ready);
    assert!(ready_state.handle().is_some());

    let addr2 = spawn_server(ready_state).await;
    let stream_req = chat_body("hi", true, r#","max_tokens":4"#);
    let (sse_code, _, sse_body) = tokio::task::spawn_blocking(move || {
        http(
            addr2,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(sse_code, 200);
    assert!(sse_body.contains("engine_faulted"), "{sse_body}");
    assert!(
        !sse_body.contains("\"role\":\"assistant\""),
        "early failure before first token must not emit assistant role chunk: {sse_body}"
    );
    assert_eq!(sse_body.matches("data: [DONE]").count(), 1, "{sse_body}");

    fail0_handle.shutdown();
    let _ = fail0_handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn probe_matrix_and_runtime_fault_propagate_to_health_503() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        fail_after: Some(1),
        ..Default::default()
    });
    let state = test_state(EngineState::Starting, Some(handle.clone()));
    let address = spawn_server(state.clone()).await;
    let call = |method: &'static str, path: &'static str| {
        std::thread::spawn(move || http(address, method, path, None, &[]))
            .join()
            .expect("join")
    };
    let (livez, _, _) = call("GET", "/livez");
    let (health, _, _) = call("GET", "/health");
    let (ready, _, _) = call("GET", "/ready");
    let (models, _, _) = call("GET", "/v1/models");
    assert_eq!((livez, health, ready, models), (200, 503, 503, 503));

    state.set_phase(EngineState::Ready);
    assert_eq!(call("GET", "/health").0, 200);
    assert_eq!(call("GET", "/ready").0, 200);
    assert_eq!(call("GET", "/v1/models").0, 200);

    // Trigger mid-step failure in ServeLoop -> shared atomic flips `/health` to 503!
    let req_body = chat_body("hi", false, r#","max_tokens":4"#);
    let (status, _, err_body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&req_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 503);
    assert!(err_body.contains("engine_faulted"), "{err_body}");
    let (health_after_fault, _, h_body) = call("GET", "/health");
    assert_eq!(health_after_fault, 503);
    assert!(h_body.contains("faulted"), "{h_body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_drain_keeps_health_200_and_metrics_live() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let (drain_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!(drain_code, 200);

    let (health_code, _, health_body) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(health_code, 200);
    assert!(health_body.contains("draining"));

    let (ready_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/ready", None, &[]))
            .await
            .expect("join");
    assert_eq!(ready_code, 503);

    let body = chat_body("hi", false, "");
    let (chat_code, _, chat_err) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&body), &[])
    })
    .await
    .expect("join");
    assert_eq!(chat_code, 503);
    assert!(chat_err.contains("engine_draining"), "{chat_err}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn non_stream_and_stream_stop_string_cancels_backend_and_emits_choices_empty_usage() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3], // decodes to "hello world !"
        per_token_delay: Duration::from_millis(5),
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // 1) Streaming with stop=["world"] + include_usage=true
    let stream_body = chat_body(
        "hi",
        true,
        r#","max_tokens":16,"stop":["world"],"stream_options":{"include_usage":true}"#,
    );
    let (status, headers, sse) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_body),
            &[("x-nebula-request-id", "req_sse_stop")],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "{sse}");
    assert!(
        headers
            .to_lowercase()
            .contains("x-request-id: req_sse_stop")
    );
    assert_eq!(sse.matches("data: [DONE]").count(), 1, "{sse}");
    assert!(sse.contains("\"finish_reason\":\"stop\""), "{sse}");
    assert!(!sse.contains("world"), "stop string must be clipped: {sse}");
    assert!(
        sse.contains("\"choices\":[],\"usage\"")
            || sse.contains("\"choices\":[]") && sse.contains("\"usage\""),
        "usage chunk must carry empty choices array: {sse}"
    );

    // 2) Non-streaming with stop=["world"] + metrics histogram validation
    let non_stream_body = chat_body("hi", false, r#","max_tokens":16,"stop":["world"]"#);
    let (status2, _, json_resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&non_stream_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status2, 200, "{json_resp}");
    assert!(
        json_resp.contains("\"finish_reason\":\"stop\""),
        "{json_resp}"
    );
    assert!(!json_resp.contains("world"), "{json_resp}");

    let (_, _, prom) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert!(prom.contains("xengine:time_to_first_token_seconds_bucket{le=\"+Inf\"}"));
    assert!(prom.contains("xengine:time_per_output_token_seconds_bucket{le=\"+Inf\"}"));
    assert!(!prom.contains("prefix_cache_hits_total"));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn client_disconnect_mid_stream_cancels_in_flight_sequence() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1; 40],
        per_token_delay: Duration::from_millis(25),
        ..Default::default()
    });
    let metrics = handle.metrics();
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    tokio::task::spawn_blocking(move || {
            let mut stream = TcpStream::connect(address).expect("connect");
            let body = chat_body("hi", true, r#","max_tokens":40"#);
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(req.as_bytes()).expect("write");
            let mut buf = [0u8; 128];
            let _ = stream.read(&mut buf);
            // Drop socket abruptly mid-stream!
        })
        .await
        .expect("join");

    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        if metrics.cancelled.load(Ordering::Relaxed) >= 1
            && metrics.running.load(Ordering::Relaxed) == 0
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(metrics.running.load(Ordering::Relaxed), 0);
    assert!(metrics.cancelled.load(Ordering::Relaxed) >= 1);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsupported_unknown_and_malformed_requests_return_400_json() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let cases = [
        chat_body("hi", false, r#","temperature":-0.1"#),
        chat_body("hi", false, r#","temperature":2.5"#),
        chat_body("hi", false, r#","top_p":0.0"#),
        chat_body("hi", false, r#","top_p":1e-50"#),
        chat_body("hi", false, r#","top_p":1.5"#),
        chat_body("hi", false, r#","top_k":-2"#),
        chat_body("hi", false, r#","presence_penalty":-2.1"#),
        chat_body("hi", false, r#","presence_penalty":2.1"#),
        chat_body("hi", false, r#","frequency_penalty":-2.1"#),
        chat_body("hi", false, r#","frequency_penalty":2.1"#),
        chat_body("hi", false, r#","max_tokens":0"#),
        chat_body("hi", false, r#","n":2"#),
        chat_body("hi", false, r#","tool_choice":"required""#),
        chat_body(
            "hi",
            false,
            r#","tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}"#,
        ),
        chat_body("hi", false, r#","top_logprobs":2"#),
        chat_body("hi", false, r#","logprobs":true,"top_logprobs":6"#),
        chat_body("hi", false, r#","logit_bias":{"1":5}"#),
        chat_body("hi", false, r#","provider_id":1,"logit_bias":{"1":5}"#),
        chat_body("hi", false, r#","functions":[{"name":"f"}]"#),
        chat_body("hi", false, r#","function_call":"auto""#),
        chat_body("hi", false, r#","audio":{"voice":"alloy","format":"wav"}"#),
        chat_body(
            "hi",
            false,
            r#","prediction":{"type":"content","content":"x"}"#,
        ),
        chat_body("hi", false, r#","web_search_options":{}"#),
        chat_body("hi", false, r#","stream_options":{"unknown_flag":true}"#),
        chat_body(
            "hi",
            false,
            r#","chat_template_kwargs":{"unknown_kw":true}"#,
        ),
        chat_body("hi", false, r#","stop":["a","b","c","d","e"]"#),
        r#"{"model":"other-model","messages":[{"role":"user","content":"hi"}]}"#.to_owned(),
        r#"{"messages":[]}"#.to_owned(),
        r#"{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}"#.to_owned(),
        r#"{"not_valid_json""#.to_owned(),
    ];
    for body in cases {
        let request_body = body.clone();
        let (status, headers, response) = tokio::task::spawn_blocking(move || {
            http(
                address,
                "POST",
                "/v1/chat/completions",
                Some(&request_body),
                &[("x-request-id", "req_bad_400")],
            )
        })
        .await
        .expect("join");
        assert_eq!(status, 400, "body={body} response={response}");
        assert!(response.contains("invalid_request_error"), "{response}");
        assert!(headers.to_lowercase().contains("x-request-id: req_bad_400"));
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_top_level_passthrough_parameters_are_ignored() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let extra = r#","provider_id":1,"metadata":{"tenant":"trial"},"store":false,"service_tier":"default","prompt_cache_key":"k1","logit_bias":null"#;
    for stream in [false, true] {
        let request_body = chat_body("hi", stream, extra);
        let (status, _, response) = tokio::task::spawn_blocking(move || {
            http(
                address,
                "POST",
                "/v1/chat/completions",
                Some(&request_body),
                &[("x-request-id", "req_passthrough_200")],
            )
        })
        .await
        .expect("join");
        assert_eq!(status, 200, "stream={stream} response={response}");
        if stream {
            assert!(response.contains("data: [DONE]"), "{response}");
        } else {
            let parsed: Value = serde_json::from_str(&response).expect("json");
            assert_eq!(parsed["object"], "chat.completion");
        }
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overload_returns_429_not_503() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3],
        per_token_delay: Duration::from_millis(250),
        max_waiting: 1,
        max_seqs: 1,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let mut tasks = Vec::new();
    for _ in 0..5 {
        tasks.push(tokio::task::spawn_blocking(move || {
            let body = chat_body("hi", false, r#","max_tokens":4"#);
            http(address, "POST", "/v1/chat/completions", Some(&body), &[])
        }));
    }
    let mut saw_429 = false;
    for task in tasks {
        let (status, _, body) = task.await.expect("join");
        assert_ne!(status, 503, "overload must never return 503: {body}");
        if status == 429 {
            assert!(body.contains("engine_overloaded"), "{body}");
            saw_429 = true;
        }
    }
    assert!(
        saw_429,
        "expected at least one 429 response under saturation"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metrics_exposes_apc_counters_iff_prefix_caching_is_enabled() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let metrics = handle.metrics();
    metrics.prefix_cache_queries.store(1024, Ordering::Relaxed);
    metrics.prefix_cache_hits.store(768, Ordering::Relaxed);
    metrics.prefix_cache_evictions.store(16, Ordering::Relaxed);
    metrics
        .apc_recurrent_checkpoints_used
        .store(42, Ordering::Relaxed);
    metrics
        .apc_recurrent_checkpoints_capacity
        .store(255, Ordering::Relaxed);
    metrics
        .apc_recurrent_internal_reclaims
        .store(128, Ordering::Relaxed);
    metrics.apc_evicted_unhit_leaves.store(7, Ordering::Relaxed);
    metrics
        .apc_evicted_reused_leaves
        .store(19, Ordering::Relaxed);
    metrics.apc_evicted_soft_pinned.store(3, Ordering::Relaxed);

    let apc_state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let address = spawn_server(apc_state).await;
    let (status, _, prom) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert_eq!(status, 200);
    assert!(
        prom.contains("xengine:prefix_cache_queries_total 1024\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:prefix_cache_hits_total 768\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:prefix_cache_evictions_total 16\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_recurrent_checkpoints_used 42\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_recurrent_checkpoints_capacity 255\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_recurrent_internal_reclaims_total 128\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_evicted_unhit_leaves_total 7\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_evicted_reused_leaves_total 19\n"),
        "{prom}"
    );
    assert!(
        prom.contains("xengine:apc_evicted_soft_pinned_total 3\n"),
        "{prom}"
    );

    let argv = |xs: &[&str]| xs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    let pol_default = ServeArgs::parse(&argv(&["--model-dir", "/tmp/m"])).expect("default lru");
    assert_eq!(
        pol_default.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::StrictLru
    );
    let pol_explicit_depth = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--kv-soft-pin-max-depth-tokens",
        "4096",
    ]))
    .expect("explicit soft-pin depth selects recency-soft-pin");
    assert_eq!(
        pol_explicit_depth.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::RecencySoftPin
    );
    let pol_recency = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--apc-eviction-policy",
        "recency-soft-pin",
    ]))
    .expect("recency-soft-pin");
    assert_eq!(
        pol_recency.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::RecencySoftPin
    );
    let pol_legacy = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--apc-eviction-policy",
        "legacy-soft-pin",
    ]))
    .expect("legacy-soft-pin");
    assert_eq!(
        pol_legacy.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::LegacySoftPin
    );
    let pol_lru = ServeArgs::parse(&argv(&[
        "--model-dir",
        "/tmp/m",
        "--apc-eviction-policy",
        "lru",
    ]))
    .expect("lru");
    assert_eq!(
        pol_lru.apc_eviction_policy,
        xe_scheduler::PrefixEvictionPolicy::StrictLru
    );
    assert!(
        ServeArgs::parse(&argv(&[
            "--model-dir",
            "/tmp/m",
            "--apc-eviction-policy",
            "bogus"
        ]))
        .is_err(),
        "unknown eviction policy must fail loudly"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn speculative_cli_validation_rejects_mismatched_knobs() {
    let tmp = std::env::temp_dir().join(format!(
        "xengine_serve_cli_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    let qwen_dir = tmp.join("qwen35");
    let qwen4_dir = tmp.join("qwen4");
    let ds_dir = tmp.join("deepseek_v41");
    std::fs::create_dir_all(&qwen_dir).expect("mkdir qwen");
    std::fs::create_dir_all(&qwen4_dir).expect("mkdir qwen4");
    std::fs::create_dir_all(&ds_dir).expect("mkdir ds");
    std::fs::write(
        qwen_dir.join("config.json"),
        r#"{"model_type":"qwen3_5_moe"}"#,
    )
    .expect("write qwen config");
    std::fs::write(
        qwen4_dir.join("config.json"),
        r#"{"model_type":"qwen4_moe"}"#,
    )
    .expect("write qwen4 config");
    std::fs::write(
        ds_dir.join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .expect("write ds config");

    let parse = |dir: &std::path::Path, extra: &[&str]| {
        let mut argv = vec!["--model-dir".to_owned(), dir.display().to_string()];
        argv.extend(extra.iter().map(|item| (*item).to_owned()));
        ServeArgs::parse(&argv)
    };

    // Explicit `--num-speculative-tokens` without `--speculative-method` (or with `none`) must fail.
    assert!(
        parse(&qwen_dir, &["--num-speculative-tokens", "3"])
            .unwrap_err()
            .contains("--num-speculative-tokens requires --speculative-method")
    );
    assert!(
        parse(
            &qwen_dir,
            &[
                "--speculative-method",
                "none",
                "--num-speculative-tokens",
                "0"
            ]
        )
        .unwrap_err()
        .contains("--num-speculative-tokens requires --speculative-method")
    );

    // `--prompt-lookup-max` / `--prompt-lookup-min` require `ngram`.
    assert!(
        parse(
            &qwen_dir,
            &["--speculative-method", "mtp", "--prompt-lookup-max", "4"]
        )
        .unwrap_err()
        .contains("require --speculative-method ngram")
    );
    assert!(
        parse(
            &ds_dir,
            &["--speculative-method", "dspark", "--prompt-lookup-min", "2"]
        )
        .unwrap_err()
        .contains("require --speculative-method ngram")
    );

    // Model-family compatibility checks.
    assert!(
        parse(&qwen_dir, &["--speculative-method", "dspark"])
            .unwrap_err()
            .contains("requires a deepseek_v41 model")
    );
    assert!(
        parse(&ds_dir, &["--speculative-method", "mtp"])
            .unwrap_err()
            .contains("requires a Qwen3.5 or Qwen4 runner")
    );
    let qwen4_mtp = parse(&qwen4_dir, &["--speculative-method", "mtp"]).expect("valid qwen4 mtp");
    assert_eq!(qwen4_mtp.speculative.num_speculative_tokens, 3);

    // Valid configurations parse cleanly with expected defaults and overrides.
    let mtp = parse(
        &qwen_dir,
        &[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--worker-root",
            "/opt/xengine/worker",
        ],
    )
    .expect("valid mtp");
    assert_eq!(mtp.speculative.method, SpeculativeMethod::Mtp);
    assert_eq!(mtp.speculative.num_speculative_tokens, 3);
    assert_eq!(mtp.worker_root, std::path::Path::new("/opt/xengine/worker"));

    let dspark = parse(&ds_dir, &["--speculative-method", "dspark"]).expect("valid dspark");
    assert_eq!(dspark.speculative.method, SpeculativeMethod::Dspark);
    assert_eq!(dspark.speculative.num_speculative_tokens, 5);
    assert_eq!(dspark.speculative.effective_num_tokens(1), 5);
    assert_eq!(dspark.speculative.effective_num_tokens(12), 5);
    let is_ascend_env = xe_scheduler::is_effective_ascend_backend_from_env();
    assert_eq!(
        dspark.speculative.effective_num_tokens(64),
        if is_ascend_env { 5 } else { 0 }
    );

    // Dynamic high-batch speculative width CLI parsing, effective_num_tokens, and validation.
    let dspark_dyn = parse(
        &ds_dir,
        &[
            "--speculative-method",
            "dspark",
            "--num-speculative-tokens",
            "4",
            "--max-spec-batch-size",
            "0",
            "--spec-high-batch-threshold",
            "32",
            "--spec-high-batch-tokens",
            "3",
        ],
    )
    .expect("valid dynamic high-batch dspark");
    assert_eq!(dspark_dyn.speculative.high_batch_threshold, 32);
    assert_eq!(dspark_dyn.speculative.high_batch_num_tokens, 3);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(1), 4);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(31), 4);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(32), 3);
    assert_eq!(dspark_dyn.speculative.effective_num_tokens(64), 3);

    assert!(
        parse(&ds_dir, &["--spec-high-batch-threshold", "32"])
            .unwrap_err()
            .contains("require --speculative-method")
    );
    assert!(
        parse(
            &ds_dir,
            &[
                "--speculative-method",
                "dspark",
                "--num-speculative-tokens",
                "4",
                "--spec-high-batch-threshold",
                "32",
            ]
        )
        .unwrap_err()
        .contains("must both be > 0")
    );
    assert!(
        parse(
            &ds_dir,
            &[
                "--speculative-method",
                "dspark",
                "--num-speculative-tokens",
                "4",
                "--spec-high-batch-threshold",
                "32",
                "--spec-high-batch-tokens",
                "5",
            ]
        )
        .unwrap_err()
        .contains("must be <= num_speculative_tokens")
    );

    let ngram = parse(
        &qwen_dir,
        &[
            "--speculative-method",
            "ngram",
            "--num-speculative-tokens",
            "4",
            "--prompt-lookup-max",
            "6",
            "--prompt-lookup-min",
            "2",
        ],
    )
    .expect("valid ngram");
    assert_eq!(ngram.speculative.method, SpeculativeMethod::Ngram);
    assert_eq!(ngram.speculative.num_speculative_tokens, 4);
    assert_eq!(ngram.speculative.prompt_lookup_max, 6);
    assert_eq!(ngram.speculative.prompt_lookup_min, 2);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn metrics_exposes_spec_decode_three_state_contract() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());

    // 1) `speculative_enabled == false`: strictly omit `xengine:spec_decode_*`.
    let disabled_state = test_state(EngineState::Ready, Some(handle.clone()));
    let prom_disabled = render_metrics(&disabled_state);
    assert!(
        !prom_disabled.contains("xengine:spec_decode_"),
        "{prom_disabled}"
    );

    // 2) `speculative_enabled == true` with `drafts == 0`: emit zero counters, omit gauge `tau`.
    let idle_spec_state = AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: true,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    };
    let prom_idle = render_metrics(&idle_spec_state);
    assert!(
        prom_idle.contains("xengine:spec_decode_num_drafts_total 0\n"),
        "{prom_idle}"
    );
    assert!(
        prom_idle.contains("xengine:spec_decode_num_draft_tokens_total 0\n"),
        "{prom_idle}"
    );
    assert!(
        prom_idle.contains("xengine:spec_decode_num_accepted_tokens_total 0\n"),
        "{prom_idle}"
    );
    assert!(
        !prom_idle.contains("xengine:spec_decode_mean_acceptance_length"),
        "{prom_idle}"
    );

    // 3) `speculative_enabled == true` with `drafts > 0`: emit `1 + accepted / drafts`.
    let metrics = handle.metrics();
    metrics.spec_decode_num_drafts.store(10, Ordering::Relaxed);
    metrics
        .spec_decode_num_draft_tokens
        .store(30, Ordering::Relaxed);
    metrics
        .spec_decode_num_accepted_tokens
        .store(24, Ordering::Relaxed);
    let prom_active = render_metrics(&idle_spec_state);
    assert!(
        prom_active.contains("xengine:spec_decode_num_drafts_total 10\n"),
        "{prom_active}"
    );
    assert!(
        prom_active.contains("xengine:spec_decode_num_draft_tokens_total 30\n"),
        "{prom_active}"
    );
    assert!(
        prom_active.contains("xengine:spec_decode_num_accepted_tokens_total 24\n"),
        "{prom_active}"
    );
    assert!(
        prom_active.contains("xengine:spec_decode_mean_acceptance_length 3.4\n"),
        "{prom_active}"
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn default_host_is_loopback_and_security_flags_validate_and_redact() {
    let raw = vec!["--model-dir".to_owned(), "/tmp/qwen35".to_owned()];
    let defaults = ServeArgs::parse_with_env(&raw, None, None).expect("defaults");
    assert_eq!(defaults.host, "127.0.0.1");
    assert_eq!(defaults.port, 43537);
    assert!(defaults.api_key.is_none());
    assert!(defaults.admin_port.is_none());
    assert!(defaults.allow_remote_metrics);

    // `XENGINE_API_KEY` env fallback + `XENGINE_ALLOW_REMOTE_METRICS=0` opt-out + redacted Debug.
    let from_env = ServeArgs::parse_with_env(&raw, Some("  sk-env-secret-123  "), Some(false))
        .expect("env key");
    assert_eq!(
        from_env.api_key.as_ref().map(SecretToken::as_bytes),
        Some(b"sk-env-secret-123".as_slice())
    );
    assert!(!from_env.allow_remote_metrics);
    let dbg = format!("{from_env:?}");
    assert!(
        !dbg.contains("sk-env-secret-123"),
        "secret leaked in Debug: {dbg}"
    );
    assert!(dbg.contains("[REDACTED]"), "{dbg}");

    // CLI `--api-key` overrides `XENGINE_API_KEY` (including non-flag tokens beginning with `--`),
    // and `--no-allow-remote-metrics` overrides `env_remote_metrics = Some(true)`.
    let cli_override: Vec<String> = [
        "--model-dir",
        "/tmp/qwen35",
        "--api-key",
        "--leading-dash-token",
        "--admin-port",
        "9100",
        "--no-allow-remote-metrics",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    let parsed =
        ServeArgs::parse_with_env(&cli_override, Some("sk-env"), Some(true)).expect("cli override");
    assert_eq!(
        parsed.api_key.as_ref().map(SecretToken::as_bytes),
        Some(b"--leading-dash-token".as_slice())
    );
    assert_eq!(parsed.admin_port, Some(9100));
    assert!(!parsed.allow_remote_metrics);

    // Empty `--api-key`, missing `--api-key` value swallowing a known flag, and colliding
    // `--admin-port == --port` must all fail loudly.
    let empty_key: Vec<String> = ["--model-dir", "/tmp/qwen35", "--api-key", "   "]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert!(ServeArgs::parse_with_env(&empty_key, None, None).is_err());

    let swallowed_flag: Vec<String> = [
        "--model-dir",
        "/tmp/qwen35",
        "--api-key",
        "--enable-prefix-caching",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    assert!(ServeArgs::parse_with_env(&swallowed_flag, None, None).is_err());

    let colliding_port: Vec<String> = [
        "--model-dir",
        "/tmp/qwen35",
        "--port",
        "43537",
        "--admin-port",
        "43537",
    ]
    .iter()
    .map(|s| (*s).to_owned())
    .collect();
    assert!(ServeArgs::parse_with_env(&colliding_port, None, None).is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bearer_auth_protects_v1_admin_and_metrics_while_keeping_probes_open() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1],
        ..Default::default()
    });
    handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: Some(SecretToken::new("sk-top-secret".to_owned())),
        enable_hot_reload: false,
        allow_remote_metrics: false,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let address = spawn_server(state).await;

    // Operational health probes remain accessible without credentials.
    for path in ["/livez", "/health", "/ready"] {
        let (code, _, _) =
            tokio::task::spawn_blocking(move || http(address, "GET", path, None, &[]))
                .await
                .expect("join");
        assert_eq!(code, 200, "probe {path} must stay 200");
    }

    // Missing or wrong Bearer token returns 401 + WWW-Authenticate on /v1/*, /metrics, /admin/drain.
    let body = chat_body("hi", false, "");
    for (method, path, payload) in [
        ("GET", "/v1/models", None),
        ("POST", "/v1/chat/completions", Some(body.as_str())),
        ("GET", "/metrics", None),
        ("POST", "/admin/drain", None),
    ] {
        let p = payload.map(str::to_owned);
        let (code_missing, hdrs_missing, err_missing) = tokio::task::spawn_blocking(move || {
            http(
                address,
                method,
                path,
                p.as_deref(),
                &[("x-request-id", "req_auth_401")],
            )
        })
        .await
        .expect("join");
        assert_eq!(code_missing, 401, "{method} {path}: {err_missing}");
        assert!(
            hdrs_missing
                .to_lowercase()
                .contains("www-authenticate: bearer"),
            "{hdrs_missing}"
        );
        assert!(err_missing.contains("invalid_api_key"), "{err_missing}");

        let p_wrong = payload.map(str::to_owned);
        let (code_wrong, _, _) = tokio::task::spawn_blocking(move || {
            http(
                address,
                method,
                path,
                p_wrong.as_deref(),
                &[("Authorization", "Bearer wrong-token")],
            )
        })
        .await
        .expect("join");
        assert_eq!(code_wrong, 401, "{method} {path} wrong token");
    }

    // Valid case-insensitive `bearer` scheme succeeds across /v1/*, /metrics, and /admin/drain.
    let auth_hdr = [("Authorization", "bearer sk-top-secret")];
    let (models_ok, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/v1/models", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(models_ok, 200);

    let chat_ok_body = chat_body("hi", false, r#","max_tokens":2"#);
    let (chat_ok, _, _) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&chat_ok_body),
            &auth_hdr,
        )
    })
    .await
    .expect("join");
    assert_eq!(chat_ok, 200);

    let (metrics_ok, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(metrics_ok, 200);

    let (drain_ok, _, _) =
        tokio::task::spawn_blocking(move || http(address, "POST", "/admin/drain", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(drain_ok, 200);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn separate_admin_port_and_remote_peer_guard_block_unauthenticated_lan_drain() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));

    // 1) Non-loopback peer (`172.17.0.1:51000`, e.g. Docker bridge NAT / K8s Pod scraper)
    //    without `api_key`: mutating `/admin/drain` is strictly 403, read-only `/metrics` is
    //    200 by default (`allow_remote_metrics = true`) and 403 when `--no-allow-remote-metrics`.
    let mut remote_drain_req = Request::builder()
        .method("POST")
        .uri("/admin/drain")
        .body(Body::empty())
        .expect("req");
    remote_drain_req
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([172, 17, 0, 1], 51000))));
    let drain_resp = admin_drain(State(state.clone()), remote_drain_req).await;
    assert_eq!(drain_resp.status(), StatusCode::FORBIDDEN);
    assert_eq!(
        state.phase(),
        EngineState::Ready,
        "remote 403 must not drain"
    );

    let mut traces = Request::builder()
        .uri("/admin/workload")
        .body(Body::empty())
        .expect("req");
    traces
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([192, 0, 2, 1], 51001))));
    assert_eq!(
        admin_workload(State(state.clone()), traces).await.status(),
        StatusCode::FORBIDDEN
    );
    let mut remote_metrics_default = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .expect("req");
    remote_metrics_default
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([172, 17, 0, 1], 51001))));
    let metrics_default_resp = metrics(State(state.clone()), remote_metrics_default).await;
    assert_eq!(metrics_default_resp.status(), StatusCode::OK);

    let locked_metrics_state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: false,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let mut remote_metrics_locked = Request::builder()
        .method("GET")
        .uri("/metrics")
        .body(Body::empty())
        .expect("req");
    remote_metrics_locked
        .extensions_mut()
        .insert(ConnectInfo(SocketAddr::from(([172, 17, 0, 1], 51002))));
    let metrics_locked_resp = metrics(State(locked_metrics_state), remote_metrics_locked).await;
    assert_eq!(metrics_locked_resp.status(), StatusCode::FORBIDDEN);

    // 2) Dedicated `--admin-port`: public router omits `/metrics` and `/admin/drain` (404),
    //    while loopback admin router serves both cleanly AND enforces `--api-key` when set.
    let pub_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind pub");
    let pub_addr = pub_listener.local_addr().expect("pub addr");
    let pub_state = state.clone();
    tokio::spawn(async move {
        let svc =
            router_with_ops(pub_state, false).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(pub_listener, svc).await;
    });

    let adm_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind adm");
    let adm_addr = adm_listener.local_addr().expect("adm addr");
    let adm_state = state.clone();
    tokio::spawn(async move {
        let svc =
            admin_loopback_router(adm_state).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(adm_listener, svc).await;
    });

    let (pub_metrics, _, _) =
        tokio::task::spawn_blocking(move || http(pub_addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (pub_drain, _, _) =
        tokio::task::spawn_blocking(move || http(pub_addr, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!((pub_metrics, pub_drain), (404, 404));

    let (adm_metrics, _, _) =
        tokio::task::spawn_blocking(move || http(adm_addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (adm_drain, _, _) =
        tokio::task::spawn_blocking(move || http(adm_addr, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!((adm_metrics, adm_drain), (200, 200));
    assert_eq!(state.phase(), EngineState::Draining);

    // 3) `--admin-port` combined with `--api-key` still enforces Bearer auth on loopback.
    handle.set_state(EngineState::Ready);
    let keyed_adm_state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: Some(SecretToken::new("sk-admin-key".to_owned())),
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let keyed_adm_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind keyed adm");
    let keyed_adm_addr = keyed_adm_listener.local_addr().expect("keyed adm addr");
    tokio::spawn(async move {
        let svc = admin_loopback_router(keyed_adm_state)
            .into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(keyed_adm_listener, svc).await;
    });

    let (keyed_unauth_m, _, _) =
        tokio::task::spawn_blocking(move || http(keyed_adm_addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (keyed_unauth_d, _, _) = tokio::task::spawn_blocking(move || {
        http(keyed_adm_addr, "POST", "/admin/drain", None, &[])
    })
    .await
    .expect("join");
    assert_eq!((keyed_unauth_m, keyed_unauth_d), (401, 401));

    let auth = [("Authorization", "Bearer sk-admin-key")];
    let (keyed_ok_m, _, _) =
        tokio::task::spawn_blocking(move || http(keyed_adm_addr, "GET", "/metrics", None, &auth))
            .await
            .expect("join");
    let (keyed_ok_d, _, _) = tokio::task::spawn_blocking(move || {
        http(keyed_adm_addr, "POST", "/admin/drain", None, &auth)
    })
    .await
    .expect("join");
    assert_eq!((keyed_ok_m, keyed_ok_d), (200, 200));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn poisoned_handle_mutex_recovers_without_panicking_handlers() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let poison_ref = Arc::clone(&state);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let _guard = poison_ref.handle.lock().unwrap();
        panic!("simulate panic while holding handle mutex");
    }));
    assert!(state.handle.is_poisoned());

    let address = spawn_server(state.clone()).await;
    let (health_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health", None, &[]))
            .await
            .expect("join");
    let (metrics_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    let (drain_code, _, _) =
        tokio::task::spawn_blocking(move || http(address, "POST", "/admin/drain", None, &[]))
            .await
            .expect("join");
    assert_eq!((health_code, metrics_code, drain_code), (200, 200, 200));
    assert_eq!(state.phase(), EngineState::Draining);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn valid_sampling_params_accepted_for_stochastic_and_greedy_requests() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;
    let cases = [
        chat_body("hi", false, r#","temperature":0.0,"top_p":1.0,"top_k":0"#),
        chat_body(
            "hi",
            false,
            r#","temperature":0.7,"top_p":0.9,"top_k":40,"seed":42"#,
        ),
        chat_body("hi", false, r#","temperature":1.2,"top_k":-1"#),
        chat_body("hi", false, r#","temperature":2.0,"top_p":0.01,"seed":-7"#),
        chat_body(
            "hi",
            false,
            r#","temperature":0.0,"presence_penalty":0.5,"frequency_penalty":-0.5,"ignore_eos":true"#,
        ),
        chat_body(
            "hi",
            false,
            r#","presence_penalty":2.0,"frequency_penalty":-2.0,"ignore_eos":false"#,
        ),
    ];
    for body in cases {
        let request_body = body.clone();
        let (status, _, response) = tokio::task::spawn_blocking(move || {
            http(
                address,
                "POST",
                "/v1/chat/completions",
                Some(&request_body),
                &[],
            )
        })
        .await
        .expect("join");
        assert_eq!(status, 200, "body={body} response={response}");
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn logprobs_and_top_logprobs_non_streaming_and_streaming() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // 1. Non-streaming with logprobs: true, top_logprobs: 2
    let body_non_stream = chat_body("hi", false, r#","logprobs":true,"top_logprobs":2"#);
    let (status, _, resp_str) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&body_non_stream),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "resp={resp_str}");
    let resp: serde_json::Value = serde_json::from_str(&resp_str).expect("json");
    let choice = &resp["choices"][0];
    assert!(choice["logprobs"].is_object(), "must have logprobs object");
    let content = choice["logprobs"]["content"]
        .as_array()
        .expect("content array");
    assert!(!content.is_empty(), "content array must be non-empty");
    for item in content {
        assert!(item["token"].is_string());
        assert!(item["logprob"].as_f64().unwrap() <= 0.0);
        assert!(item["bytes"].is_array());
        let top_lps = item["top_logprobs"].as_array().expect("top_logprobs array");
        assert!(!top_lps.is_empty());
        for cand in top_lps {
            assert!(cand["token"].is_string());
            assert!(cand["logprob"].as_f64().unwrap() <= 0.0);
            assert!(cand["bytes"].is_array());
        }
    }

    // 2. Non-streaming without logprobs -> choices[0].logprobs is null
    let body_no_lp = chat_body("hi", false, "");
    let (status, _, resp_str) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&body_no_lp),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200);
    let resp: serde_json::Value = serde_json::from_str(&resp_str).expect("json");
    assert!(
        resp["choices"][0]["logprobs"].is_null(),
        "must be null when not requested"
    );

    // 3. Streaming with logprobs: true, top_logprobs: 1
    let body_stream = chat_body("hi", true, r#","logprobs":true,"top_logprobs":1"#);
    let (status, _, stream_resp) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&body_stream),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200);
    let chunks: Vec<serde_json::Value> = stream_resp
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.starts_with("data: ") && !line.ends_with("[DONE]") {
                serde_json::from_str(line.strip_prefix("data: ").unwrap()).ok()
            } else {
                None
            }
        })
        .collect();
    assert!(!chunks.is_empty());
    // Role chunk should have null logprobs
    assert!(chunks[0]["choices"][0]["logprobs"].is_null());
    // Content chunk should have valid logprobs
    let mut saw_logprobs = false;
    for chunk in &chunks[1..] {
        if let Some(choices) = chunk["choices"].as_array()
            && let Some(c) = choices.first()
            && let Some(lp) = c.get("logprobs")
            && !lp.is_null()
        {
            saw_logprobs = true;
            let content = lp["content"].as_array().expect("content array");
            assert!(!content.is_empty());
            assert!(content[0]["token"].is_string());
            assert!(content[0]["logprob"].as_f64().unwrap() <= 0.0);
            assert_eq!(content[0]["top_logprobs"].as_array().unwrap().len(), 1);
        }
    }
    assert!(saw_logprobs, "at least one chunk must contain logprobs");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn serve_cli_parses_prefill_scheduling_policy_flags() {
    let tmp = std::env::temp_dir().join("xengine_prefill_policy_cli_test");
    let _ = std::fs::create_dir_all(&tmp);
    let model_dir = tmp.to_string_lossy().into_owned();

    let default_args =
        ServeArgs::parse_with_env(&["--model-dir".to_owned(), model_dir.clone()], None, None)
            .expect("default serve args");
    assert!(default_args.prefill_policy.srpt_enabled);
    assert_eq!(
        default_args.prefill_policy.starvation_cap_ms,
        xe_scheduler::DEFAULT_PREFILL_STARVATION_CAP_MS
    );
    assert!(default_args.prefill_policy.dynamic_budget_enabled);

    let fifo_args = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--prefill-policy".to_owned(),
            "fifo".to_owned(),
        ],
        None,
        None,
    )
    .expect("fifo serve args");
    assert!(!fifo_args.prefill_policy.srpt_enabled);
    assert_eq!(fifo_args.prefill_policy.starvation_cap_ms, 0);
    assert!(!fifo_args.prefill_policy.dynamic_budget_enabled);

    let custom_srpt = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--prefill-policy".to_owned(),
            "srpt".to_owned(),
            "--prefill-starvation-cap-ms".to_owned(),
            "15000".to_owned(),
            "--no-dynamic-prefill-budget".to_owned(),
        ],
        None,
        None,
    )
    .expect("custom srpt serve args");
    assert!(custom_srpt.prefill_policy.srpt_enabled);
    assert_eq!(custom_srpt.prefill_policy.starvation_cap_ms, 15_000);
    assert!(!custom_srpt.prefill_policy.dynamic_budget_enabled);

    let err = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--prefill-policy".to_owned(),
            "sjf".to_owned(),
        ],
        None,
        None,
    )
    .unwrap_err();
    assert!(err.contains("unsupported --prefill-policy"));

    let dram_args = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir.clone(),
            "--dram-kv-blocks".to_owned(),
            "1024".to_owned(),
            "--kv-loading-area-ratio".to_owned(),
            "0.15".to_owned(),
        ],
        None,
        None,
    )
    .expect("dram tier serve args");
    assert!(dram_args.dram_tier.is_enabled());
    assert_eq!(dram_args.dram_tier.num_dram_blocks, 1024);
    assert!((dram_args.dram_tier.loading_area_ratio - 0.15).abs() < 1e-9);
    assert_eq!(dram_args.engine_config(None).launch.dram_kv_blocks, 1024);

    let dram_without_apc = ServeArgs::parse_with_env(
        &[
            "--model-dir".to_owned(),
            model_dir,
            "--no-enable-prefix-caching".to_owned(),
            "--dram-kv-blocks".to_owned(),
            "256".to_owned(),
        ],
        None,
        None,
    )
    .unwrap_err();
    assert!(dram_without_apc.contains("--enable-prefix-caching"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calling_non_streaming_and_streaming_deepseek_dsml() {
    const DSML_TOKENIZER: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "[UNK]": 0, "hi": 1,
          "<｜DSML｜ calls>": 2,
          "<｜DSML｜ invoke": 3,
          "name=\"get_weather\">": 4,
          "<｜DSML｜ parameter": 5,
          "name=\"city\"": 6,
          "string=\"true\">Paris</｜DSML｜ parameter>": 7,
          "</｜DSML｜ invoke>": 8,
          "</｜DSML｜ calls>": 9,
          "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
          "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14
        },
        "unk_token": "[UNK]"
      }
    }"#;

    let dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_serve_dsml_tok_{}", std::process::id(),)),
    );
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    std::fs::write(dir.0.join("tokenizer.json"), DSML_TOKENIZER).expect("write tokenizer");
    let tok = Tokenizer::from_model_dir(&dir.0).expect("load dsml tokenizer");

    let script = xe_scheduler::MockScript {
        tokens: vec![2, 3, 4, 5, 6, 7, 8, 9],
        finish: LoopFinishReason::StopToken,
        ..xe_scheduler::MockScript::default()
    };
    let handle = xe_scheduler::spawn_mock(script);
    handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: tok,
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let address = spawn_server(state).await;

    let tools_extra = r#","tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"auto","parallel_tool_calls":true"#;

    // 1. Non-streaming tool call response
    let non_stream_body = chat_body("hi", false, tools_extra);
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&non_stream_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "response={body}");
    let parsed: Value = serde_json::from_str(&body).expect("json");
    assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");
    assert!(parsed["choices"][0]["message"]["content"].is_null());
    let tc = &parsed["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(tc["type"], "function");
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value =
        serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).expect("args json");
    assert_eq!(args["city"], "Paris");

    // 2. Streaming SSE tool call response
    let stream_body = chat_body("hi", true, tools_extra);
    let (status, _, sse) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "sse={sse}");
    assert!(
        !sse.contains("DSML"),
        "raw DSML markup must not leak into SSE stream: {sse}"
    );
    assert!(
        sse.contains("\"tool_calls\""),
        "missing tool_calls delta: {sse}"
    );
    assert!(
        sse.contains("\"get_weather\""),
        "missing function name: {sse}"
    );
    assert!(
        sse.contains("\"finish_reason\":\"tool_calls\""),
        "missing finish_reason=tool_calls: {sse}"
    );
    assert!(sse.contains("data: [DONE]"));

    // 3. Multi-turn request containing assistant.tool_calls + role=tool result
    let multiturn_body = serde_json::json!({
        "model": "xengine-test",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_abc", "content": "{\"temp\": 20}"}
        ],
        "tools": [{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }],
        "tool_choice": "none"
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&multiturn_body),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "multiturn response={body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

const JSON_TEST_TOKENIZER: &str = r#"{
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        {"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
      ],
      "normalizer": null,
      "pre_tokenizer": {"type": "Whitespace"},
      "post_processor": null,
      "decoder": null,
      "model": {
        "type": "WordLevel",
        "vocab": {
          "[UNK]": 0, "hello": 1, "{": 2, "}": 3, "\"ok\"": 4, ":": 5, "true": 6, "false": 7,
          "<think>": 8, "</think>": 9, "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
          "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14, "\"bad\"": 15, "42": 16
        },
        "unk_token": "[UNK]"
      }
    }"#;

fn json_test_state(handle: ServeLoopHandle) -> Arc<AppState> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_json_tok_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    std::fs::write(dir.0.join("tokenizer.json"), JSON_TEST_TOKENIZER).expect("write tokenizer");
    let tokenizer = Tokenizer::from_model_dir(&dir.0).expect("load json tokenizer");
    handle.set_state(EngineState::Ready);
    Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle)),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer,
        served_model_name: "xengine-json-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    })
}

#[tokio::test]
async fn response_format_json_schema_constrains_output_and_validates_errors() {
    // Mock script attempts to emit an invalid token (`1` = "hello") at step 0, then valid
    // schema tokens `{"ok": true}` -> constraint must replace step 0 with `{` (token 2).
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    // 1. Valid json_schema request: mock's invalid first token ("hello") is masked out and
    //    replaced by `{`, producing valid JSON conforming to the schema.
    let schema_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    // Exercise the bounded blocking path with the same schema and token budget.
    let schema_req = format!("{}{schema_req}", " ".repeat(16 * 1024));
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&schema_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "json_schema response={body}");
    let parsed: Value = serde_json::from_str(&body).expect("http json");
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .expect("assistant content");
    let json_out: Value =
        serde_json::from_str(content).unwrap_or_else(|e| panic!("invalid JSON `{content}`: {e}"));
    assert_eq!(json_out, json!({"ok": true}));

    // 2. response_format: {"type": "text"} is accepted without constraining.
    let text_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "text"}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&text_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "text response={body}");

    // 3. Unsupported schema keyword (`pattern`) returns 400 invalid_parameter.
    let bad_kw_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "bad",
                "schema": {"type": "string", "pattern": "^[a-z]+$"}
            }
        }
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&bad_kw_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status, 400,
        "expected 400 for unsupported keyword, got {body}"
    );
    assert!(body.contains("pattern"), "body={body}");

    // 4. Combining json_object/json_schema with active tools returns 400 invalid_parameter.
    let tools_combo_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "json_object"},
        "tools": [{
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}}
        }]
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&tools_combo_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status, 400,
        "expected 400 for response_format+tools, got {body}"
    );
    assert!(body.contains("active tools"), "body={body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn response_format_json_schema_works_with_thinking_mode_prefix() {
    // Thinking tokens `hello </think>` (1, 9) are unconstrained; after `</think>`,
    // the invalid token `1` ("hello") is masked out to `{` (2), producing `{"ok": true}`.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 9, 1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    let req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&req), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "thinking json_schema response={body}");
    let parsed: Value = serde_json::from_str(&body).expect("http json");
    assert_eq!(
        parsed["choices"][0]["message"]["reasoning_content"].as_str(),
        Some("hello")
    );
    let content = parsed["choices"][0]["message"]["content"]
        .as_str()
        .expect("assistant content");
    let json_out: Value =
        serde_json::from_str(content).unwrap_or_else(|e| panic!("invalid JSON `{content}`: {e}"));
    assert_eq!(json_out, json!({"ok": true}));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn thinking_api_streams_reasoning_incrementally_reports_reasoning_tokens_and_handles_effort()
{
    // Emit two reasoning tokens ("hello", "world"), then `</think>` (9), then answer ("hi", "!").
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 9, 4, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // 1. Streaming with `reasoning_effort: "medium"`, `drop_thinking: false`, `include_usage: true`.
    let stream_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "reasoning_effort": "medium",
        "chat_template_kwargs": {"drop_thinking": false}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "stream thinking body={body}");
    let mut reasoning_chunks = Vec::new();
    let mut content_chunks = Vec::new();
    let mut usage_obj: Option<Value> = None;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("sse json");
        if let Some(rc) = chunk["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning_chunks.push(rc.to_owned());
        }
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str()
            && !c.is_empty()
        {
            content_chunks.push(c.to_owned());
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            usage_obj = Some(chunk["usage"].clone());
        }
    }
    assert!(
        reasoning_chunks.len() >= 2,
        "expected incremental reasoning SSE chunks, got {reasoning_chunks:?}"
    );
    assert!(reasoning_chunks.concat().contains("hello"));
    assert!(reasoning_chunks.concat().contains("world"));
    assert!(content_chunks.concat().contains("hi"));
    let usage = usage_obj.expect("usage chunk");
    assert_eq!(usage["completion_tokens"], json!(5));
    assert_eq!(
        usage["completion_tokens_details"]["reasoning_tokens"],
        json!(3)
    );

    // 2. `reasoning_effort: "none"` keeps chat mode (no reasoning split or reasoning_tokens).
    let none_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "reasoning_effort": "none"
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&none_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "none effort body={body}");
    let parsed: Value = serde_json::from_str(&body).expect("json");
    assert!(
        parsed["choices"][0]["message"]
            .get("reasoning_content")
            .is_none()
    );
    assert!(parsed["usage"].get("completion_tokens_details").is_none());

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));

    // 3. Truncated thinking (`</think>` never emitted): stays in `reasoning_content` with empty `content`.
    let trunc_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        finish: LoopFinishReason::Length,
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let trunc_state = test_state(EngineState::Ready, Some(trunc_handle.clone()));
    let trunc_addr = spawn_server(trunc_state).await;

    let trunc_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            trunc_addr,
            "POST",
            "/v1/chat/completions",
            Some(&trunc_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "truncated thinking body={body}");
    let parsed: Value = serde_json::from_str(&body).expect("json");
    assert_eq!(parsed["choices"][0]["finish_reason"], json!("length"));
    assert_eq!(
        parsed["choices"][0]["message"]["reasoning_content"],
        json!("hello world")
    );
    assert_eq!(parsed["choices"][0]["message"]["content"], json!(""));
    assert_eq!(
        parsed["usage"]["completion_tokens_details"]["reasoning_tokens"],
        json!(2)
    );

    trunc_handle.shutdown();
    let _ = trunc_handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn feature_combination_matrix_supported_and_rejected_paths() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(1),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    // 1. Full supported combo: sampling + penalties + logprobs + top_logprobs + json_schema + stream + usage.
    let full_combo_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true,
        "stream_options": {"include_usage": true},
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 40,
        "presence_penalty": 0.2,
        "frequency_penalty": 0.1,
        "seed": 42,
        "logprobs": true,
        "top_logprobs": 2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ok_flag",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&full_combo_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "full combo body={body}");
    let mut content = String::new();
    let mut saw_logprobs = false;
    let mut saw_usage = false;
    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("sse json");
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if chunk["choices"][0]["logprobs"]["content"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty())
        {
            saw_logprobs = true;
        }
        if chunk.get("usage").is_some_and(|u| !u.is_null()) {
            saw_usage = true;
        }
    }
    let parsed_out: Value =
        serde_json::from_str(&content).unwrap_or_else(|e| panic!("invalid JSON `{content}`: {e}"));
    assert_eq!(parsed_out, json!({"ok": true}));
    assert!(saw_logprobs, "expected logprobs in streaming combo");
    assert!(saw_usage, "expected usage chunk in streaming combo");

    // 2. response_format + tools with tool_choice="none" is supported (tools inactive).
    let inactive_tools_req = json!({
        "model": "xengine-json-test",
        "messages": [{"role": "user", "content": "hello"}],
        "response_format": {"type": "json_object"},
        "tools": [{
            "type": "function",
            "function": {"name": "noop", "parameters": {"type": "object"}}
        }],
        "tool_choice": "none"
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&inactive_tools_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "inactive tools + json_object body={body}");

    // 3. Explicitly rejected invalid combinations return 400.
    let bad_payloads = [
        json!({
            "model": "xengine-json-test",
            "messages": [{"role": "user", "content": "hello"}],
            "top_logprobs": 2
        }),
        json!({
            "model": "xengine-json-test",
            "messages": [{"role": "user", "content": "hello"}],
            "logprobs": true,
            "top_logprobs": 6
        }),
        json!({
            "model": "xengine-json-test",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 2
        }),
    ];
    for payload in bad_payloads {
        let req_str = payload.to_string();
        let (status, _, body) = tokio::task::spawn_blocking(move || {
            http(address, "POST", "/v1/chat/completions", Some(&req_str), &[])
        })
        .await
        .expect("join");
        assert_eq!(status, 400, "expected 400 for {payload}, got {body}");
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn concurrent_disconnects_repeated_cancel_and_cross_request_isolation() {
    // 12 tokens at 8ms/token so disconnecting clients reliably drop mid-stream while
    // completing requests run concurrently across constrained and unconstrained modes.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 4, 5, 6, 3],
        per_token_delay: Duration::from_millis(8),
        ..xe_scheduler::MockScript::default()
    });
    let state = json_test_state(handle.clone());
    let address = spawn_server(state).await;

    // Duplicate/non-existent cancels must be safe and idempotent.
    handle.cancel(999_999);
    handle.cancel(999_999);

    let mut tasks = Vec::new();
    // 4 mid-stream disconnecting SSE clients.
    for _ in 0..4 {
        tasks.push(tokio::task::spawn_blocking(move || {
            let body = json!({
                "model": "xengine-json-test",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true,
                "response_format": {"type": "json_object"}
            })
            .to_string();
            let mut stream = TcpStream::connect(address).expect("connect");
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .expect("timeout");
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(req.as_bytes()).expect("write");
            let mut buf = [0u8; 256];
            let _ = stream.read(&mut buf);
            drop(stream);
        }));
    }

    // 4 completing constrained requests + 4 completing unconstrained requests.
    let mut results = Vec::new();
    for idx in 0..8 {
        let constrained = idx % 2 == 0;
        let payload = if constrained {
            json!({
                "model": "xengine-json-test",
                "messages": [{"role": "user", "content": "hello"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "ok_flag",
                        "strict": true,
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                            "additionalProperties": false
                        }
                    }
                }
            })
        } else {
            json!({
                "model": "xengine-json-test",
                "messages": [{"role": "user", "content": "hello"}]
            })
        }
        .to_string();
        results.push((
            constrained,
            tokio::task::spawn_blocking(move || {
                http(address, "POST", "/v1/chat/completions", Some(&payload), &[])
            }),
        ));
    }

    for t in tasks {
        t.await.expect("disconnect task");
    }
    for (constrained, task) in results {
        let (status, _, body) = task.await.expect("complete task");
        assert_eq!(
            status, 200,
            "unexpected status for constrained={constrained}: {body}"
        );
        let parsed: Value = serde_json::from_str(&body).expect("json");
        let content = parsed["choices"][0]["message"]["content"]
            .as_str()
            .expect("content");
        if constrained {
            let obj: Value = serde_json::from_str(content)
                .unwrap_or_else(|e| panic!("constrained output corrupted `{content}`: {e}"));
            assert_eq!(obj, json!({"ok": true}));
        } else {
            assert!(
                content.starts_with("hello"),
                "unconstrained output contaminated by constrained request: `{content}`"
            );
        }
    }

    // Wait briefly for cancelled streams to drain and confirm zero leaked active/waiting gauges.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let (status, _, metrics_body) =
            tokio::task::spawn_blocking(move || http(address, "GET", "/metrics", None, &[]))
                .await
                .expect("metrics");
        assert_eq!(status, 200);
        if metrics_body.contains("xengine:num_requests_running 0\n")
            && metrics_body.contains("xengine:num_requests_waiting 0\n")
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "leaked running/waiting requests after disconnects:\n{metrics_body}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn mid_stream_worker_fault_transitions_probes_and_rejects_new_traffic() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3, 4],
        fail_after: Some(2),
        per_token_delay: Duration::from_millis(2),
        ..xe_scheduler::MockScript::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let stream_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": true
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status, 200);
    assert!(
        body.contains("engine_faulted"),
        "expected fault event in SSE: {body}"
    );
    assert!(
        body.contains("data: [DONE]"),
        "expected [DONE] after fault: {body}"
    );

    // Probes must immediately reflect Faulted state (never claim healthy while faulted).
    let (livez_status, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/livez", None, &[]))
            .await
            .expect("livez");
    let (health_status, _, health_body) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/health", None, &[]))
            .await
            .expect("health");
    let (ready_status, _, _) =
        tokio::task::spawn_blocking(move || http(address, "GET", "/ready", None, &[]))
            .await
            .expect("ready");
    assert_eq!(livez_status, 200);
    assert_eq!(health_status, 503, "health_body={health_body}");
    assert_eq!(ready_status, 503);

    // Subsequent inference requests must fail fast with 503 engine_faulted.
    let followup_req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&followup_req),
            &[],
        )
    })
    .await
    .expect("followup");
    assert_eq!(status, 503, "expected 503 after fault, got {body}");
    assert!(body.contains("engine_faulted"), "body={body}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn non_streaming_usage_reports_prompt_tokens_details_cached_tokens() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        finish: LoopFinishReason::StopToken,
        cached_tokens: 128,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello world"}],
        "stream": false
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&req), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "body={body}");
    let parsed: Value = serde_json::from_str(&body).expect("valid json");
    assert_eq!(
        parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
        128
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test]
async fn streaming_usage_reports_prompt_tokens_details_cached_tokens() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        finish: LoopFinishReason::StopToken,
        cached_tokens: 256,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    let req = json!({
        "model": "xengine-test",
        "messages": [{"role": "user", "content": "hello world"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    })
    .to_string();
    let (status, _, body) = tokio::task::spawn_blocking(move || {
        http(address, "POST", "/v1/chat/completions", Some(&req), &[])
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "body={body}");
    let usage_event = body
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|ev| ev.get("usage").is_some())
        .expect("usage SSE chunk");
    assert_eq!(
        usage_event["usage"]["prompt_tokens_details"]["cached_tokens"],
        256
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_string_reports_prompt_tokens_details_cached_tokens_in_stream_and_non_stream() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2, 3], // decodes to "hello world !"
        per_token_delay: Duration::from_millis(5),
        cached_tokens: 96,
        ..Default::default()
    });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let address = spawn_server(state).await;

    // Streaming stop-string termination must still report cached_tokens.
    let stream_req = chat_body(
        "hi",
        true,
        r#","max_tokens":16,"stop":["world"],"stream_options":{"include_usage":true}"#,
    );
    let (status_s, _, sse) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status_s, 200, "sse={sse}");
    assert!(sse.contains("\"finish_reason\":\"stop\""), "sse={sse}");
    assert!(!sse.contains("world"), "stop string must be clipped: {sse}");
    let usage_event = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .find(|ev| ev.get("usage").is_some())
        .expect("usage SSE chunk on stop-string termination");
    assert_eq!(
        usage_event["usage"]["prompt_tokens_details"]["cached_tokens"],
        96
    );

    // Non-streaming stop-string termination must also report cached_tokens.
    let non_stream_req = chat_body("hi", false, r#","max_tokens":16,"stop":["world"]"#);
    let (status_ns, _, body_ns) = tokio::task::spawn_blocking(move || {
        http(
            address,
            "POST",
            "/v1/chat/completions",
            Some(&non_stream_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status_ns, 200, "body={body_ns}");
    let parsed: Value = serde_json::from_str(&body_ns).expect("valid json");
    assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
    assert!(
        !parsed["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .contains("world"),
        "stop string must be clipped: {body_ns}"
    );
    assert_eq!(
        parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
        96
    );

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

fn tiny_png_data_url(width: u32, height: u32) -> String {
    let mut png = Vec::with_capacity(33);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&width.to_be_bytes());
    png.extend_from_slice(&height.to_be_bytes());
    png.extend_from_slice(&[8, 2, 0, 0, 0]);
    png.extend_from_slice(&[0, 0, 0, 0]);
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b64 = String::with_capacity(png.len().div_ceil(3) * 4);
    for chunk in png.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(chunk.get(1).copied().unwrap_or(0));
        let b2 = u32::from(chunk.get(2).copied().unwrap_or(0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        b64.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        b64.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        b64.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        b64.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    format!("data:image/png;base64,{b64}")
}

fn vision_test_state(
    model_config_json: &str,
    extra_added_tokens: &str,
    handle: Option<ServeLoopHandle>,
) -> Arc<AppState> {
    static COUNTER: AtomicU64 = AtomicU64::new(100_000);
    let dir = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_serve_mm_tok_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    let tok_json = format!(
        r#"{{
          "version": "1.0",
          "truncation": null,
          "padding": null,
          "added_tokens": [
            {{"id": 10, "content": "<｜begin▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 11, "content": "<｜end▁of▁sentence｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 12, "content": "<｜System｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 13, "content": "<｜User｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}},
            {{"id": 14, "content": "<｜Assistant｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}
            {extra_added_tokens}
          ],
          "normalizer": null,
          "pre_tokenizer": {{"type": "Whitespace"}},
          "post_processor": null,
          "decoder": null,
          "model": {{
            "type": "WordLevel",
            "vocab": {{
              "[UNK]": 0, "hello": 1, "world": 2, "!": 3, "hi": 4,
              "<｜begin▁of▁sentence｜>": 10, "<｜end▁of▁sentence｜>": 11,
              "<｜System｜>": 12, "<｜User｜>": 13, "<｜Assistant｜>": 14
            }},
            "unk_token": "[UNK]"
          }}
        }}"#
    );
    std::fs::write(dir.0.join("tokenizer.json"), tok_json).expect("write tokenizer");
    std::fs::write(dir.0.join("config.json"), model_config_json).expect("write config");
    let tokenizer = Tokenizer::from_model_dir(&dir.0).expect("load vision tokenizer");
    let phase_arc = if let Some(ref h) = handle {
        h.set_state(EngineState::Ready);
        h.state_arc()
    } else {
        Arc::new(AtomicU8::new(EngineState::Ready as u8))
    };
    Arc::new(AppState {
        phase: phase_arc,
        handle: Mutex::new(handle),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer,
        served_model_name: "xengine-mm-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multimodal_chat_completions_accepts_vision_models_and_rejects_text_only_or_unsupported() {
    let img_url = tiny_png_data_url(64, 64);

    // 1. Text-only model rejects image_url with HTTP 400.
    let text_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let text_addr = spawn_server(test_state(EngineState::Ready, Some(text_handle.clone()))).await;
    let img_req = json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": img_url}}
            ]
        }],
        "stream": false,
        "max_tokens": 4
    })
    .to_string();
    let img_req_clone = img_req.clone();
    let (status_txt, _, body_txt) = tokio::task::spawn_blocking(move || {
        http(
            text_addr,
            "POST",
            "/v1/chat/completions",
            Some(&img_req_clone),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status_txt, 400,
        "text-only must reject image_url: {body_txt}"
    );
    text_handle.shutdown();
    let _ = text_handle.join(Duration::from_secs(2));

    // 2. Qwen4 vision model accepts image_url and rejects audio.
    let qwen_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        ..Default::default()
    });
    let qwen_cfg = r#"{
        "model_type": "qwen4_moe",
        "language_model_only": false,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
        }
    }"#;
    let qwen_added = r#",
        {"id": 248044, "content": "<|im_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248045, "content": "<|im_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248053, "content": "<|vision_start|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248054, "content": "<|vision_end|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248056, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
        {"id": 248057, "content": "<|video_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    "#;
    let qwen_addr = spawn_server(vision_test_state(
        qwen_cfg,
        qwen_added,
        Some(qwen_handle.clone()),
    ))
    .await;
    let img_req_q = img_req.clone();
    let (status_q, _, body_q) = tokio::task::spawn_blocking(move || {
        http(
            qwen_addr,
            "POST",
            "/v1/chat/completions",
            Some(&img_req_q),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(
        status_q, 200,
        "Qwen4 vision must accept image_url: {body_q}"
    );

    let audio_req = json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "input_audio", "text": "x"}]
        }],
        "stream": false
    })
    .to_string();
    let (status_aud, _, body_aud) = tokio::task::spawn_blocking(move || {
        http(
            qwen_addr,
            "POST",
            "/v1/chat/completions",
            Some(&audio_req),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(status_aud, 400, "audio must still be rejected: {body_aud}");
    qwen_handle.shutdown();
    let _ = qwen_handle.join(Duration::from_secs(2));

    // 3. DeepSeek-V4.1 vision model accepts image_url and rejects video_url.
    let ds_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        ..Default::default()
    });
    let ds_cfg = r#"{
        "model_type": "deepseek_v41",
        "image_token_id": 129264,
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936
        }
    }"#;
    let ds_added = r#",
        {"id": 129264, "content": "<｜deepseek_image｜>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
    "#;
    let ds_addr = spawn_server(vision_test_state(ds_cfg, ds_added, Some(ds_handle.clone()))).await;
    let (status_ds, _, body_ds) = tokio::task::spawn_blocking(move || {
        http(ds_addr, "POST", "/v1/chat/completions", Some(&img_req), &[])
    })
    .await
    .expect("join");
    assert_eq!(
        status_ds, 200,
        "DeepSeek-V4.1 vision must accept image_url: {body_ds}"
    );

    let vid_req = json!({
        "messages": [{
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": [tiny_png_data_url(32, 32)]}}]
        }],
        "stream": false
    })
    .to_string();
    let (status_vid, _, body_vid) = tokio::task::spawn_blocking(move || {
        http(ds_addr, "POST", "/v1/chat/completions", Some(&vid_req), &[])
    })
    .await
    .expect("join");
    assert_eq!(
        status_vid, 400,
        "DeepSeek-V4.1 image-only model must reject video_url: {body_vid}"
    );
    ds_handle.shutdown();
    let _ = ds_handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_kv_retention_and_step_stats_endpoints_work_end_to_end() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    handle
        .metrics()
        .record_step_roofline(xe_scheduler::StepRooflineSample {
            ts_ms: 1_700_000_000_000,
            is_decode: false,
            batch_size: 2,
            uncached_tokens: 512,
            cached_tokens: 1024,
            restored_tokens: 0,
            step_ms: 18.5,
        });
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(state).await;

    // 1. Acquire branch refcounts (accepts 16-hex external hashes).
    let acq = json!({
        "op": "branch_acquire",
        "branch_id": "sess-1:b0",
        "block_hashes": ["0123456789abcdef", "fedcba9876543210"],
        "ttl_ms": 60000
    })
    .to_string();
    let (st1, _, b1) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/kv/retention", Some(&acq), &[])
    })
    .await
    .expect("join");
    assert_eq!(st1, 200, "branch_acquire failed: {b1}");
    let v1: Value = serde_json::from_str(&b1).expect("json");
    assert_eq!(v1["active_branches"], 1);
    assert_eq!(v1["tracked_hashes"], 2);

    // 2. Compaction releases stale block while keeping shared root.
    let rel = json!({
        "op": "branch_release",
        "branch_id": "sess-1:b0",
        "block_hashes": ["fedcba9876543210"]
    })
    .to_string();
    let (st2, _, b2) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/kv/retention", Some(&rel), &[])
    })
    .await
    .expect("join");
    assert_eq!(st2, 200, "branch_release failed: {b2}");
    let v2: Value = serde_json::from_str(&b2).expect("json");
    assert_eq!(v2["active_branches"], 1);
    assert_eq!(v2["tracked_hashes"], 1);

    // 3. Invalid hash fails loudly with HTTP 400.
    let bad = json!({"op": "pin_root", "block_hashes": ["bad"]}).to_string();
    let (st3, _, _) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/kv/retention", Some(&bad), &[])
    })
    .await
    .expect("join");
    assert_eq!(st3, 400);

    // 4. GET /admin/step-stats returns recorded Roofline step summary.
    let (st4, _, b4) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/admin/step-stats", None, &[]))
            .await
            .expect("join");
    assert_eq!(st4, 200, "step-stats failed: {b4}");
    let v4: Value = serde_json::from_str(&b4).expect("json");
    assert_eq!(v4["prefill_steps"], 1);
    assert_eq!(v4["prefill_only_us_total"], 18500);
    assert_eq!(v4["decode_only_us_total"], 0);
    assert_eq!(v4["mixed_step_us_total"], 0);
    assert_eq!(v4["spec_mixed_staged_total"], 0);
    assert_eq!(v4["first_token_splits_total"], 0);
    assert_eq!(v4["first_schedule_wait_us_total"], 0);
    assert_eq!(v4["schedule_to_first_token_us_total"], 0);
    assert_eq!(v4["spec_mixed_decode_fallback_total"], 0);
    assert_eq!(v4["prefill_uncached_tokens_total"], 512);
    assert_eq!(v4["samples"].as_array().map(Vec::len), Some(1));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_pd_role_monotonic_epoch_drain_and_metrics_work() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state(EngineState::Ready, Some(handle.clone()));
    let addr = spawn_server(state.clone()).await;

    // 1. Default role is mixed at epoch 0.
    let (st0, _, b0) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/admin/pd-role", None, &[]))
            .await
            .expect("join");
    assert_eq!(st0, 200);
    let v0: Value = serde_json::from_str(&b0).expect("json");
    assert_eq!(v0["role"], "mixed");
    assert_eq!(v0["epoch"], 0);
    assert_eq!(v0["draining_decode"], false);

    // Configure 2 node-scoped EP extra replicas to verify automatic P/D linkage.
    *state.pd_role.lock().expect("lock") = PdRoleState::with_ep_config("group", 2);

    // 2. Switch mixed -> decode at epoch 1 (retains configured 2 EP extra slots).
    let to_d = json!({"role": "decode", "epoch": 1}).to_string();
    let (st1, _, b1) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/pd-role", Some(&to_d), &[]))
            .await
            .expect("join");
    assert_eq!(st1, 200, "decode switch failed: {b1}");
    let v1: Value = serde_json::from_str(&b1).expect("json");
    assert_eq!(v1["role"], "decode");
    assert_eq!(v1["epoch"], 1);
    assert_eq!(v1["draining_decode"], false);
    assert_eq!(v1["ep_active_extra_replicas"], 2);
    assert_eq!(v1["weight_migration_bytes"], 0);

    // 3. Switch decode -> prefill at epoch 2 enters non-destructive drain and masks EP extra slots to 0.
    let to_p = json!({"role": "prefill", "epoch": 2, "drain_timeout_secs": 30}).to_string();
    let (st2, _, b2) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/pd-role", Some(&to_p), &[]))
            .await
            .expect("join");
    assert_eq!(st2, 200, "d->p switch failed: {b2}");
    let v2: Value = serde_json::from_str(&b2).expect("json");
    assert_eq!(v2["role"], "prefill");
    assert_eq!(v2["epoch"], 2);
    assert_eq!(v2["draining_decode"], true);
    assert_eq!(v2["ep_active_extra_replicas"], 0);
    assert_eq!(state.phase(), EngineState::Ready);

    // 4. Stale epoch OR same-epoch role change (even with finish_drain=true) must be rejected with HTTP 409.
    let stale = json!({"role": "decode", "epoch": 1}).to_string();
    let (st3, _, _) = tokio::task::spawn_blocking(move || {
        http(addr, "POST", "/admin/pd-role", Some(&stale), &[])
    })
    .await
    .expect("join");
    assert_eq!(st3, 409);

    let same_epoch_role_change =
        json!({"role": "decode", "epoch": 2, "finish_drain": true}).to_string();
    let (st3b, _, _) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/admin/pd-role",
            Some(&same_epoch_role_change),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st3b, 409);
    assert_eq!(state.pd_role_snapshot().role, ReplicaPdRole::Prefill);
    assert!(state.pd_role_snapshot().draining_decode);

    // 5. Complete drain at epoch 2 clears draining_decode and updates /metrics.
    let fin = json!({"role": "prefill", "epoch": 2, "finish_drain": true}).to_string();
    let (st4, _, b4) =
        tokio::task::spawn_blocking(move || http(addr, "POST", "/admin/pd-role", Some(&fin), &[]))
            .await
            .expect("join");
    assert_eq!(st4, 200, "finish_drain failed: {b4}");
    let v4: Value = serde_json::from_str(&b4).expect("json");
    assert_eq!(v4["draining_decode"], false);

    let (stm, _, prom) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert_eq!(stm, 200);
    assert!(prom.contains("xengine:pd_role_epoch 2\n"));
    assert!(prom.contains("xengine:pd_role_draining_decode 0\n"));
    assert!(prom.contains("xengine:pd_role_info{role=\"prefill\"} 1\n"));
    assert!(prom.contains("xengine:pd_role_ep_active_extra_replicas 0\n"));
    assert!(prom.contains("xengine:step_prefill_restored_tokens_total "));

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn cli_parses_node_scoped_ep_flags_and_rejects_invalid_scope() {
    let dir = std::env::temp_dir().join(format!("xengine_ep_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--ep-placement-scope".into(),
        "node".into(),
        "--ep-active-extra-replicas".into(),
        "2".into(),
    ];
    let parsed = ServeArgs::parse_with_env(&argv, None, None).expect("valid ep args");
    assert_eq!(parsed.ep_placement_scope, "node");
    assert_eq!(parsed.ep_active_extra_replicas, 2);

    let bad: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--ep-placement-scope".into(),
        "rack".into(),
    ];
    assert!(ServeArgs::parse_with_env(&bad, None, None).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_hot_reload_defaults_false_and_parses_enable_flag() {
    let dir = std::env::temp_dir().join(format!("xengine_hr_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let base: Vec<String> = vec!["--model-dir".into(), dir.to_string_lossy().into_owned()];
    let defaults = ServeArgs::parse_with_env(&base, None, None).expect("default args");
    assert!(!defaults.enable_hot_reload);

    let enabled_argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--enable-hot-reload".into(),
    ];
    let enabled = ServeArgs::parse_with_env(&enabled_argv, None, None).expect("enabled args");
    assert!(enabled.enable_hot_reload);

    let disabled_argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--enable-hot-reload".into(),
        "--no-enable-hot-reload".into(),
    ];
    let disabled = ServeArgs::parse_with_env(&disabled_argv, None, None).expect("disabled args");
    assert!(!disabled.enable_hot_reload);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_hot_reload_enforces_opt_in_validation_and_roundtrip() {
    // 1) Disabled by default -> HTTP 403 hot_reload_disabled.
    let disabled_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let disabled_addr = spawn_server(test_state(
        EngineState::Ready,
        Some(disabled_handle.clone()),
    ))
    .await;
    let (st_off, _, body_off) = tokio::task::spawn_blocking(move || {
        http(
            disabled_addr,
            "POST",
            "/admin/hot-reload",
            Some(r#"{"action":"ping"}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_off, 403, "expected 403 when disabled: {body_off}");
    assert!(body_off.contains("hot_reload_disabled"), "{body_off}");
    disabled_handle.shutdown();
    let _ = disabled_handle.join(Duration::from_secs(2));

    // 2) Enabled -> rejects invalid action (400) and succeeds on ping (200) via ServeLoop.
    let enabled_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    enabled_handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: enabled_handle.state_arc(),
        handle: Mutex::new(Some(enabled_handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: true,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-hr-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let enabled_addr = spawn_server(state).await;

    let (st_bad, _, body_bad) = tokio::task::spawn_blocking(move || {
        http(
            enabled_addr,
            "POST",
            "/admin/hot-reload",
            Some(r#"{"action":"drop_database"}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_bad, 400, "invalid action must be 400: {body_bad}");
    assert!(body_bad.contains("invalid_action"), "{body_bad}");

    let (st_ok, _, body_ok) = tokio::task::spawn_blocking(move || {
        http(
            enabled_addr,
            "POST",
            "/admin/hot-reload",
            Some(r#"{"action":"ping","flush_prefix_cache":true}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_ok, 200, "ping hot reload must succeed: {body_ok}");
    assert!(body_ok.contains("\"ok\":true"), "{body_ok}");

    enabled_handle.shutdown();
    let _ = enabled_handle.join(Duration::from_secs(2));
}

#[test]
fn cli_parses_shared_l2_flags_and_pull_hint_header() {
    let dir = std::env::temp_dir().join(format!("xengine_l2_cli_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let argv: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--shared-l2-backend".into(),
        "mooncake".into(),
        "--shared-l2-master".into(),
        "127.0.0.1:50051".into(),
        "--shared-l2-metadata-server".into(),
        "http://127.0.0.1:8089/metadata".into(),
        "--shared-l2-protocol".into(),
        "rdma".into(),
        "--shared-l2-segment-mb".into(),
        "8192".into(),
        "--shared-l2-min-pull-tokens".into(),
        "1024".into(),
    ];
    let parsed = ServeArgs::parse_with_env(&argv, None, None).expect("valid shared_l2 args");
    assert!(parsed.shared_l2.is_enabled());
    assert_eq!(parsed.shared_l2.backend, "mooncake");
    assert_eq!(parsed.shared_l2.master_addr, "127.0.0.1:50051");
    assert_eq!(
        parsed.shared_l2.metadata_server,
        "http://127.0.0.1:8089/metadata"
    );
    assert_eq!(parsed.shared_l2.protocol, "rdma");
    assert_eq!(parsed.shared_l2.segment_mb, 8192);
    assert_eq!(parsed.shared_l2.min_pull_tokens, 1024);

    let bad: Vec<String> = vec![
        "--model-dir".into(),
        dir.to_string_lossy().into_owned(),
        "--shared-l2-backend".into(),
        "mooncake".into(),
        "--shared-l2-master".into(),
        "127.0.0.1:50051".into(),
    ];
    assert!(ServeArgs::parse_with_env(&bad, None, None).is_err());

    let mut hdrs = HeaderMap::new();
    assert_eq!(extract_kv_pull_hint_tokens(&hdrs), 0);
    hdrs.insert("x-nebula-kv-pull-hint", HeaderValue::from_static("4096"));
    assert_eq!(extract_kv_pull_hint_tokens(&hdrs), 4096);
    hdrs.insert(
        "x-nebula-kv-pull-hint",
        HeaderValue::from_static("tokens=8192;source=shared_l2"),
    );
    assert_eq!(extract_kv_pull_hint_tokens(&hdrs), 8192);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn admin_pd_role_hot_switches_node_scoped_ep_lut_via_serve_loop() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    handle.set_state(EngineState::Ready);
    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-ep-pd-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: true,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::with_ep_config("node", 4)),
        identity: RuntimeIdentity::default_for_test(),
    });
    let addr = spawn_server(state).await;

    let (st_prefill, _, body_prefill) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/admin/pd-role",
            Some(r#"{"role":"prefill","epoch":1}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_prefill, 200, "prefill switch failed: {body_prefill}");
    let v_p: Value = serde_json::from_str(&body_prefill).expect("json");
    assert_eq!(v_p["ep_active_extra_replicas"], 0);
    assert_eq!(v_p["worker_lut_synced"], true);
    assert_eq!(v_p["weight_migration_bytes"], 0);

    let (st_decode, _, body_decode) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/admin/pd-role",
            Some(r#"{"role":"decode","epoch":2,"ep_active_extra_replicas":4,"participating_nodes":2}"#),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(st_decode, 200, "decode switch failed: {body_decode}");
    let v_d: Value = serde_json::from_str(&body_decode).expect("json");
    assert_eq!(v_d["ep_active_extra_replicas"], 4);
    assert_eq!(v_d["worker_lut_synced"], true);

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn ascend_950pr_attention_dp_width_scales_default_step_tokens() {
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 8, true, true),
        Ok(2)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 8, true, false),
        Ok(1)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(1, 8, true, true),
        Ok(1)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 8, false, true),
        Ok(1)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(0, 16, true, false),
        Ok(2)
    );
    assert_eq!(
        cli::resolve_ascend_attention_dp_width(4, 16, true, false),
        Ok(4)
    );

    let dsv41_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_dsv41_dp2_{}", std::process::id())),
    );
    std::fs::create_dir_all(&dsv41_dir.0).expect("dsv41 temp dir");
    std::fs::write(
        dsv41_dir.0.join("config.json"),
        r#"{"model_type":"deepseek_v41"}"#,
    )
    .expect("write dsv41 config");
    let model_path = dsv41_dir.0.to_str().expect("utf8 path").to_owned();

    let args_950 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("950pr dp2 default parse");
    assert_eq!(args_950.attention_dp_width, 2);
    assert_eq!(args_950.max_step_tokens, 8_192);
    assert_eq!(args_950.engine_config(None).launch.attention_dp_width, 2);

    let args_910 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        false,
    )
    .expect("910c dp1 default parse");
    assert_eq!(args_910.attention_dp_width, 1);
    assert_eq!(args_910.max_step_tokens, 4_096);
    assert_eq!(args_910.engine_config(None).launch.attention_dp_width, 1);

    // [P2-5] Invalid or world_size-incompatible Ascend DP sizes must fail explicitly.
    let err_dp4_on_w8 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        4,
        true,
    )
    .expect_err("DP=4 on world_size=8 must be rejected");
    assert!(err_dp4_on_w8.contains("XENGINE_ASCEND_DP_SIZE=4"));

    let err_dp3 = ServeArgs::parse_with_ascend_dp_env(
        &["--model-dir".to_owned(), model_path.clone()],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        3,
        true,
    )
    .expect_err("DP=3 must be rejected");
    assert!(err_dp3.contains("XENGINE_ASCEND_DP_SIZE=3"));

    // [Wave29-P2] Explicit `--attention-dp-width` CLI overrides on Ascend must enforce the same
    // `(world_size, dp_width)` topology table as env resolution and Python worker `resolve_ascend_dp_size`.
    let err_cli_w8_dp4 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "4".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect_err("Ascend --world-size 8 --attention-dp-width 4 must be rejected");
    assert!(err_cli_w8_dp4.contains("unsupported Ascend attention DP topology"));

    let err_cli_w4_dp2 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "4".to_owned(),
            "--attention-dp-width".to_owned(),
            "2".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect_err("Ascend --world-size 4 --attention-dp-width 2 must be rejected");
    assert!(err_cli_w4_dp2.contains("unsupported Ascend attention DP topology"));

    let ok_cli_w8_dp1 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "1".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Ascend --world-size 8 --attention-dp-width 1 must succeed");
    assert_eq!(ok_cli_w8_dp1.attention_dp_width, 1);

    let ok_cli_w8_dp2 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "2".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Ascend --world-size 8 --attention-dp-width 2 must succeed");
    assert_eq!(ok_cli_w8_dp2.attention_dp_width, 2);

    let ok_cli_w16_dp4 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            model_path,
            "--world-size".to_owned(),
            "16".to_owned(),
            "--attention-dp-width".to_owned(),
            "4".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Ascend --world-size 16 --attention-dp-width 4 must succeed");
    assert_eq!(ok_cli_w16_dp4.attention_dp_width, 4);

    // [Wave29B-P2] Non-DeepSeek-V4.1 Ascend models (e.g. Qwen4) do NOT implement multi-group
    // Attention DP and must reject `--attention-dp-width > 1` while accepting `1`.
    let qwen_model_dir = TempModelDir(
        std::env::temp_dir().join(format!("xengine_qwen4_dp1_{}", std::process::id())),
    );
    std::fs::create_dir_all(&qwen_model_dir.0).expect("create qwen model dir");
    std::fs::write(
        qwen_model_dir.0.join("config.json"),
        r#"{"model_type":"qwen3_5_moe","architectures":["Qwen3_5MoeForConditionalGeneration"]}"#,
    )
    .expect("write qwen config.json");
    let qwen_path = qwen_model_dir.0.to_string_lossy().into_owned();

    let err_qwen_dp2 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            qwen_path.clone(),
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "2".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect_err("Qwen4 Ascend --world-size 8 --attention-dp-width 2 must be rejected");
    assert!(
        err_qwen_dp2.contains("non-DeepSeek-V4.1"),
        "unexpected error: {err_qwen_dp2}"
    );

    let ok_qwen_dp1 = ServeArgs::parse_with_ascend_dp_env(
        &[
            "--model-dir".to_owned(),
            qwen_path,
            "--world-size".to_owned(),
            "8".to_owned(),
            "--attention-dp-width".to_owned(),
            "1".to_owned(),
        ],
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        true,
    )
    .expect("Qwen4 Ascend --world-size 8 --attention-dp-width 1 must succeed");
    assert_eq!(ok_qwen_dp1.attention_dp_width, 1);
}

#[test]
fn serve_http_handlers_never_block_tokio_workers_on_sync_submit() {
    let serve_src = include_str!("../serve.rs");
    assert!(
        !serve_src.contains("handle.submit("),
        "[Server-NoBlockingSubmit] Async HTTP handlers in serve.rs must never call blocking \
         ServeLoopHandle::submit() | Blocking std::sync::mpsc::Receiver::recv() freezes all 8 \
         Tokio worker threads while an engine step executes, serializing C32/C64 bursts into \
         250ms waves | Fix: call submit_request_async(&handle, ...).await via submit_with_reply."
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_submit_disconnect_before_admission_auto_cancels_request() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1, 2],
        per_token_delay: Duration::from_millis(1),
        ..Default::default()
    });
    let (started1_tx, started1_rx) = tokio::sync::oneshot::channel();
    let started1_tx = std::sync::Mutex::new(Some(started1_tx));
    let (unblock1_tx, unblock1_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let unblock1_rx = std::sync::Mutex::new(Some(unblock1_rx));
    let (done1_tx, done1_rx) = tokio::sync::oneshot::channel();
    let done1_tx = std::sync::Mutex::new(Some(done1_tx));

    let req1 = xe_scheduler::SubmitRequest {
        prompt_tokens: vec![10, 11],
        cache_key_tokens: None,
        multimodal: None,
        max_new_tokens: 2,
        sampling: xe_scheduler::SamplingParams::default(),
        constraint: None,
        kv_pull_hint_tokens: 0,
        sink: Arc::new(move |ev| match ev {
            xe_scheduler::LoopEvent::Token { .. } => {
                if let Some(tx) = started1_tx.lock().expect("lock").take() {
                    let _ = tx.send(());
                    if let Some(rx) = unblock1_rx.lock().expect("lock").take() {
                        let _ = rx.recv();
                    }
                }
            }
            xe_scheduler::LoopEvent::Finished { .. } | xe_scheduler::LoopEvent::Failed { .. } => {
                if let Some(tx) = done1_tx.lock().expect("lock").take() {
                    let _ = tx.send(());
                }
            }
        }),
    };
    let (_id1, _guard1) = super::submit_request_async(&handle, req1)
        .await
        .expect("admit req1");
    started1_rx
        .await
        .expect("mock loop paused inside req1 step");

    // Enqueue req2 while the serve loop thread is paused inside req1's step, then drop the
    // submit future before unblocking the serve loop (deterministic pre-admission disconnect).
    let leaked_tokens = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let leaked_tokens_sink = Arc::clone(&leaked_tokens);
    let req2 = xe_scheduler::SubmitRequest {
        prompt_tokens: vec![20, 21],
        cache_key_tokens: None,
        multimodal: None,
        max_new_tokens: 4,
        sampling: xe_scheduler::SamplingParams::default(),
        constraint: None,
        kv_pull_hint_tokens: 0,
        sink: Arc::new(move |ev| {
            if matches!(ev, xe_scheduler::LoopEvent::Token { .. }) {
                leaked_tokens_sink.fetch_add(1, Ordering::Relaxed);
            }
        }),
    };
    let timed_out = tokio::time::timeout(
        Duration::from_millis(5),
        super::submit_request_async(&handle, req2),
    )
    .await;
    assert!(
        timed_out.is_err(),
        "req2 must remain queued while loop thread is paused"
    );

    let _ = unblock1_tx.send(());
    done1_rx.await.expect("req1 finished");
    tokio::time::sleep(Duration::from_millis(15)).await;
    assert_eq!(
        leaked_tokens.load(Ordering::Relaxed),
        0,
        "disconnected async submission must be auto-cancelled before generating tokens"
    );
    assert_eq!(
        handle.metrics().cancelled.load(Ordering::Relaxed),
        1,
        "CancelGuard dropped inside unconsumed oneshot must record cancellation"
    );
    handle.shutdown();
}

fn header_value<'a>(raw_headers: &'a str, name: &str) -> Option<&'a str> {
    let target = name.to_ascii_lowercase();
    for line in raw_headers.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case(&target)
        {
            return Some(v.trim());
        }
    }
    None
}

fn test_state_with_identity(
    phase: EngineState,
    handle: Option<ServeLoopHandle>,
    api_key: Option<&str>,
    identity: RuntimeIdentity,
) -> Arc<AppState> {
    let phase_arc = if let Some(ref h) = handle {
        h.set_state(phase);
        h.state_arc()
    } else {
        Arc::new(AtomicU8::new(phase as u8))
    };
    Arc::new(AppState {
        phase: phase_arc,
        handle: Mutex::new(handle),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: api_key.map(|k| SecretToken::new(k.to_owned())),
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: false,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity,
    })
}

#[test]
fn runtime_identity_validation_rejects_unknown_and_leaky_values() {
    use super::version::{InstanceId, VerifiedCommitSha, VerifiedImageDigest};

    // Valid commits normalize to lowercase hex.
    assert_eq!(
        VerifiedCommitSha::parse("2D4FB9AC0").map(|v| v.as_str().to_owned()),
        Some("2d4fb9ac0".to_owned())
    );
    let sha40 = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678";
    assert_eq!(
        VerifiedCommitSha::parse(sha40).map(|v| v.as_str().to_owned()),
        Some(sha40.to_owned())
    );

    // Invalid / unknown / host-leaking commit values are rejected.
    for bad_commit in [
        "",
        "   ",
        "unknown",
        "UNKNOWN",
        "0000000",
        "0000000000000000000000000000000000000000",
        "abc123",
        "g123456",
        "v1.7.5",
        "/home/user/XEngine",
        "node-01.internal:43537",
    ] {
        assert!(
            VerifiedCommitSha::parse(bad_commit).is_none(),
            "commit `{bad_commit}` must be rejected as unverifiable"
        );
    }

    // Valid OCI digests normalize to lowercase `<algo>:<hex>`.
    let sha256_valid = format!("SHA256:{}", "AB".repeat(32));
    assert_eq!(
        VerifiedImageDigest::parse(&sha256_valid).map(|v| v.as_str().to_owned()),
        Some(format!("sha256:{}", "ab".repeat(32)))
    );
    let sha512_valid = format!("sha512:{}", "cd".repeat(64));
    assert_eq!(
        VerifiedImageDigest::parse(&sha512_valid).map(|v| v.as_str().to_owned()),
        Some(sha512_valid.clone())
    );

    // Registry URLs, tags, unknown, and all-zero digests are rejected (prevents host leakage).
    for bad_digest in [
        "",
        "unknown",
        "xengine:v1.7.5",
        &format!("registry.internal:5000/xengine@sha256:{}", "ab".repeat(32)),
        &format!("sha256:{}", "00".repeat(32)),
        "sha256:abcd",
        &format!("md5:{}", "ab".repeat(16)),
    ] {
        assert!(
            VerifiedImageDigest::parse(bad_digest).is_none(),
            "digest `{bad_digest}` must be rejected"
        );
    }

    // Opaque instance ID format contains zero host/IP/path/PID information.
    let id_a = InstanceId::generate();
    let id_b = InstanceId::generate();
    assert_ne!(id_a, id_b);
    for id in [&id_a, &id_b] {
        let s = id.as_str();
        assert_eq!(s.len(), 35);
        assert!(s.starts_with("xe-"));
        assert!(
            s[3..]
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        );
    }

    // `unknown` is never treated as a verifiable version.
    let unverified = RuntimeIdentity::from_raw_provenance(
        Some("unknown"),
        Some("unknown"),
        InstanceId::from_test_seed(42),
    );
    assert!(!unverified.is_verifiable());
    assert_eq!(unverified.version_status(), "unverifiable");
    assert_eq!(unverified.commit_sha(), None);
    assert_eq!(unverified.image_digest(), None);

    // Digest-only provenance is verifiable even without a git commit SHA.
    let digest_only = RuntimeIdentity::from_raw_provenance(
        Some("unknown"),
        Some(&sha256_valid),
        InstanceId::from_test_seed(43),
    );
    assert!(digest_only.is_verifiable());
    assert_eq!(digest_only.version_status(), "verified");
    assert_eq!(digest_only.commit_sha(), None);
    assert_eq!(
        digest_only.image_digest(),
        Some(format!("sha256:{}", "ab".repeat(32)).as_str())
    );
}

#[tokio::test]
async fn version_endpoint_and_chat_headers_cover_valid_missing_auth_streaming_and_non_streaming() {
    use super::version::InstanceId;

    let commit = "2d4fb9ac0123456789abcdef0123456789abcdef";
    let digest = format!("sha256:{}", "1a".repeat(32));
    let instance = InstanceId::from_test_seed(1001);
    let expected_instance = instance.as_str().to_owned();
    let identity = RuntimeIdentity::from_raw_provenance(Some(commit), Some(&digest), instance);

    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let state = test_state_with_identity(
        EngineState::Ready,
        Some(handle.clone()),
        Some("secret-evolith-key"),
        identity,
    );
    let addr = spawn_server(Arc::clone(&state)).await;

    // 1. Access control: unauthenticated `/version` and `/v1/chat/completions` return 401
    //    without leaking version or instance identity headers.
    let (status_unauth, hdrs_unauth, _) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(status_unauth, 401);
    assert!(header_value(&hdrs_unauth, "x-evolith-engine").is_none());
    assert!(header_value(&hdrs_unauth, "x-xengine-commit").is_none());
    assert!(header_value(&hdrs_unauth, "x-xengine-instance-id").is_none());

    let body_non_stream = chat_body("hello", false, "");
    let body_unauth = body_non_stream.clone();
    let (chat_unauth, chat_unauth_hdrs, _) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body_unauth),
            &[],
        )
    })
    .await
    .expect("join");
    assert_eq!(chat_unauth, 401);
    assert!(header_value(&chat_unauth_hdrs, "x-xengine-commit").is_none());
    assert!(header_value(&chat_unauth_hdrs, "x-xengine-instance-id").is_none());

    // 2. Existing `/health` and `/ready` contracts stay unchanged.
    let (h_status, _, h_body) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(h_status, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&h_body).expect("health json"),
        json!({"status": "ok"})
    );

    let auth_hdr = [("Authorization", "Bearer secret-evolith-key")];

    // 3. Authenticated `GET /version` returns verified build metadata and matching headers.
    let (v_status, v_hdrs, v_body) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(v_status, 200);
    let v_json: Value = serde_json::from_str(&v_body).expect("version json");
    assert_eq!(v_json["engine"], "xengine");
    assert_eq!(v_json["engine_version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(v_json["commit_sha"], commit);
    assert_eq!(v_json["image_digest"], digest);
    assert_eq!(v_json["instance_id"], expected_instance);
    assert_eq!(v_json["verifiable"], true);
    assert_eq!(v_json["version_status"], "verified");
    assert_eq!(header_value(&v_hdrs, "x-evolith-engine"), Some("xengine"));
    assert_eq!(header_value(&v_hdrs, "x-xengine-commit"), Some(commit));
    assert_eq!(
        header_value(&v_hdrs, "x-xengine-image-digest"),
        Some(digest.as_str())
    );
    assert_eq!(
        header_value(&v_hdrs, "x-xengine-instance-id"),
        Some(expected_instance.as_str())
    );
    assert_eq!(
        header_value(&v_hdrs, "x-xengine-version-status"),
        Some("verified")
    );

    // 4. Non-streaming Chat Completions keeps OpenAI body intact and exposes identical headers.
    let (ns_status, ns_hdrs, ns_body) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body_non_stream),
            &auth_hdr,
        )
    })
    .await
    .expect("join");
    assert_eq!(ns_status, 200);
    let ns_json: Value = serde_json::from_str(&ns_body).expect("chat json");
    assert_eq!(ns_json["object"], "chat.completion");
    assert!(ns_json.get("instance_id").is_none());
    assert_eq!(header_value(&ns_hdrs, "x-evolith-engine"), Some("xengine"));
    assert_eq!(header_value(&ns_hdrs, "x-xengine-commit"), Some(commit));
    assert_eq!(
        header_value(&ns_hdrs, "x-xengine-image-digest"),
        Some(digest.as_str())
    );
    assert_eq!(
        header_value(&ns_hdrs, "x-xengine-instance-id"),
        Some(expected_instance.as_str())
    );
    assert_eq!(
        header_value(&ns_hdrs, "x-xengine-version-status"),
        Some("verified")
    );

    // 5. Streaming SSE Chat Completions keeps SSE format intact and exposes identical headers.
    let body_stream = chat_body("hello", true, "");
    let (st_status, st_hdrs, st_body) = tokio::task::spawn_blocking(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&body_stream),
            &auth_hdr,
        )
    })
    .await
    .expect("join");
    assert_eq!(st_status, 200);
    assert_eq!(
        header_value(&st_hdrs, "content-type"),
        Some("text/event-stream")
    );
    assert_eq!(st_body.matches("data: [DONE]\n\n").count(), 1);
    assert_eq!(header_value(&st_hdrs, "x-evolith-engine"), Some("xengine"));
    assert_eq!(header_value(&st_hdrs, "x-xengine-commit"), Some(commit));
    assert_eq!(
        header_value(&st_hdrs, "x-xengine-image-digest"),
        Some(digest.as_str())
    );
    assert_eq!(
        header_value(&st_hdrs, "x-xengine-instance-id"),
        Some(expected_instance.as_str())
    );
    assert_eq!(
        header_value(&st_hdrs, "x-xengine-version-status"),
        Some("verified")
    );

    // 6. Admin loopback router also serves `GET /version` with the same auth check.
    let admin_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind admin");
    let admin_addr = admin_listener.local_addr().expect("admin addr");
    let admin_state = Arc::clone(&state);
    tokio::spawn(async move {
        let svc =
            admin_loopback_router(admin_state).into_make_service_with_connect_info::<SocketAddr>();
        let _ = axum::serve(admin_listener, svc).await;
    });
    let (adm_status, _, adm_body) =
        tokio::task::spawn_blocking(move || http(admin_addr, "GET", "/version", None, &auth_hdr))
            .await
            .expect("join");
    assert_eq!(adm_status, 200);
    let adm_json: Value = serde_json::from_str(&adm_body).expect("admin version json");
    assert_eq!(adm_json["instance_id"], expected_instance);

    handle.shutdown();

    // 7. Missing / `unknown` build version is explicitly marked unverifiable and never emits
    //    `unknown` as a valid commit or digest on `/version` or chat completions.
    let unv_instance = InstanceId::from_test_seed(2002);
    let unv_expected_id = unv_instance.as_str().to_owned();
    let unv_identity = RuntimeIdentity::from_raw_provenance(Some("unknown"), None, unv_instance);
    let unv_handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let unv_state = test_state_with_identity(
        EngineState::Ready,
        Some(unv_handle.clone()),
        None,
        unv_identity,
    );
    let unv_addr = spawn_server(unv_state).await;

    let (uv_status, uv_hdrs, uv_body) =
        tokio::task::spawn_blocking(move || http(unv_addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(uv_status, 200);
    assert!(!uv_body.to_ascii_lowercase().contains("unknown"));
    assert!(!uv_hdrs.to_ascii_lowercase().contains("unknown"));
    let uv_json: Value = serde_json::from_str(&uv_body).expect("unverified json");
    assert_eq!(uv_json["engine"], "xengine");
    assert_eq!(uv_json["commit_sha"], Value::Null);
    assert_eq!(uv_json["image_digest"], Value::Null);
    assert_eq!(uv_json["instance_id"], unv_expected_id);
    assert_eq!(uv_json["verifiable"], false);
    assert_eq!(uv_json["version_status"], "unverifiable");
    assert_eq!(header_value(&uv_hdrs, "x-evolith-engine"), Some("xengine"));
    assert!(header_value(&uv_hdrs, "x-xengine-commit").is_none());
    assert!(header_value(&uv_hdrs, "x-xengine-image-digest").is_none());
    assert_eq!(
        header_value(&uv_hdrs, "x-xengine-instance-id"),
        Some(unv_expected_id.as_str())
    );
    assert_eq!(
        header_value(&uv_hdrs, "x-xengine-version-status"),
        Some("unverifiable")
    );

    for stream_flag in [false, true] {
        let req_body = chat_body("hello", stream_flag, "");
        let (c_status, c_hdrs, _) = tokio::task::spawn_blocking(move || {
            http(
                unv_addr,
                "POST",
                "/v1/chat/completions",
                Some(&req_body),
                &[],
            )
        })
        .await
        .expect("join");
        assert_eq!(c_status, 200);
        assert!(header_value(&c_hdrs, "x-xengine-commit").is_none());
        assert!(header_value(&c_hdrs, "x-xengine-image-digest").is_none());
        assert_eq!(
            header_value(&c_hdrs, "x-xengine-instance-id"),
            Some(unv_expected_id.as_str())
        );
        assert_eq!(
            header_value(&c_hdrs, "x-xengine-version-status"),
            Some("unverifiable")
        );
    }

    unv_handle.shutdown();
}

#[tokio::test]
async fn isolated_two_replica_cutover_and_rollback_identifies_active_version_and_rejects_unknown() {
    use super::version::InstanceId;

    let v1_commit = "1111111111111111111111111111111111111111";
    let v2_commit = "2222222222222222222222222222222222222222";
    let v2_digest = format!("sha256:{}", "2b".repeat(32));

    let v1_id = InstanceId::from_test_seed(3001);
    let v2_id = InstanceId::from_test_seed(3002);
    let unk_id = InstanceId::from_test_seed(3003);
    let v1_id_str = v1_id.as_str().to_owned();
    let v2_id_str = v2_id.as_str().to_owned();
    let unk_id_str = unk_id.as_str().to_owned();
    assert_ne!(v1_id_str, v2_id_str);

    let h_v1 = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let h_v2 = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let h_unk = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());

    let addr_v1 = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(h_v1.clone()),
        None,
        RuntimeIdentity::from_raw_provenance(Some(v1_commit), None, v1_id),
    ))
    .await;
    let addr_v2 = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(h_v2.clone()),
        None,
        RuntimeIdentity::from_raw_provenance(Some(v2_commit), Some(&v2_digest), v2_id),
    ))
    .await;
    let addr_unk = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(h_unk.clone()),
        None,
        RuntimeIdentity::from_raw_provenance(Some("unknown"), None, unk_id),
    ))
    .await;

    let probe_replica = |target: SocketAddr,
                         expected_commit: Option<&'static str>,
                         expected_digest: Option<String>,
                         expected_instance: String,
                         expected_verifiable: bool| async move {
        let (vs, vhdr, vbody) =
            tokio::task::spawn_blocking(move || http(target, "GET", "/version", None, &[]))
                .await
                .expect("join");
        assert_eq!(vs, 200);
        let vj: Value = serde_json::from_str(&vbody).expect("version json");
        let expected_status = if expected_verifiable {
            "verified"
        } else {
            "unverifiable"
        };
        assert_eq!(vj["verifiable"], expected_verifiable);
        assert_eq!(vj["version_status"], expected_status);
        assert_eq!(vj["instance_id"], expected_instance);
        assert_eq!(vj["commit_sha"].as_str(), expected_commit);
        assert_eq!(vj["image_digest"].as_str(), expected_digest.as_deref());
        assert_eq!(
            header_value(&vhdr, "x-xengine-version-status"),
            Some(expected_status)
        );

        for stream in [false, true] {
            let payload = chat_body("hello", stream, "");
            let (cs, chdr, _) = tokio::task::spawn_blocking(move || {
                http(target, "POST", "/v1/chat/completions", Some(&payload), &[])
            })
            .await
            .expect("join");
            assert_eq!(cs, 200);
            assert_eq!(header_value(&chdr, "x-evolith-engine"), Some("xengine"));
            assert_eq!(header_value(&chdr, "x-xengine-commit"), expected_commit);
            assert_eq!(
                header_value(&chdr, "x-xengine-image-digest"),
                expected_digest.as_deref()
            );
            assert_eq!(
                header_value(&chdr, "x-xengine-instance-id"),
                Some(expected_instance.as_str())
            );
            assert_eq!(
                header_value(&chdr, "x-xengine-version-status"),
                Some(expected_status)
            );
        }
    };

    // Phase 1: Baseline traffic routed to v1 incumbent.
    let mut active_route = addr_v1;
    probe_replica(active_route, Some(v1_commit), None, v1_id_str.clone(), true).await;

    // Phase 2: Canary cutover to v2 candidate.
    active_route = addr_v2;
    probe_replica(
        active_route,
        Some(v2_commit),
        Some(v2_digest.clone()),
        v2_id_str.clone(),
        true,
    )
    .await;

    // Phase 3: Rollback back to v1 incumbent.
    active_route = addr_v1;
    probe_replica(active_route, Some(v1_commit), None, v1_id_str, true).await;

    // Phase 4: Unverifiable replica (`unknown`) is never treated as a valid version.
    active_route = addr_unk;
    probe_replica(active_route, None, None, unk_id_str, false).await;

    h_v1.shutdown();
    h_v2.shutdown();
    h_unk.shutdown();
}

#[test]
fn child_probe_runtime_identity_in_foreign_cwd() {
    if std::env::var_os("XENGINE_RUN_CWD_IDENTITY_PROBE").is_none() {
        return;
    }
    let identity = RuntimeIdentity::from_runtime();
    println!("IDENTITY_JSON={}", identity.json_body());
}

#[tokio::test]
async fn runtime_identity_ignores_launch_cwd_git_head_and_missing_build_info() {
    use super::version::{InstanceId, VerifiedCommitSha, VerifiedImageDigest};
    use std::process::Command;

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    let foreign_repo = TempModelDir(std::env::temp_dir().join(format!(
        "xengine_foreign_cwd_{}_{}",
        std::process::id(),
        unique
    )));
    std::fs::create_dir_all(&foreign_repo.0).expect("mkdir foreign repo");

    let run_git = |args: &[&str]| -> String {
        let out = Command::new("git")
            .args(args)
            .current_dir(&foreign_repo.0)
            .env("GIT_AUTHOR_NAME", "xengine-test")
            .env("GIT_AUTHOR_EMAIL", "test@xengine.invalid")
            .env("GIT_COMMITTER_NAME", "xengine-test")
            .env("GIT_COMMITTER_EMAIL", "test@xengine.invalid")
            .output()
            .expect("spawn git");
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .expect("utf8")
            .trim()
            .to_owned()
    };

    run_git(&["init", "-b", "main"]);
    run_git(&["commit", "--allow-empty", "-m", "foreign commit B"]);
    let sha_b = run_git(&["rev-parse", "HEAD"]);
    assert_eq!(sha_b.len(), 40);
    // Sanity-check: `resolve_git_revision_in` WOULD pick up commit B from the launch directory.
    assert_eq!(
        xe_wire::resolve_git_revision_in(&foreign_repo.0, None, xe_wire::BUILD_GIT_SHA, false)
            .expect("resolve in foreign repo"),
        sha_b
    );

    // 1. Binary A launched from foreign checkout B (even with runtime `XENGINE_GIT_SHA=B`)
    //    must report compile-time `BUILD_GIT_SHA`, NEVER foreign checkout B.
    let child = Command::new(std::env::current_exe().expect("test exe"))
        .args([
            "--exact",
            "serve::tests::child_probe_runtime_identity_in_foreign_cwd",
            "--nocapture",
        ])
        .current_dir(&foreign_repo.0)
        .env("XENGINE_RUN_CWD_IDENTITY_PROBE", "1")
        .env("XENGINE_GIT_SHA", &sha_b)
        .env_remove("XENGINE_IMAGE_DIGEST")
        .output()
        .expect("spawn child probe");
    assert!(
        child.status.success(),
        "child probe failed: {}",
        String::from_utf8_lossy(&child.stderr)
    );
    let stdout = String::from_utf8(child.stdout).expect("utf8 stdout");
    let json_line = stdout
        .lines()
        .find_map(|line| line.strip_prefix("IDENTITY_JSON="))
        .expect("missing IDENTITY_JSON line");
    let child_json: Value = serde_json::from_str(json_line).expect("parse child identity");

    let expected_build_sha = xe_wire::BUILD_GIT_SHA
        .and_then(VerifiedCommitSha::parse)
        .map(|s| s.as_str().to_owned());
    let expected_build_digest = xe_wire::BUILD_IMAGE_DIGEST
        .and_then(VerifiedImageDigest::parse)
        .map(|d| d.as_str().to_owned());
    assert_ne!(
        child_json["commit_sha"].as_str(),
        Some(sha_b.as_str()),
        "from_runtime() must never misreport launch cwd's Git HEAD B as binary version"
    );
    assert_eq!(
        child_json["commit_sha"].as_str(),
        expected_build_sha.as_deref()
    );
    assert_eq!(
        child_json["image_digest"].as_str(),
        expected_build_digest.as_deref()
    );
    assert_eq!(
        child_json["verifiable"].as_bool(),
        Some(expected_build_sha.is_some() || expected_build_digest.is_some())
    );

    // 2. Binary built without build SHA/digest launched from a checkout that HAS Git HEAD B
    //    must report `unverifiable` (and null commit_sha), never adopting checkout B.
    let missing_build = RuntimeIdentity::resolve_from_build_inputs(
        None,
        None,
        None,
        InstanceId::from_test_seed(4001),
    );
    assert!(!missing_build.is_verifiable());
    assert_eq!(missing_build.version_status(), "unverifiable");
    assert_eq!(missing_build.commit_sha(), None);
    assert_eq!(missing_build.image_digest(), None);

    // Verify end-to-end HTTP `/version` and Chat Completions for missing build provenance.
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript::default());
    let addr = spawn_server(test_state_with_identity(
        EngineState::Ready,
        Some(handle.clone()),
        None,
        missing_build,
    ))
    .await;
    let (vs, vhdr, vbody) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(vs, 200);
    let vj: Value = serde_json::from_str(&vbody).expect("version json");
    assert_eq!(vj["commit_sha"], Value::Null);
    assert_eq!(vj["verifiable"], false);
    assert_eq!(vj["version_status"], "unverifiable");
    assert!(header_value(&vhdr, "x-xengine-commit").is_none());
    assert_eq!(
        header_value(&vhdr, "x-xengine-version-status"),
        Some("unverifiable")
    );
    handle.shutdown();

    // 3. Build-bound digest takes precedence over runtime env digest; runtime env digest is used
    //    only when no build-bound digest is embedded.
    let build_digest = format!("sha256:{}", "aa".repeat(32));
    let runtime_digest = format!("sha256:{}", "bb".repeat(32));
    let prefer_build = RuntimeIdentity::resolve_from_build_inputs(
        None,
        Some(&build_digest),
        Some(&runtime_digest),
        InstanceId::from_test_seed(4002),
    );
    assert_eq!(prefer_build.image_digest(), Some(build_digest.as_str()));
    assert!(prefer_build.is_verifiable());

    let fallback_runtime = RuntimeIdentity::resolve_from_build_inputs(
        None,
        None,
        Some(&runtime_digest),
        InstanceId::from_test_seed(4003),
    );
    assert_eq!(
        fallback_runtime.image_digest(),
        Some(runtime_digest.as_str())
    );
    assert!(fallback_runtime.is_verifiable());
}

#[test]
fn workload_snapshot_allowlists_numeric_shapes() {
    let id = RuntimeIdentity::default_for_test();
    let rows = [xe_scheduler::RequestShape {
        sequence: 1,
        ts_ms: 59001,
        cached_len: 10,
        uncached_len: 32769,
        output_len: 2,
        concurrency: 2,
        ttft_us: 1000,
        decode_us: 100,
    }];
    assert_eq!(
        workload_snapshot(&id, 1, &rows),
        json!({
            "schema": "xengine.workload.v1", "commit": id.commit_sha(), "instance": id.instance_id(), "every":1,
            "samples":[{"sequence":1,"ts_ms":59001,"cached_len":10,"uncached_len":32769,
                "output_len":2,"concurrency":2,"ttft_us":1000,"decode_us":100}]
        })
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_generate_render_fingerprint_and_vllm036_prometheus_metrics() {
    let handle = xe_scheduler::spawn_mock(xe_scheduler::MockScript {
        tokens: vec![1],
        finish: LoopFinishReason::Length,
        per_token_delay: Duration::from_millis(1),
        ..Default::default()
    });
    let m = handle.metrics();
    m.record_step_workload(xe_scheduler::StepWorkload {
        ts_ms: 1_700_000_000_000,
        prefill_requests: 1,
        prefill_uncached_tokens: 128,
        prefill_cached_tokens: 64,
        prefill_restored_tokens: 16,
        decode_requests: 3,
        decode_kv_tokens: 900,
        var_decode_kv_tokens: 250.0,
        var_prefill_length: 0.0,
        draft_tokens: 6,
        verified_tokens: 9,
        accepted_tokens: 4,
        emitted_tokens: 7,
        scheduled_rows: 137,
        graph_rows: 256,
        step_wall_us: 3_500,
        is_mixed: true,
    });
    m.record_spec_position_outcomes(4, 2);
    m.update_queued_workload(xe_scheduler::QueuedWorkload {
        num_prefill_requests: 2,
        sum_prefill_tokens: 512,
        var_prefill_length: 64.0,
        num_decode_requests: 1,
        sum_decode_kv_tokens: 256,
        var_decode_kv_tokens: 0.0,
    });

    let state = Arc::new(AppState {
        phase: handle.state_arc(),
        handle: Mutex::new(Some(handle.clone())),
        shutdown_requested: Arc::new(AtomicBool::new(false)),
        api_key: None,
        enable_hot_reload: false,
        allow_remote_metrics: true,
        tokenizer: test_tokenizer(),
        served_model_name: "xengine-test".to_owned(),
        tokenizer_mode: "auto".to_owned(),
        enable_prefix_caching: false,
        speculative_enabled: true,
        max_model_len: 4096,
        page_block_tokens: 16,
        max_pages_per_seq: 256,
        num_kv_pages: AtomicUsize::new(4096),
        created_at: 0,
        started: Instant::now(),
        request_counter: AtomicU64::new(0),
        kv_events_dropped: Arc::new(AtomicU64::new(0)),
        retention: KvRetentionTable::new_shared(),
        pd_role: Mutex::new(PdRoleState::default()),
        identity: RuntimeIdentity::default_for_test(),
    });
    let expected_fp = state.render_fingerprint();
    assert!(expected_fp.starts_with("rf1:"));
    let addr = spawn_server(Arc::clone(&state)).await;

    // 1. /health (header), /version (body + header), and /v1/models expose deterministic rf1 render_fingerprint.
    let (st_h, hdrs_h, body_h) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_h, 200);
    let vh: Value = serde_json::from_str(&body_h).expect("health json");
    assert_eq!(vh["status"], "ok");
    assert_eq!(
        header_value(&hdrs_h, "x-xengine-render-fingerprint"),
        Some(expected_fp.as_str())
    );

    let (st_v, hdrs_v, body_v) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/version", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_v, 200);
    let vv: Value = serde_json::from_str(&body_v).expect("version json");
    assert_eq!(vv["render_fingerprint"], expected_fp);
    assert_eq!(
        header_value(&hdrs_v, "x-xengine-render-fingerprint"),
        Some(expected_fp.as_str())
    );

    let (st_m, _, body_m) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/v1/models", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_m, 200);
    let vm: Value = serde_json::from_str(&body_m).expect("models json");
    assert_eq!(vm["data"][0]["render_fingerprint"], expected_fp);

    // 2. /health_generate completes 1-token probe with 200 OK when Ready.
    let (st_hg, _, body_hg) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health_generate", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_hg, 200, "health_generate failed: {body_hg}");
    let vhg: Value = serde_json::from_str(&body_hg).expect("hg json");
    assert_eq!(vhg["status"], "ok");
    assert_eq!(vhg["generated_tokens"], 1);
    assert_eq!(vhg["render_fingerprint"], expected_fp);

    // 3. /metrics exports all vLLM-0.36 observability families cleanly.
    let (st_prom, _, prom) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/metrics", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_prom, 200);
    for needle in [
        "xengine:step_mixed_count_total 1",
        "xengine:step_decode_tokens_total 3",
        "xengine:step_decode_kv_tokens_total 900",
        "xengine:scheduled_decode_kv_tokens 900",
        "xengine:queued_prefill_requests ",
        "xengine:queued_prefill_tokens ",
        "xengine:queued_decode_requests ",
        "xengine:queued_decode_kv_tokens ",
        "xengine:engine_idle ",
        "xengine:engine_idle_seconds_total ",
        "xengine:engine_busy_seconds_total ",
        "xengine:engine_draining_seconds_total ",
        "xengine:engine_idle_transitions_total ",
        "xengine:last_completed_step_timestamp_seconds ",
        "xengine:spec_proposed_by_position_total{position=\"1\"} 1",
        "xengine:spec_proposed_by_position_total{position=\"4\"} 1",
        "xengine:spec_proposed_by_position_total{position=\"5\"} 0",
        "xengine:spec_accepted_by_position_total{position=\"1\"} 1",
        "xengine:spec_accepted_by_position_total{position=\"2\"} 1",
        "xengine:spec_accepted_by_position_total{position=\"3\"} 0",
        &format!("xengine:render_fingerprint_info{{fingerprint=\"{expected_fp}\"}} 1"),
    ] {
        assert!(
            prom.contains(needle),
            "expected Prometheus metric `{needle}` in:\n{prom}"
        );
    }

    // 4. Draining / Faulted causes /health_generate to return 503 cleanly.
    state.set_phase(EngineState::Draining);
    let (st_drain, _, body_drain) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health_generate", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_drain, 503, "draining health_generate: {body_drain}");

    state.set_phase(EngineState::Faulted);
    let (st_fault, _, body_fault) =
        tokio::task::spawn_blocking(move || http(addr, "GET", "/health_generate", None, &[]))
            .await
            .expect("join");
    assert_eq!(st_fault, 503, "faulted health_generate: {body_fault}");

    handle.shutdown();
    let _ = handle.join(Duration::from_secs(2));
}

#[test]
fn cli_spec_adaptive_policy_loads_valid_json_rejects_bad_cli_and_falls_back_on_env() {
    let dir = std::env::temp_dir().join(format!("xe_cli_adapt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(dir.join("config.json"), r#"{"model_type": "qwen4"}"#).expect("cfg");
    let vendor = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../worker/third_party");
    let pin = std::fs::read_to_string(vendor.join("evokernels.sha256")).expect("read pin");
    let mut fields = pin.split_whitespace();
    let pinned_sha = fields.next().expect("wheel digest");
    let pinned_wheel = vendor.join(fields.next().expect("wheel filename"));
    let pinned_rev = "f60e986c5f1599282e64003a681ec5f026f23a1a";
    let write_policy = |name: &str, body: &str| -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).expect("write policy");
        p
    };
    let valid_json = format!(
        r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]],
                "draft_ms_curve": [[1, 0.1], [4, 0.15]],
                "table": [
                    {{"batch_size": 1, "kv_bucket": 4096, "optimal_draft_width": 3}},
                    {{"batch_size": 1, "kv_bucket": 32768, "optimal_draft_width": 1}}
                ]
            }}"#
    );
    let valid_path = write_policy("adaptive_policy.json", &valid_json);
    let valid_digest =
        xe_scheduler::compute_adaptive_draft_policy_sha256(&valid_json).expect("cli valid digest");
    let forged_path = write_policy(
        "forged_approval_policy.json",
        &valid_json.replace("apr-cli-001", "not-an-issued-approval"),
    );
    let revoked_path = write_policy(
        "revoked_approval_policy.json",
        &valid_json.replace("apr-cli-001", "apr-cli-revoked"),
    );
    let tampered_path = write_policy(
        "tampered_table_policy.json",
        &valid_json.replace("\"optimal_draft_width\": 1", "\"optimal_draft_width\": 3"),
    );
    let registry_path = write_policy(
        "approval_registry.json",
        &format!(
            r#"{{
                "schema": "{}",
                "records": [
                    {{
                        "approval_id": "apr-cli-001",
                        "status": "approved",
                        "policy_sha256": "{valid_digest}",
                        "model": "qwen4-served",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 1,
                        "engine_revision": "{pinned_rev}",
                        "wheel_sha256": "{pinned_sha}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }},
                    {{
                        "approval_id": "apr-cli-revoked",
                        "status": "revoked",
                        "policy_sha256": "{valid_digest}",
                        "model": "qwen4-served",
                        "backend": "sm120",
                        "hardware": "RTX 5090",
                        "tp_size": 1,
                        "engine_revision": "{pinned_rev}",
                        "wheel_sha256": "{pinned_sha}",
                        "approved_by": "evolith-judge",
                        "issued_at": "2026-12-27T08:00:00Z"
                    }}
                ]
            }}"#,
            xe_scheduler::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    );
    let disabled_path = write_policy(
        "disabled_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": false,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let advisory_path = write_policy(
        "advisory_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": true,
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_hw_path = write_policy(
        "wrong_hw_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "unrelated-device",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_tp_path = write_policy(
        "wrong_tp_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 8,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_rev_path = write_policy(
        "wrong_rev_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "deadbeef",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let wrong_sha_path = write_policy(
        "wrong_sha_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "approval_id": "apr-cli-001",
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );
    let missing_approval_path = write_policy(
        "missing_approval_policy.json",
        &format!(
            r#"{{
                "schema": "evolith.adaptive_draft_policy.v1",
                "enabled": true,
                "advisory_only": false,
                "model": "qwen4-served",
                "backend": "sm120",
                "hardware": "RTX 5090",
                "tp_size": 1,
                "engine_revision": "{pinned_rev}",
                "wheel_sha256": "{pinned_sha}",
                "kv_bucket_unit": "per_request_mean_tokens",
                "max_draft_tokens": 3,
                "cudagraph_limit": 16,
                "graph_buckets": [1, 4, 8, 16],
                "kv_ms_per_token": 0.0001,
                "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
            }}"#
        ),
    );

    let base_argv = |extra: &[&str]| -> Vec<String> {
        let mut argv = vec![
            "--model-dir".to_owned(),
            dir.to_string_lossy().into_owned(),
            "--served-model-name".to_owned(),
            "qwen4-served".to_owned(),
            "--world-size".to_owned(),
            "1".to_owned(),
            "--max-seqs".to_owned(),
            "4".to_owned(),
            "--max-step-tokens".to_owned(),
            "64".to_owned(),
        ];
        argv.extend(extra.iter().map(|s| (*s).to_owned()));
        argv
    };
    let runtime_ctx = |env_policy: Option<&Path>| super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: env_policy.map(|p| p.to_string_lossy().into_owned()),
        env_approval_registry_path: Some(registry_path.to_string_lossy().into_owned()),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(pinned_sha.to_owned()),
        actual_wheel_path: Some(pinned_wheel.to_string_lossy().into_owned()),
        actual_wheel_sha256: Some(pinned_sha.to_owned()),
        auto_probe_wheel_sha256: false,
    };

    // 1. Valid governed CLI `--spec-adaptive-policy` + `--spec-adaptive-approval-registry` loads and enables adaptive policy.
    let mut cli_reg_ctx = runtime_ctx(None);
    cli_reg_ctx.env_approval_registry_path = None;
    let ok_args = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
            "--spec-adaptive-approval-registry",
            &registry_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &cli_reg_ctx,
    )
    .expect("valid adaptive policy CLI");
    assert!(ok_args.speculative.adaptive.enabled);
    assert_eq!(
        ok_args
            .speculative
            .effective_num_tokens_for_step(1, 2048, false),
        3
    );
    assert_eq!(
        ok_args
            .speculative
            .effective_num_tokens_for_step(1, 16_384, false),
        1
    );

    // 2. enabled=false stays disabled via BOTH CLI and env.
    let disabled_cli = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &disabled_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(None),
    )
    .expect("disabled policy CLI must stay disabled");
    assert!(!disabled_cli.speculative.adaptive.enabled);

    let disabled_env = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(Some(&disabled_path)),
    )
    .expect("disabled policy env must stay disabled");
    assert!(!disabled_env.speculative.adaptive.enabled);

    // 3. advisory_only=true is rejected on live CLI and falls back safely to static on env.
    let adv_cli_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &advisory_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(None),
    )
    .expect_err("advisory_only=true must be rejected on live CLI");
    assert!(adv_cli_err.contains("advisory_only"), "err={adv_cli_err}");

    let adv_env = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(Some(&advisory_path)),
    )
    .expect("advisory_only=true env must fall back safely");
    assert!(!adv_env.speculative.adaptive.enabled);

    // 4. Wrong hardware, wrong tp_size, wrong engine_revision, wrong wheel_sha256, missing approval_id,
    //    incompatible backend, and missing --speculative-method are ALL rejected on CLI.
    for (label, bad_path, expected_needle) in [
        ("hardware", &wrong_hw_path, "hardware"),
        ("tp_size", &wrong_tp_path, "tp_size"),
        ("engine_revision", &wrong_rev_path, "engine_revision"),
        ("wheel_sha256", &wrong_sha_path, "wheel_sha256"),
        ("approval_id", &missing_approval_path, "approval_id"),
        (
            "forged_approval_id",
            &forged_path,
            "not found in approval registry",
        ),
        ("revoked_approval", &revoked_path, "revoked"),
        ("tampered_table", &tampered_path, "policy_sha256"),
    ] {
        let err = match ServeArgs::parse_with_adaptive_runtime_context(
            &base_argv(&[
                "--speculative-method",
                "mtp",
                "--num-speculative-tokens",
                "3",
                "--spec-adaptive-policy",
                &bad_path.to_string_lossy(),
            ]),
            None,
            None,
            None,
            None,
            Some("sm120"),
            true,
            0,
            false,
            &runtime_ctx(None),
        ) {
            Err(e) => e,
            Ok(_) => panic!("{label} mismatch must be rejected on CLI"),
        };
        assert!(
            err.contains(expected_needle),
            "{label}: expected `{expected_needle}` in `{err}`"
        );

        let env_fb = ServeArgs::parse_with_adaptive_runtime_context(
            &base_argv(&[
                "--speculative-method",
                "mtp",
                "--num-speculative-tokens",
                "3",
            ]),
            None,
            None,
            None,
            None,
            Some("sm120"),
            true,
            0,
            false,
            &runtime_ctx(Some(bad_path)),
        )
        .unwrap_or_else(|e| panic!("{label} mismatch on env must fall back safely: {e}"));
        assert!(!env_fb.speculative.adaptive.enabled);
    }

    // 4b. R26 fail-closed CLI gates: missing approval registry, missing runtime hardware,
    //     and declared wheel pin vs actual loaded wheel mismatch.
    let no_reg_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &cli_reg_ctx,
    )
    .expect_err("missing approval registry must fail closed on CLI");
    assert!(
        no_reg_err.contains("approval_registry_path"),
        "err={no_reg_err}"
    );

    let mut no_hw_ctx = runtime_ctx(None);
    no_hw_ctx.env_hardware = None;
    let no_hw_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &no_hw_ctx,
    )
    .expect_err("missing runtime hardware identity must fail closed on CLI");
    assert!(no_hw_err.contains("hardware"), "err={no_hw_err}");

    let mut actual_wheel_mismatch_ctx = runtime_ctx(None);
    actual_wheel_mismatch_ctx.actual_wheel_sha256 =
        Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".to_owned());
    let wheel_pin_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &actual_wheel_mismatch_ctx,
    )
    .expect_err("declared wheel pin vs actual loaded wheel mismatch must fail closed on CLI");
    assert!(
        wheel_pin_err.contains("disagrees with `XENGINE_ACTUAL_WHEEL_SHA256`"),
        "err={wheel_pin_err}"
    );

    // 4c. R32 repro: declared pin alone (`actual_wheel_sha256 = None`, even with
    //     `auto_probe_wheel_sha256 = true` and a valid `third_party/evokernels.sha256` file!)
    //     MUST be rejected on CLI and fall back safely to static draft width on env.
    let fake_worker_root = dir.join("fake_worker");
    std::fs::create_dir_all(fake_worker_root.join("third_party")).expect("mkdir third_party");
    std::fs::write(fake_worker_root.join("third_party/evokernels.sha256"), &pin)
        .expect("write evokernels.sha256");

    let mut pin_only_cli_ctx = runtime_ctx(None);
    pin_only_cli_ctx.wheel_sha256 = None;
    pin_only_cli_ctx.actual_wheel_path = None;
    pin_only_cli_ctx.actual_wheel_sha256 = None;
    pin_only_cli_ctx.auto_probe_wheel_sha256 = true;
    let pin_only_cli_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--worker-root",
            &fake_worker_root.to_string_lossy(),
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &pin_only_cli_ctx,
    )
    .expect_err("R32: declared pin alone without actual loaded wheel must fail closed on CLI");
    assert!(
        pin_only_cli_err.contains(
            "active adaptive draft policy requires verified actual loaded wheel SHA-256 (`actual_wheel_sha256`); declared pin alone is insufficient"
        ),
        "err={pin_only_cli_err}"
    );

    let mut pin_only_env_ctx = runtime_ctx(Some(&valid_path));
    pin_only_env_ctx.wheel_sha256 = None;
    pin_only_env_ctx.actual_wheel_path = None;
    // A claimed digest without an artifact must also fall back to static mode.
    pin_only_env_ctx.actual_wheel_sha256 = Some(pinned_sha.to_owned());
    pin_only_env_ctx.auto_probe_wheel_sha256 = true;
    let pin_only_env = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--worker-root",
            &fake_worker_root.to_string_lossy(),
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &pin_only_env_ctx,
    )
    .expect("R32: declared pin alone on env must fall back safely to static draft width");
    assert!(!pin_only_env.speculative.adaptive.enabled);

    // 4d. R32: invalid non-64-hex XENGINE_ACTUAL_WHEEL_SHA256 MUST fail explicitly.
    let mut bad_hex_ctx = runtime_ctx(None);
    bad_hex_ctx.actual_wheel_sha256 = Some("not-a-64-hex-sha".to_owned());
    let bad_hex_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &bad_hex_ctx,
    )
    .expect_err("R32: invalid non-64-hex XENGINE_ACTUAL_WHEEL_SHA256 must be rejected");
    assert!(
        bad_hex_err.contains("XENGINE_ACTUAL_WHEEL_SHA256"),
        "err={bad_hex_err}"
    );

    // 4e. R32: real wheel file hashing via `--spec-adaptive-actual-wheel` and `XENGINE_ACTUAL_WHEEL_PATH`:
    //     - empty/missing file rejected
    //     - mismatched wheel file bytes vs declared pin rejected
    //     - disagreement between wheel file SHA-256 and XENGINE_ACTUAL_WHEEL_SHA256 rejected
    //     - genuine wheel file whose real SHA-256 matches pin, policy, and approval record ACCEPTED!
    let empty_wheel_path = dir.join("empty.whl");
    std::fs::write(&empty_wheel_path, b"").expect("write empty whl");
    let mut wheel_file_ctx = runtime_ctx(None);
    wheel_file_ctx.actual_wheel_sha256 = None;
    let empty_wheel_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
            "--spec-adaptive-actual-wheel",
            &empty_wheel_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &wheel_file_ctx,
    )
    .expect_err("empty wheel file must be rejected");
    assert!(empty_wheel_err.contains("empty"), "err={empty_wheel_err}");

    let mismatched_wheel_path = dir.join("evokernels-tampered.whl");
    std::fs::write(&mismatched_wheel_path, b"PK\x03\x04tampered-wheel-payload")
        .expect("write mismatched wheel");
    let mismatched_wheel_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
            "--spec-adaptive-actual-wheel",
            &mismatched_wheel_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &wheel_file_ctx,
    )
    .expect_err("mismatched wheel file bytes vs declared pin must be rejected");
    assert!(
        mismatched_wheel_err.contains("does not match actual loaded wheel"),
        "err={mismatched_wheel_err}"
    );

    // Genuine wheel file hashed on disk matching declared pin, policy, and approval record.
    let genuine_wheel_path = dir.join("evokernels-genuine.whl");
    std::fs::write(
        &genuine_wheel_path,
        b"PK\x03\x04genuine-evokernels-wheel-bytes-v0.2.10",
    )
    .expect("write genuine wheel");
    let genuine_wheel_sha =
        super::cli::compute_wheel_file_sha256(&genuine_wheel_path).expect("hash genuine wheel");
    let genuine_wheel_policy_json = format!(
        r#"{{
            "schema": "evolith.adaptive_draft_policy.v1",
            "enabled": true,
            "advisory_only": false,
            "approval_id": "apr-cli-real-whl",
            "model": "qwen4-served",
            "backend": "sm120",
            "hardware": "RTX 5090",
            "tp_size": 1,
            "engine_revision": "{pinned_rev}",
            "wheel_sha256": "{genuine_wheel_sha}",
            "kv_bucket_unit": "per_request_mean_tokens",
            "max_draft_tokens": 3,
            "cudagraph_limit": 16,
            "graph_buckets": [1, 4, 8, 16],
            "kv_ms_per_token": 0.0001,
            "dense_ms_curve": [[1, 1.0], [4, 1.5], [8, 3.0], [16, 6.0]]
        }}"#
    );
    let genuine_wheel_policy_path =
        write_policy("genuine_wheel_policy.json", &genuine_wheel_policy_json);
    let genuine_wheel_policy_digest =
        xe_scheduler::compute_adaptive_draft_policy_sha256(&genuine_wheel_policy_json)
            .expect("genuine wheel policy digest");
    let genuine_wheel_registry_path = dir.join("genuine_wheel_registry.json");
    std::fs::write(
        &genuine_wheel_registry_path,
        format!(
            r#"{{
                "schema": "{}",
                "records": [{{
                    "approval_id": "apr-cli-real-whl",
                    "status": "approved",
                    "policy_sha256": "{genuine_wheel_policy_digest}",
                    "model": "qwen4-served",
                    "backend": "sm120",
                    "hardware": "RTX 5090",
                    "tp_size": 1,
                    "engine_revision": "{pinned_rev}",
                    "wheel_sha256": "{genuine_wheel_sha}",
                    "approved_by": "evolith-judge",
                    "issued_at": "2026-12-27T08:00:00Z"
                }}]
            }}"#,
            xe_scheduler::POLICY_APPROVAL_REGISTRY_SCHEMA
        ),
    )
    .expect("write genuine wheel registry");

    // Both XENGINE_ACTUAL_WHEEL_PATH and XENGINE_ACTUAL_WHEEL_SHA256 set and disagreeing -> explicit error!
    let disagree_ctx = super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: None,
        env_approval_registry_path: Some(
            genuine_wheel_registry_path.to_string_lossy().into_owned(),
        ),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(genuine_wheel_sha.clone()),
        actual_wheel_path: Some(genuine_wheel_path.to_string_lossy().into_owned()),
        actual_wheel_sha256: Some(pinned_sha.to_owned()),
        auto_probe_wheel_sha256: false,
    };
    let disagree_err = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &genuine_wheel_policy_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &disagree_ctx,
    )
    .expect_err(
        "disagreement between XENGINE_ACTUAL_WHEEL_PATH and XENGINE_ACTUAL_WHEEL_SHA256 must fail",
    );
    assert!(
        disagree_err.contains("disagrees with `XENGINE_ACTUAL_WHEEL_SHA256`"),
        "err={disagree_err}"
    );

    // Accepted via `--spec-adaptive-actual-wheel <PATH>`!
    let real_whl_cli_ctx = super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: None,
        env_approval_registry_path: Some(
            genuine_wheel_registry_path.to_string_lossy().into_owned(),
        ),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(genuine_wheel_sha.clone()),
        actual_wheel_path: None,
        actual_wheel_sha256: None,
        auto_probe_wheel_sha256: false,
    };
    let real_whl_cli_ok = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &genuine_wheel_policy_path.to_string_lossy(),
            "--spec-adaptive-actual-wheel",
            &genuine_wheel_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &real_whl_cli_ctx,
    )
    .expect("genuine wheel file hashed via --spec-adaptive-actual-wheel must activate");
    assert!(real_whl_cli_ok.speculative.adaptive.enabled);

    // Accepted via `XENGINE_ACTUAL_WHEEL_PATH` env!
    let real_whl_env_ctx = super::cli::AdaptivePolicyRuntimeContext {
        env_policy_path: Some(genuine_wheel_policy_path.to_string_lossy().into_owned()),
        env_approval_registry_path: Some(
            genuine_wheel_registry_path.to_string_lossy().into_owned(),
        ),
        env_hardware: Some("RTX 5090".to_owned()),
        engine_revision: Some(pinned_rev.to_owned()),
        wheel_sha256: Some(genuine_wheel_sha),
        actual_wheel_path: Some(genuine_wheel_path.to_string_lossy().into_owned()),
        actual_wheel_sha256: None,
        auto_probe_wheel_sha256: false,
    };
    let real_whl_env_ok = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &real_whl_env_ctx,
    )
    .expect("genuine wheel file hashed via XENGINE_ACTUAL_WHEEL_PATH must activate");
    assert!(real_whl_env_ok.speculative.adaptive.enabled);

    let bad_backend = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
            "--spec-adaptive-policy",
            &valid_path.to_string_lossy(),
        ]),
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        false,
        &runtime_ctx(None),
    );
    assert!(bad_backend.is_err());

    let no_spec = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&["--spec-adaptive-policy", &valid_path.to_string_lossy()]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(None),
    );
    assert!(no_spec.is_err());

    // 5. Optional env `XENGINE_SPEC_ADAPTIVE_POLICY` loads when governed & compatible, falls back on mismatch.
    let env_ok = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("sm120"),
        true,
        0,
        false,
        &runtime_ctx(Some(&valid_path)),
    )
    .expect("valid env policy");
    assert!(env_ok.speculative.adaptive.enabled);

    let env_fallback = ServeArgs::parse_with_adaptive_runtime_context(
        &base_argv(&[
            "--speculative-method",
            "mtp",
            "--num-speculative-tokens",
            "3",
        ]),
        None,
        None,
        None,
        None,
        Some("ascend"),
        true,
        0,
        false,
        &runtime_ctx(Some(&valid_path)),
    )
    .expect("incompatible env policy must fall back safely");
    assert!(!env_fallback.speculative.adaptive.enabled);
    assert_eq!(
        env_fallback
            .speculative
            .effective_num_tokens_for_step(1, 16_384, false),
        3
    );

    let _ = std::fs::remove_dir_all(&dir);
}
