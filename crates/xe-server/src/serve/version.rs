// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Running version and opaque per-replica instance identity for `GET /version` and
//! Chat Completions response headers (Issue #129, aligned with `evolith#149`).
//!
//! Security & provenance invariants:
//! - Never treat `"unknown"`, empty strings, all-zero placeholders, tags, or registry URLs
//!   as verifiable build identity (`VerifiedCommitSha` / `VerifiedImageDigest`).
//! - Never embed hostnames, IP addresses, filesystem paths, PIDs, or credentials in
//!   `instance_id` or version responses.

use std::fmt::Write as _;
use std::fs::File;
use std::io::Read as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::{HeaderMap, HeaderName, HeaderValue};
use serde_json::{Value, json};
use xe_scheduler::splitmix64;

pub(super) const ENGINE_NAME: &str = "xengine";
pub(super) const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
pub(super) const IMAGE_DIGEST_ENV: &str = "XENGINE_IMAGE_DIGEST";

pub(super) const HEADER_EVOLITH_ENGINE: HeaderName = HeaderName::from_static("x-evolith-engine");
pub(super) const HEADER_XENGINE_COMMIT: HeaderName = HeaderName::from_static("x-xengine-commit");
pub(super) const HEADER_XENGINE_IMAGE_DIGEST: HeaderName =
    HeaderName::from_static("x-xengine-image-digest");
pub(super) const HEADER_XENGINE_INSTANCE_ID: HeaderName =
    HeaderName::from_static("x-xengine-instance-id");
pub(super) const HEADER_XENGINE_VERSION_STATUS: HeaderName =
    HeaderName::from_static("x-xengine-version-status");

static INSTANCE_FALLBACK_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Validated lowercase Git commit SHA (`7..=40` hex chars, non-zero).
///
/// Makes treating `"unknown"`, empty strings, or arbitrary labels as a verified commit
/// unrepresentable by construction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VerifiedCommitSha(String);

impl VerifiedCommitSha {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if !(7..=40).contains(&trimmed.len()) {
            return None;
        }
        if !trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        if trimmed.bytes().all(|b| b == b'0') {
            return None;
        }
        Some(Self(trimmed.to_ascii_lowercase()))
    }

    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated OCI image content digest (`sha256:<64 hex>` or `sha512:<128 hex>`, non-zero).
///
/// Rejects image references containing registry hostnames, repositories, or tags so internal
/// registry addresses can never leak through version metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VerifiedImageDigest(String);

impl VerifiedImageDigest {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        let (algo, hex) = trimmed.split_once(':')?;
        let (norm_algo, expected_len) = if algo.eq_ignore_ascii_case("sha256") {
            ("sha256", 64usize)
        } else if algo.eq_ignore_ascii_case("sha512") {
            ("sha512", 128usize)
        } else {
            return None;
        };
        if hex.len() != expected_len
            || !hex.bytes().all(|b| b.is_ascii_hexdigit())
            || hex.bytes().all(|b| b == b'0')
        {
            return None;
        }
        Some(Self(format!("{norm_algo}:{}", hex.to_ascii_lowercase())))
    }

    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

/// Opaque per-replica identifier (`xe-<32 lowercase hex chars>`) containing zero host,
/// path, network, or process metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct InstanceId(String);

impl InstanceId {
    pub(super) fn generate() -> Self {
        let mut bytes = [0u8; 16];
        let filled = File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(&mut bytes))
            .is_ok();
        if !filled {
            let now_ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            let seq = INSTANCE_FALLBACK_COUNTER.fetch_add(1, Ordering::Relaxed);
            let stack_entropy = (&bytes as *const [u8; 16] as usize) as u64;
            let hi = splitmix64(now_ns ^ seq.rotate_left(17) ^ stack_entropy);
            let lo = splitmix64(hi ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            bytes[..8].copy_from_slice(&hi.to_le_bytes());
            bytes[8..].copy_from_slice(&lo.to_le_bytes());
        }
        Self::from_bytes(bytes)
    }

    fn from_bytes(bytes: [u8; 16]) -> Self {
        let mut out = String::with_capacity(3 + 32);
        out.push_str("xe-");
        for byte in bytes {
            let _ = write!(&mut out, "{byte:02x}");
        }
        Self(out)
    }

    #[cfg(test)]
    pub(super) fn from_test_seed(seed: u64) -> Self {
        let hi = splitmix64(seed);
        let lo = splitmix64(seed ^ 0xA076_1D64_78BD_642F);
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&hi.to_le_bytes());
        bytes[8..].copy_from_slice(&lo.to_le_bytes());
        Self::from_bytes(bytes)
    }

    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

/// Immutable runtime version and replica identity attached to a running `xe-server` instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RuntimeIdentity {
    commit_sha: Option<VerifiedCommitSha>,
    image_digest: Option<VerifiedImageDigest>,
    instance_id: InstanceId,
}

impl RuntimeIdentity {
    /// Resolve runtime identity strictly from build-bound provenance (`xe_wire::BUILD_GIT_SHA`,
    /// `xe_wire::BUILD_IMAGE_DIGEST`) plus an optional container-injected OCI image digest
    /// (`XENGINE_IMAGE_DIGEST`).
    ///
    /// Security & cutover invariant: NEVER inspect the launch working directory's `.git/HEAD`
    /// or runtime `XENGINE_GIT_SHA`, so launching binary A from a checkout at commit B cannot
    /// misreport commit B as verified.
    pub(super) fn from_runtime() -> Self {
        let runtime_digest = std::env::var(IMAGE_DIGEST_ENV).ok();
        Self::resolve_from_build_inputs(
            xe_wire::BUILD_GIT_SHA,
            xe_wire::BUILD_IMAGE_DIGEST,
            runtime_digest.as_deref(),
            InstanceId::generate(),
        )
    }

    pub(super) fn resolve_from_build_inputs(
        build_git_sha: Option<&str>,
        build_image_digest: Option<&str>,
        runtime_image_digest: Option<&str>,
        instance_id: InstanceId,
    ) -> Self {
        let commit_sha = build_git_sha.and_then(VerifiedCommitSha::parse);
        let image_digest = build_image_digest
            .and_then(VerifiedImageDigest::parse)
            .or_else(|| runtime_image_digest.and_then(VerifiedImageDigest::parse));
        Self {
            commit_sha,
            image_digest,
            instance_id,
        }
    }

    #[cfg(test)]
    pub(super) fn from_raw_provenance(
        raw_commit: Option<&str>,
        raw_digest: Option<&str>,
        instance_id: InstanceId,
    ) -> Self {
        Self::resolve_from_build_inputs(raw_commit, raw_digest, None, instance_id)
    }

    #[cfg(test)]
    pub(super) fn default_for_test() -> Self {
        Self::from_raw_provenance(
            Some("2d4fb9ac0123456789abcdef0123456789abcdef"),
            None,
            InstanceId::generate(),
        )
    }

    pub(super) fn engine(&self) -> &'static str {
        ENGINE_NAME
    }

    pub(super) fn engine_version(&self) -> &'static str {
        ENGINE_VERSION
    }

    pub(super) fn commit_sha(&self) -> Option<&str> {
        self.commit_sha.as_ref().map(VerifiedCommitSha::as_str)
    }

    pub(super) fn image_digest(&self) -> Option<&str> {
        self.image_digest.as_ref().map(VerifiedImageDigest::as_str)
    }

    pub(super) fn instance_id(&self) -> &str {
        self.instance_id.as_str()
    }

    pub(super) fn is_verifiable(&self) -> bool {
        self.commit_sha.is_some() || self.image_digest.is_some()
    }

    pub(super) fn version_status(&self) -> &'static str {
        if self.is_verifiable() {
            "verified"
        } else {
            "unverifiable"
        }
    }

    pub(super) fn json_body(&self) -> Value {
        json!({
            "engine": self.engine(),
            "engine_version": self.engine_version(),
            "commit_sha": self.commit_sha(),
            "image_digest": self.image_digest(),
            "instance_id": self.instance_id(),
            "verifiable": self.is_verifiable(),
            "version_status": self.version_status(),
        })
    }

    pub(super) fn apply_headers(&self, headers: &mut HeaderMap) {
        headers.insert(HEADER_EVOLITH_ENGINE, HeaderValue::from_static(ENGINE_NAME));
        if let Some(commit) = self.commit_sha()
            && let Ok(val) = HeaderValue::from_str(commit)
        {
            headers.insert(HEADER_XENGINE_COMMIT, val);
        }
        if let Some(digest) = self.image_digest()
            && let Ok(val) = HeaderValue::from_str(digest)
        {
            headers.insert(HEADER_XENGINE_IMAGE_DIGEST, val);
        }
        if let Ok(val) = HeaderValue::from_str(self.instance_id()) {
            headers.insert(HEADER_XENGINE_INSTANCE_ID, val);
        }
        headers.insert(
            HEADER_XENGINE_VERSION_STATUS,
            HeaderValue::from_static(self.version_status()),
        );
    }
}
