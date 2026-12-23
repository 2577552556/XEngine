// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

//! Shared Git provenance & Cargo `rerun-if-changed` path resolution supporting both
//! standard `.git/` repositories and linked `git worktree` checkouts (where `.git` is
//! a `gitdir:` pointer file and branch refs live under `commondir`).

use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn valid_hex_sha(candidate: &str) -> Option<String> {
    let trimmed = candidate.trim();
    if (7..=40).contains(&trimmed.len())
        && trimmed.bytes().all(|b| b.is_ascii_hexdigit())
        && !trimmed.bytes().all(|b| b == b'0')
    {
        Some(trimmed.to_ascii_lowercase())
    } else {
        None
    }
}

fn git_command(repo_dir: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.current_dir(repo_dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE");
    cmd
}

/// Verify that `repo_dir` itself is the Git repository or linked-worktree root, preventing
/// auto-discovery from walking upward into an enclosing parent repository when building an
/// extracted source archive (sdist / `git archive`) nested inside another Git checkout.
fn is_verified_repo_root(repo_dir: &Path) -> bool {
    if !repo_dir.join(".git").exists() {
        return false;
    }
    let Ok(canon_repo) = std::fs::canonicalize(repo_dir) else {
        return false;
    };
    match git_command(repo_dir)
        .args(["rev-parse", "--show-toplevel"])
        .output()
    {
        Ok(out) if out.status.success() => {
            let Ok(raw) = String::from_utf8(out.stdout) else {
                return false;
            };
            let toplevel = PathBuf::from(raw.trim());
            std::fs::canonicalize(toplevel).ok().as_deref() == Some(canon_repo.as_path())
        }
        // Fallback when `git` CLI is absent: require a valid local `.git` dir or `gitdir:` file.
        Err(_) => resolve_git_dirs_from_fs(repo_dir).is_some(),
        Ok(_) => false,
    }
}

fn git_path(repo_dir: &Path, spec: &str) -> Option<PathBuf> {
    let output = git_command(repo_dir)
        .args(["rev-parse", "--git-path", spec])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let raw = String::from_utf8(output.stdout).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    if p.is_absolute() {
        Some(p)
    } else {
        Some(repo_dir.join(p))
    }
}

fn resolve_git_dirs_from_fs(repo_dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let dot_git = repo_dir.join(".git");
    let git_dir = if dot_git.is_file() {
        let content = std::fs::read_to_string(&dot_git).ok()?;
        let rel = content.trim().strip_prefix("gitdir:")?.trim();
        let path = Path::new(rel);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            repo_dir.join(path)
        }
    } else if dot_git.is_dir() {
        dot_git
    } else {
        return None;
    };

    let common_dir = match std::fs::read_to_string(git_dir.join("commondir")) {
        Ok(raw) if !raw.trim().is_empty() => {
            let p = Path::new(raw.trim());
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                git_dir.join(p)
            }
        }
        _ => git_dir.clone(),
    };
    Some((git_dir, common_dir))
}

fn push_unique(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    let normalized = std::fs::canonicalize(&candidate).unwrap_or(candidate);
    if !paths.contains(&normalized) {
        paths.push(normalized);
    }
}

/// Resolve the Git metadata files that `build.rs` should pass to `cargo:rerun-if-changed`
/// so same-branch commits invalidate `XENGINE_BUILD_GIT_SHA` in both normal clones and
/// linked `git worktree` checkouts.
pub(crate) fn resolve_git_watch_paths(repo_dir: &Path) -> Vec<PathBuf> {
    let mut watch = Vec::new();
    if !is_verified_repo_root(repo_dir) {
        return watch;
    }
    let fs_dirs = resolve_git_dirs_from_fs(repo_dir);

    let head_path = git_path(repo_dir, "HEAD").or_else(|| {
        fs_dirs
            .as_ref()
            .map(|(git_dir, _)| git_dir.join("HEAD"))
            .filter(|p| p.is_file())
    });

    let Some(head_path) = head_path.filter(|p| p.is_file()) else {
        return watch;
    };
    push_unique(&mut watch, head_path.clone());

    let Ok(head_contents) = std::fs::read_to_string(&head_path) else {
        return watch;
    };
    let Some(reference) = head_contents.trim().strip_prefix("ref: ").map(str::trim) else {
        // Detached HEAD: watching HEAD alone catches every commit or checkout.
        return watch;
    };
    if reference.is_empty() {
        return watch;
    }

    let ref_path = git_path(repo_dir, reference)
        .or_else(|| fs_dirs.as_ref().map(|(_, common)| common.join(reference)));
    if let Some(ref_path) = ref_path {
        if ref_path.is_file() {
            push_unique(&mut watch, ref_path);
        } else {
            // Packed-only branch ref: watch the nearest existing ancestor directory (e.g.
            // `.git/refs/heads`) so creating the loose ref on next commit triggers a rerun.
            let mut ancestor = ref_path.parent();
            while let Some(dir) = ancestor {
                if dir.is_dir() {
                    push_unique(&mut watch, dir.to_path_buf());
                    break;
                }
                ancestor = dir.parent();
            }
        }
    }

    let packed_refs = git_path(repo_dir, "packed-refs").or_else(|| {
        fs_dirs
            .as_ref()
            .map(|(_, common)| common.join("packed-refs"))
    });
    if let Some(packed) = packed_refs.filter(|p| p.is_file()) {
        push_unique(&mut watch, packed);
    }

    watch
}

/// Resolve the HEAD commit SHA for `repo_dir` at build time (supporting normal clones and
/// linked worktrees, while refusing to inherit an enclosing parent repository's SHA for
/// nested source archives without their own `.git` root).
pub(crate) fn resolve_build_git_sha_in(repo_dir: &Path, env_sha: Option<&str>) -> Option<String> {
    if let Some(sha) = env_sha.and_then(valid_hex_sha) {
        return Some(sha);
    }
    if !is_verified_repo_root(repo_dir) {
        return None;
    }
    git_command(repo_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|raw| valid_hex_sha(&raw))
}
