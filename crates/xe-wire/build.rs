// Copyright (c) 2026 xengine Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

use std::path::PathBuf;

#[path = "src/git_watch.rs"]
mod git_watch;

fn main() {
    println!("cargo:rerun-if-env-changed=XENGINE_GIT_SHA");
    println!("cargo:rerun-if-env-changed=XENGINE_BUILD_IMAGE_DIGEST");

    let manifest_dir =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_else(|| ".".into()));
    let repo_dir = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or(&manifest_dir);

    for path in git_watch::resolve_git_watch_paths(repo_dir) {
        println!("cargo:rerun-if-changed={}", path.display());
    }

    let env_sha = std::env::var("XENGINE_GIT_SHA").ok();
    let resolved_sha =
        git_watch::resolve_build_git_sha_in(repo_dir, env_sha.as_deref()).unwrap_or_default();
    // Always emit `XENGINE_BUILD_GIT_SHA` (empty when unresolved) so Cargo shadows any stale
    // ambient `XENGINE_BUILD_GIT_SHA` variable inherited from the build environment.
    println!("cargo:rustc-env=XENGINE_BUILD_GIT_SHA={resolved_sha}");

    let resolved_digest = std::env::var("XENGINE_BUILD_IMAGE_DIGEST")
        .ok()
        .map(|raw| raw.trim().to_owned())
        .unwrap_or_default();
    println!("cargo:rustc-env=XENGINE_BUILD_IMAGE_DIGEST={resolved_digest}");
}
