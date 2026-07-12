//! End-to-end tests for the CUDA `nvcc` adapter (whole-invocation
//! caching of a single-source `-c` device compile).
//!
//! Drives the real `kache` binary as `kache nvcc -c foo.cu -o foo.o` and
//! asserts:
//!   1. a cold compile misses and stores, a warm rebuild is a local hit;
//!   2. editing host-only `#ifndef __CUDA_ARCH__` code busts the key
//!      (the soundness hole that makes `nvcc -E` unusable as a key);
//!   3. the same source at two *different absolute paths* sharing one
//!      cache produces a hit and a byte-identical object — the
//!      cross-machine portability the remote cache depends on.
//!
//! Unix-only and **gated on a working `nvcc`**: nvcc compiles a `.cu` to
//! an object without any GPU present, so this runs anywhere the CUDA
//! toolkit is installed and is a silent no-op elsewhere (CI runners
//! without CUDA), mirroring how the cc unit tests skip when `cc` is
//! absent.

#![cfg(unix)]

use std::fs;
use std::path::Path;
use std::process::Command;

fn kache_binary() -> &'static str {
    env!("CARGO_BIN_EXE_kache")
}

/// Is a working `nvcc` on PATH? The whole suite no-ops when not.
fn nvcc_available() -> bool {
    Command::new("nvcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// A `.cu` translation unit with a header and host-only guarded code —
/// the shape that exposes the `__CUDA_ARCH__` soundness hole.
const KERNEL_CU: &str = r#"
#include "k.cuh"
__device__ int bump(int x) { return x + 1; }
__global__ void addk(const int* a, int* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + bump(0);
}
#ifndef __CUDA_ARCH__
int host_only_marker() { return HOST_MARKER_VALUE; }
#endif
"#;

const KERNEL_CUH: &str = r#"
#pragma once
#define HOST_MARKER_VALUE 42
__device__ int bump(int x);
#ifndef __CUDA_ARCH__
int host_only_marker();
#endif
"#;

/// Run `kache nvcc <args>` in `cwd` against `cache_dir`, returning
/// (success, combined stderr). `KACHE_PROGRESS=verbose` makes the
/// hit/miss decision observable on stderr.
fn run_kache_nvcc(cwd: &Path, cache_dir: &Path, args: &[&str]) -> (bool, String) {
    let output = Command::new(kache_binary())
        .arg("nvcc")
        .args(args)
        .current_dir(cwd)
        .env("KACHE_CACHE_DIR", cache_dir)
        .env("KACHE_PROGRESS", "verbose")
        .env("KACHE_LOCAL_ONLY", "1") // hermetic: never touch a remote
        .output()
        .expect("spawning kache nvcc");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    (output.status.success(), stderr)
}

fn write_project(dir: &Path) {
    fs::write(dir.join("k.cu"), KERNEL_CU).unwrap();
    fs::write(dir.join("k.cuh"), KERNEL_CUH).unwrap();
}

#[test]
fn nvcc_cold_miss_then_warm_local_hit() {
    if !nvcc_available() {
        eprintln!("skipping: nvcc not available");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("cache");
    write_project(dir.path());
    let args = ["-c", "k.cu", "-o", "k.o", "-arch=sm_75"];

    let (ok, err) = run_kache_nvcc(dir.path(), &cache, &args);
    assert!(ok, "cold compile failed: {err}");
    assert!(err.contains("miss"), "cold compile should miss: {err}");
    assert!(dir.path().join("k.o").exists(), "object not produced");

    fs::remove_file(dir.path().join("k.o")).unwrap();
    let (ok, err) = run_kache_nvcc(dir.path(), &cache, &args);
    assert!(ok, "warm compile failed: {err}");
    assert!(err.contains("local hit"), "warm compile should hit: {err}");
    assert!(
        dir.path().join("k.o").exists(),
        "object not restored on hit"
    );
}

#[test]
fn nvcc_host_only_edit_busts_the_key() {
    if !nvcc_available() {
        eprintln!("skipping: nvcc not available");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let cache = dir.path().join("cache");
    write_project(dir.path());
    let args = ["-c", "k.cu", "-o", "k.o", "-arch=sm_75"];

    let (ok, _) = run_kache_nvcc(dir.path(), &cache, &args);
    assert!(ok);

    // Change ONLY host-only code guarded by `#ifndef __CUDA_ARCH__`.
    // `nvcc -E` (which always defines __CUDA_ARCH__) would not see this
    // change; hashing raw file content does. Must miss.
    let edited = KERNEL_CU.replace("return HOST_MARKER_VALUE;", "return 999;");
    fs::write(dir.path().join("k.cu"), edited).unwrap();
    fs::remove_file(dir.path().join("k.o")).unwrap();

    let (ok, err) = run_kache_nvcc(dir.path(), &cache, &args);
    assert!(ok, "recompile failed: {err}");
    assert!(
        err.contains("miss"),
        "host-only __CUDA_ARCH__ edit must bust the key (soundness): {err}"
    );
}

#[test]
fn nvcc_cross_clone_key_and_object_are_portable() {
    if !nvcc_available() {
        eprintln!("skipping: nvcc not available");
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let cache = root.path().join("shared-cache");
    let clone_a = root.path().join("clone-a");
    let clone_b = root.path().join("some/deeper/clone-b");
    fs::create_dir_all(&clone_a).unwrap();
    fs::create_dir_all(&clone_b).unwrap();
    write_project(&clone_a);
    write_project(&clone_b);
    let args = ["-c", "k.cu", "-o", "k.o", "-arch=sm_75"];

    // Build in clone A (miss+store) at one absolute path.
    let (ok, err) = run_kache_nvcc(&clone_a, &cache, &args);
    assert!(ok, "clone A build failed: {err}");
    assert!(err.contains("miss"), "clone A should miss: {err}");

    // Build the identical source in clone B (a *different* absolute path)
    // against the SAME cache. A hit proves the cache key is path-portable.
    let (ok, err) = run_kache_nvcc(&clone_b, &cache, &args);
    assert!(ok, "clone B build failed: {err}");
    assert!(
        err.contains("local hit"),
        "clone B should hit across build roots (key portability): {err}"
    );

    // The restored object must be byte-identical to clone A's — the
    // precondition for sharing it over the remote cache.
    let a = fs::read(clone_a.join("k.o")).unwrap();
    let b = fs::read(clone_b.join("k.o")).unwrap();
    assert_eq!(a, b, "objects differ across build roots — not remote-shareable");
}
