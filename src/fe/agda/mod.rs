// Copyright 2026 BlindLabs
//! First-class Cubical Agda (`--cubical --safe --guardedness`) frontend for `zero`.
//!
//! Tissue layout (star topology, all files `< 20 KiB`, `#![forbid(unsafe_code)]`):
//! - `mod.rs`: shared data types, binary/version discovery, public re-exports.
//! - `hygiene.rs`: fail-closed ASCII, safe-pragma, soundness-escape scanner, and Kahn Merkle DAG.
//! - `driver.rs`: parallel Kahn-DAG checker, content-addressed warm SHA-256 cache, `--interaction-json`
//!   normal-form evaluator, generalized extractor, and portable `agda.lock` verifier.
//! - `lower.rs`: pure Cubical Agda kernel -> `zero::ir::RvsdgModule` lowerer for verified native
//!   x86-64 / ARM64 / Apple Metal 4 / Wasm32 compilation with Z3 TV and `ZICF0001` certificates.

#![forbid(unsafe_code)]

pub mod driver;
pub mod emit_rattle;
pub mod emit_rattle_eval;
pub mod emit_rattle_grid;
pub mod hygiene;
pub mod lower;
pub mod lower_grid;
pub mod quotient;
pub mod saturate;

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

pub use driver::{
    check_agda_files, check_agda_path, default_agda_cache_dir, eval_agda_expr, extract_agda_expr,
    lock_agda_dir, verify_agda_lock, verify_agda_lock_if_present,
};
pub use emit_rattle::*;
pub use hygiene::{
    AgdaModuleMeta, AgdaStaticAudit, audit_agda_source, build_agda_merkle_dag, parse_agda_meta,
};
pub use lower::{
    AgdaKernelInfo, lower_agda_file_to_rvsdg, lower_agda_source_to_rvsdg,
    verify_agda_rvsdg_oracle_parity,
};
pub use quotient::{
    AgdaInterfaceQuotient, AgdaSccUnit, build_agda_scc_condensation, compute_interface_quotient,
};
pub use saturate::{
    AgdaPathLaw, PatExpr, SaturationReceipt, extract_agda_path_laws, saturate_rvsdg_with_agda_laws,
};

/// Default mandatory safety flags enforced on every first-class Cubical Agda check.
pub const AGDA_SAFE_FLAGS: &[&str] = &["--cubical", "--safe", "--guardedness"];

/// Lockfile header tag for portable `agda.lock` manifests.
pub const AGDA_LOCK_HEADER: &str = "# zero-agda-lock v1";

/// Options controlling `zero agda check` execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaCheckOptions {
    pub use_cache: bool,
    pub cache_dir: Option<PathBuf>,
    pub jobs: usize,
    pub require_safe_options: bool,
    pub max_file_bytes: Option<usize>,
}

impl Default for AgdaCheckOptions {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self {
            use_cache: true,
            cache_dir: None,
            jobs: cpus.min(8).max(1),
            require_safe_options: true,
            max_file_bytes: None,
        }
    }
}

/// Per-module verification receipt returned by [`check_agda_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaFileReport {
    pub path: PathBuf,
    pub module_name: String,
    pub source_sha256: String,
    pub interface_sha256: String,
    pub merkle_key: String,
    pub bytes: usize,
    pub lines: usize,
    pub theorem_count: usize,
    pub local_deps: Vec<String>,
    pub scc_id: usize,
    pub is_cyclic_scc: bool,
    pub cache_hit: bool,
    pub elapsed_ms: u64,
}

/// Aggregate verification receipt returned by [`check_agda_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaCheckReport {
    pub root: PathBuf,
    pub agda_version: String,
    pub modules_checked: usize,
    pub cache_hits: usize,
    pub cold_checked: usize,
    pub wave_count: usize,
    pub scc_count: usize,
    pub cyclic_scc_count: usize,
    pub elapsed_ms: u64,
    pub files: Vec<AgdaFileReport>,
}

/// Single entry inside a portable `agda.lock` manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaLockEntry {
    pub rel_path: String,
    pub sha256: String,
}

/// Receipt returned by [`lock_agda_dir`] and [`verify_agda_lock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaLockReport {
    pub dir: PathBuf,
    pub manifest_path: PathBuf,
    pub check_only: bool,
    pub entries: Vec<AgdaLockEntry>,
    pub check_report: AgdaCheckReport,
}

/// Receipt returned by [`extract_agda_expr`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgdaExtractReceipt {
    pub agda_file: PathBuf,
    pub expr: String,
    pub out_path: PathBuf,
    pub check_only: bool,
    pub updated: bool,
    pub output_bytes: usize,
    pub output_sha256: String,
    pub elapsed_ms: u64,
}

/// Returns `true` when `path` uses the `.agda` source extension.
#[must_use]
pub fn is_agda_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("agda")
}

/// Resolves the local `agda` binary portably (`ZERO_AGDA_BIN` -> `PATH` -> `$HOME/.local/bin/agda`).
#[must_use]
pub fn resolve_agda_bin() -> Option<PathBuf> {
    if let Some(p) = env::var_os("ZERO_AGDA_BIN").map(PathBuf::from)
        && p.is_file()
    {
        return Some(p);
    }
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let cand = dir.join("agda");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Some(home) = env::var_os("HOME").map(PathBuf::from) {
        let cand = home.join(".local/bin/agda");
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

static AGDA_VER_CACHE: OnceLock<String> = OnceLock::new();

/// Queries and caches `agda --version` (first line) to key the content-addressed proof cache.
pub fn agda_version_fingerprint(agda_bin: &Path) -> Result<String, String> {
    if let Some(v) = AGDA_VER_CACHE.get() {
        return Ok(v.clone());
    }
    let out = Command::new(agda_bin)
        .arg("--version")
        .output()
        .map_err(|e| format!("spawn {} --version: {e}", agda_bin.display()))?;
    if !out.status.success() {
        return Err(format!(
            "agda --version failed with status {}",
            out.status
        ));
    }
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("agda-unknown")
        .trim()
        .to_owned();
    let _ = AGDA_VER_CACHE.set(first.clone());
    Ok(first)
}
