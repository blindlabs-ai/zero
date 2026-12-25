// Copyright 2026 BlindLabs
//! Native `.rt` Rattle source staging, cross-target emission, and `#![no_std]` Nd linting.

#![forbid(unsafe_code)]

pub mod e2e_audit;
mod emit;
pub mod lint_nd;
mod parse;

use std::env;
use std::path::{Path, PathBuf};

pub use e2e_audit::{
    RattleAgdaCommuteReport, RattleE2eReport, RattleFnProof, format_agda_commute_report,
    format_rattle_e2e_reports, module_uses_gpu_hardware, prove_and_audit_agda_rattle_commute,
    prove_and_audit_rattle_file, prove_and_audit_rattle_path, uses_gpu_hardware,
};
pub use emit::{compile_rattle_for_target, compile_rattle_to_agx, eval_rattle_on_agx};
pub use lint_nd::{
    MAX_SAFE_LOOP_ACCUMS, RattleNdFinding, RattleNdRule, RattleNdSeverity, is_nostd_kernel_source,
    lint_rattle_nd_in_fn, lint_rattle_nd_module_header, lint_rattle_nd_source,
};
pub use parse::{
    rewrite_rattle_source, stage_path_if_rattle, stage_rattle_source, stage_rattle_source_in,
    stage_rattle_tree, stage_rattle_tree_in,
};

/// Leading dialect attribute emitted by Rattle for Rust-dialect source files.
pub const RATTLE_DIALECT_ATTR: &str = "#![dialect(Rust)]";

/// Line-preserving replacement written to staged `.rs` copies (keeps line numbers 1:1).
pub const RATTLE_COMMENTED_ATTR: &str = "// #![dialect(Rust)]";

/// Cross-compilation target triples supported natively for `.rt` Rattle sources.
pub const RATTLE_SUPPORTED_TARGETS: &[&str] = &[
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
    "aarch64-apple-darwin",
    "wasm32-unknown-unknown",
    "x86_64-unknown-none",
    "aarch64-unknown-none",
];

/// Native Apple Silicon M2 Max G14X AGX target aliases supported for `.rt` sources.
pub const RATTLE_AGX_TARGETS: &[&str] = &["agx", "metal", "metal-agx", "apple-m2-max-agx"];

/// Receipt returned when staging a `.rt` Rattle source file into a temporary `.rs` copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedRattle {
    pub original_path: PathBuf,
    pub staged_path: PathBuf,
    pub directive_stripped: bool,
    pub orig_lines: usize,
    pub staged_lines: usize,
    pub orig_sha256: String,
    pub staged_sha256: String,
}

/// Artifact receipt returned by [`compile_rattle_for_target`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleTargetArtifact {
    pub staged: StagedRattle,
    pub target_triple: String,
    pub output_path: PathBuf,
    pub crate_type: String,
    pub emit_kind: String,
    pub output_bytes: usize,
    pub output_sha256: String,
}

/// Compiled native Apple M2 Max G14X AGX artifact produced from a `.rt` Rattle source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RattleAgxArtifact {
    pub staged: StagedRattle,
    pub agx: crate::asm::agx::CompiledAgxArtifact,
    pub output_path: Option<PathBuf>,
    pub output_bytes: usize,
    pub output_sha256: String,
    pub parity_samples: usize,
}

/// Returns `true` when `path` uses the `.rt` Rattle source extension.
#[must_use]
pub fn is_rattle_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()) == Some("rt")
}

/// Returns `true` when `path` uses either `.rs` or `.rt`.
#[must_use]
pub fn is_rust_or_rattle_file(path: &Path) -> bool {
    matches!(path.extension().and_then(|e| e.to_str()), Some("rs" | "rt"))
}

/// Returns `true` when `triple` is in [`RATTLE_SUPPORTED_TARGETS`].
#[must_use]
pub fn is_supported_rattle_target(triple: &str) -> bool {
    RATTLE_SUPPORTED_TARGETS.contains(&triple)
}

/// Returns `true` when `target` selects the native Apple M2 Max G14X AGX GPU backend.
#[must_use]
pub fn is_agx_target(target: &str) -> bool {
    RATTLE_AGX_TARGETS.contains(&target)
}

/// Resolves the directory used for staged `.rt` -> `.rs` copies without mutating source trees.
#[must_use]
pub fn default_rattle_stage_dir() -> PathBuf {
    if let Ok(explicit) = env::var("ZERO_RATTLE_STAGE_DIR") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(target_dir) = env::var("CARGO_TARGET_DIR") {
        let trimmed = target_dir.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("zero-rattle-stage");
        }
    }
    env::temp_dir().join("zero-rattle-stage")
}

/// Resolves a crate source entry, preferring `rs_rel` and falling back to `rt_rel`.
#[must_use]
pub fn resolve_crate_entry_with_rattle(dir: &Path, rs_rel: &str, rt_rel: &str) -> Option<PathBuf> {
    let rs = dir.join(rs_rel);
    if rs.is_file() {
        return Some(rs);
    }
    let rt = dir.join(rt_rel);
    rt.is_file().then_some(rt)
}
