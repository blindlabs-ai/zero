//! Cargo-free native Rust + zero DAG build driver (`zero build`, `zero run`, `zero test`).

#![forbid(unsafe_code)]

pub mod build_script;
pub mod cache;
pub mod cfg_eval;
pub mod compile;
mod compile_tests;
pub mod compile_waves;
mod iface_lex;
pub mod iface_quotient;
pub mod plan;
mod plan_local;
mod plan_targets;
pub mod policy;
pub mod runner;
mod schedule;
pub mod trim_meta;
pub mod unify;

use std::path::PathBuf;
use std::process::ExitCode;

use crate::cli::fp_contract::FpContractMode;
pub use policy::NativePolicy;

/// Subcommand mode for the Cargo-free native build driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeBuildKind {
    Build,
    Run,
    Test,
}

impl Default for NativeBuildKind {
    fn default() -> Self {
        Self::Build
    }
}

/// Configuration for a Cargo-free `zero build` / `zero run` / `zero test` execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeBuildCmd {
    pub kind: NativeBuildKind,
    pub manifest_path: Option<PathBuf>,
    pub target_dir: Option<PathBuf>,
    pub release: bool,
    pub portable: bool,
    pub native_nd: bool,
    pub trim_paths: bool,
    pub audit_spills: bool,
    pub strict_spills: bool,
    pub fp_contract: Option<FpContractMode>,
    pub bin_name: Option<String>,
    pub packages: Vec<String>,
    pub lib_only: bool,
    pub locked: bool,
    pub test_filter: Option<String>,
    pub features: Vec<String>,
    pub no_default_features: bool,
    pub passthrough_args: Vec<String>,
}

impl Default for NativeBuildCmd {
    fn default() -> Self {
        Self {
            kind: NativeBuildKind::Build,
            manifest_path: None,
            target_dir: None,
            release: true,
            portable: false,
            native_nd: true,
            trim_paths: true,
            audit_spills: false,
            strict_spills: false,
            fp_contract: None,
            bin_name: None,
            packages: Vec::new(),
            lib_only: false,
            locked: false,
            test_filter: None,
            features: Vec::new(),
            no_default_features: false,
            passthrough_args: Vec::new(),
        }
    }
}

/// Deterministic build/execution summary returned by [`run_native_build`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeBuildReport {
    pub kind: NativeBuildKind,
    pub manifest_path: PathBuf,
    pub target_dir: PathBuf,
    pub profile: String,
    pub total_crates: usize,
    pub compiled_crates: usize,
    pub skipped_cached: usize,
    pub early_cutoff_crates: usize,
    pub zero_wrapped_crates: usize,
    pub built_binaries: Vec<PathBuf>,
    pub test_binaries: Vec<PathBuf>,
    pub tests_passed: usize,
    pub elapsed_ms: u64,
    pub rustc_version: String,
    pub fp_contract: FpContractMode,
    pub stdout_captured: String,
}

/// Dispatches `zero build ...`, `zero run ...`, or `zero test ...` before legacy CLI parsing.
#[must_use]
pub fn try_handle_native_build(args: &[String]) -> Option<Result<ExitCode, String>> {
    runner::try_handle_native_build(args)
}

/// Dispatches `zero build ...`, `zero run ...`, or `zero test ...` using a pre-parsed [`NativePolicy`].
#[must_use]
pub fn try_handle_native_build_with_policy(
    args: &[String],
    policy: &NativePolicy,
) -> Option<Result<ExitCode, String>> {
    runner::try_handle_native_build_with_policy(args, policy)
}

/// Executes a Cargo-free native DAG build, run, or test plan directly via `rustc` + `zero`.
pub fn run_native_build(cmd: &NativeBuildCmd) -> Result<NativeBuildReport, String> {
    runner::run_native_build(cmd)
}
