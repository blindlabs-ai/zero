//! Data types and configuration for the Zipfian narrow-body profiler.

use super::consts::{DEFAULT_TOP_K, TAIL_TOP_K};

/// Configuration for `run_zipf_profile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZipfConfig {
    pub audit_external: bool,
    pub exclude_cfg_test: bool,
    pub include_perf: bool,
    pub top_k: usize,
    pub tail_k: usize,
    pub skip_files: Vec<String>,
}

impl Default for ZipfConfig {
    fn default() -> Self {
        Self::self_audit()
    }
}

impl ZipfConfig {
    /// Strict first-party crate profile configuration.
    #[must_use]
    pub fn self_audit() -> Self {
        Self {
            audit_external: false,
            exclude_cfg_test: true,
            include_perf: true,
            top_k: DEFAULT_TOP_K,
            tail_k: TAIL_TOP_K,
            skip_files: Vec::new(),
        }
    }

    /// External third-party crate profile configuration (`--audit-external`).
    #[must_use]
    pub fn external_audit() -> Self {
        Self {
            audit_external: true,
            exclude_cfg_test: true,
            include_perf: true,
            top_k: DEFAULT_TOP_K,
            tail_k: TAIL_TOP_K,
            skip_files: Vec::new(),
        }
    }
}

/// Ranked Zipfian blocker bucket aggregated over canonicalized blocker templates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZipfBucket {
    pub rank: usize,
    pub key: String,
    pub kind: String,
    pub template: String,
    pub fn_count: usize,
    pub total_weight: u64,
    pub share_permille: u32,
    pub cum_permille: u32,
    pub sample_file: String,
    pub sample_fn: String,
    pub sample_line: usize,
}

/// Per-file spectral-edge wall-time measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileTailEntry {
    pub rank: usize,
    pub file: String,
    pub fns_scanned: usize,
    pub censored_fns: usize,
    pub wall_us: u64,
}

/// Aggregated Zipfian narrow-body profile across one or more target paths.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ZipfProfileReport {
    pub paths: Vec<String>,
    pub audit_external: bool,
    pub files_scanned: usize,
    pub lines_scanned: usize,
    pub total_fns: usize,
    pub tcb_compiled_fns: usize,
    pub native_elf_fns: usize,
    pub mir_barrier_tcb_fns: usize,
    pub fe_fallback_tcb_fns: usize,
    pub static_prover_fns: usize,
    pub async_mealy_fns: usize,
    pub host_shell_fns: usize,
    pub proven_fns: usize,
    pub censored_fns: usize,
    pub conserved: bool,
    pub proven_weight: u64,
    pub total_censored_weight: u64,
    pub m_obs_permille: u32,
    pub count_permille: u32,
    pub max_wall_us: u64,
    pub median_wall_us: u64,
    pub spectral_ratio_permille: u64,
    pub elapsed_us: u64,
    pub total_buckets: usize,
    pub buckets: Vec<ZipfBucket>,
    pub tail_files: Vec<FileTailEntry>,
}
