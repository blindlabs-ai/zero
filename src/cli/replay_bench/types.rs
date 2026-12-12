//! Typed schemas for `zero --replay-bench` side-by-side `J_legacy` vs `J_cal` reporting.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use crate::cli::bench_h2h::H2hFormat;

/// Configuration for `zero --replay-bench`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReplayBenchConfig {
    pub corpus_dir: Option<PathBuf>,
    pub zero_cc_bin: Option<PathBuf>,
    pub seed: u64,
    pub strict_simd: bool,
    pub self_check: bool,
    pub format: H2hFormat,
}

impl Default for ReplayBenchConfig {
    fn default() -> Self {
        Self {
            corpus_dir: None,
            zero_cc_bin: None,
            seed: 0x5EED_0047_5250_4C59u64,
            strict_simd: false,
            self_check: false,
            format: H2hFormat::Md,
        }
    }
}

/// Side-by-side legacy and calibrated timing/ratio row for one kernel.
#[derive(Clone, Debug)]
pub struct ReplayKernelPair {
    pub name: String,
    pub weight: f64,
    pub rustc_legacy_ns: f64,
    pub zero_legacy_ns: f64,
    pub j_legacy_ratio: f64,
    pub rustc_cal_ns: f64,
    pub zero_cal_ns: f64,
    pub j_cal_ratio: f64,
}

/// Full side-by-side `J_legacy` vs `J_cal` Anti-Sin-5 replay benchmark report.
#[derive(Clone, Debug)]
pub struct ReplayBenchReport {
    pub seed: u64,
    pub strict_simd: bool,
    pub kernel_count: usize,
    pub j_legacy_raw_geomean: f64,
    pub j_legacy_zipf_geomean: f64,
    pub j_legacy_min_ratio: f64,
    pub j_legacy_p10_ratio: f64,
    pub j_cal_winsorized_geomean: f64,
    pub j_cal_raw_geomean: f64,
    pub j_cal_min_ratio: f64,
    pub j_cal_p10_ratio: f64,
    pub call_reg_overhead_ns: f64,
    pub self_check_ok: bool,
    pub no_masking_invariant: bool,
    pub rows: Vec<ReplayKernelPair>,
}
