//! Data types for the Zipfian-weighted `no_std`/systems `--h2h-bench` suite.

#![forbid(unsafe_code)]

use crate::ir::ProofTier;

/// Empirical domain family in the 12,538-function audit corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipfDomain {
    Soma,
    ZeroRans,
    ZeroProxy,
    NostdCore,
}

impl ZipfDomain {
    /// Canonical lowercase domain tag for tables and JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Soma => "soma",
            Self::ZeroRans => "zero-rans",
            Self::ZeroProxy => "zero-proxy",
            Self::NostdCore => "nostd_core",
        }
    }

    /// Measured function count of this domain in the 12,538-fn corpus.
    #[must_use]
    pub const fn corpus_fns(self) -> usize {
        match self {
            Self::Soma => super::consts::ZIPF_DOMAIN_SOMA_FNS,
            Self::ZeroRans => super::consts::ZIPF_DOMAIN_ZRANS_FNS,
            Self::ZeroProxy => super::consts::ZIPF_DOMAIN_ZPROXY_FNS,
            Self::NostdCore => super::consts::ZIPF_DOMAIN_NOSTD_FNS,
        }
    }
}

/// Execution shape of a Zipfian benchmark kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipfKernelShape {
    /// Fixed-width 8-lane array kernel, evaluated at 16 KiB batch (`batch_lift_0d_to_1d`).
    Batch8,
    /// Fixed-width 8-lane 0D kernel evaluated over 16 KiB via symmetric C batch loop.
    Batch8ZeroD,
    /// Dynamic-length cyclic `Theta` slice kernel (`N = elems`).
    SliceLoop,
}

/// Specification for one Zipfian-weighted `no_std`/systems benchmark kernel.
#[derive(Clone, Copy, Debug)]
pub struct ZipfKernelSpec {
    pub name: &'static str,
    pub domain: ZipfDomain,
    pub weight_permille: u32,
    pub weight: f64,
    pub shape: ZipfKernelShape,
    pub elems: usize,
    pub use_mir_fe: bool,
    pub source: &'static str,
}

/// Measured head-to-head result row for one Zipfian-weighted kernel.
#[derive(Clone, Debug)]
pub struct ZipfH2hRow {
    pub domain: String,
    pub kernel: String,
    pub weight_permille: u32,
    pub weight: f64,
    pub elems: usize,
    pub rustc_ns: f64,
    pub zero_ns: f64,
    pub speedup_vs_rustc: f64,
    pub zero_cc_ns: Option<f64>,
    pub zero_cc_note: String,
    pub zero_compile_us: f64,
    pub zero_cc_compile_us: Option<f64>,
    pub tcb_us: f64,
    pub insns: usize,
    pub vex_c4: bool,
    pub spills: usize,
    pub proof_tier: ProofTier,
    pub outcome: String,
}

/// Six-tuple SQ-Fiber telemetry row `(S_zero_us, S_rustc_us, Q_vs_rustc, B_inner, H_spill, oracle_type)`.
#[derive(Clone, Debug)]
pub struct ZipfSqFiberRow {
    pub kernel: String,
    pub s_zero_us: f64,
    pub s_rustc_us: f64,
    pub q_vs_rustc: f64,
    pub b_inner: u32,
    pub h_spill: usize,
    pub oracle_type: &'static str,
}

/// Aggregate Zipfian-weighted summary across all 10 domain kernels.
#[derive(Clone, Debug)]
pub struct ZipfH2hSummary {
    pub corpus_total_fns: usize,
    pub benchmarked_domain_fns: usize,
    pub total_weight_permille: u32,
    pub geomean_vs_rustc: f64,
    pub winsorized_geomean_vs_rustc: f64,
    pub min_kernel_ratio: f64,
    pub p10_kernel_ratio: f64,
    pub pure_native_zero_min_ratio: f64,
    pub pure_native_zero_geomean: f64,
    pub global_local_composite_min_ratio: f64,
    pub global_local_composite_geomean: f64,
    pub setup_ratio_s_zero_over_rustc: f64,
    pub memchr_vs_simd_peer: f64,
    pub strict_simd_geomean_vs_rustc: f64,
    pub strict_simd_winsorized_geomean: f64,
    pub strict_simd: bool,
    pub geomean_vs_zcc: Option<f64>,
    pub zcc_supported_count: usize,
    pub zero_total_compile_us: f64,
    pub rustc_total_compile_us: f64,
    pub zero_cc_total_compile_us: Option<f64>,
    pub wins: usize,
    pub ties: usize,
    pub losses: usize,
    pub max_b_inner: u32,
    pub total_h_spill: usize,
}

/// Complete Zipfian-weighted `no_std`/systems head-to-head report.
#[derive(Clone, Debug)]
pub struct ZipfH2hReport {
    pub nominal_ghz: f64,
    pub zero_cc_available: bool,
    pub rows: Vec<ZipfH2hRow>,
    pub fiber_metrics: Vec<ZipfSqFiberRow>,
    pub summary: ZipfH2hSummary,
}
