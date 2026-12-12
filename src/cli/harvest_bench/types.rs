//! Typed schemas for `zero --harvest-bench` stratified corpus benchmarking.

#![forbid(unsafe_code)]

use std::path::PathBuf;

use crate::asm::LoweredFunction;
use crate::cli::bench_h2h::H2hFormat;
use crate::ir::Function;

/// Default path to the `H_50` blind-holdout SHA-256 hash list.
pub const DEFAULT_HOLDOUT_SHA256_PATH: &str = "/tmp/zero_top5000/holdout_names.sha256";

/// Default path to the `E_997` retired exclusion crate/name list.
pub const DEFAULT_EXCLUSIONS_TXT_PATH: &str = "/tmp/holdout28_exclusions.txt";

/// Stratified benchmark bucket based on complexity and control/vector structure.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Stratum {
    SmallScalar,
    MediumBranch,
    LoopSimd,
}

impl Stratum {
    /// Short single-letter stratum code (`S`, `M`, `L`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::SmallScalar => "S",
            Self::MediumBranch => "M",
            Self::LoopSimd => "L",
        }
    }

    /// Descriptive stratum label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SmallScalar => "small_scalar",
            Self::MediumBranch => "medium_branch",
            Self::LoopSimd => "loop_simd",
        }
    }
}

/// Root-cause failure taxonomy for sub-parity or rejected harvested kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum FailureClass {
    Pass,
    RustcIsaFloor,
    ZeroAbiPrologueOverhead,
    ZeroGlobalWaterfillMiss,
    ZeroLocalRegAllocSpill,
    ZeroSimdVectorizeMiss,
    FrontendLoweringGap,
    PreconditionTimeout,
    ConstantOutput,
    Sub64SignedAbiMismatch,
    ParityMismatch,
}

const FAILURE_CLASS_NAMES: [&str; 11] = [
    "Pass",
    "RustcIsaFloor",
    "ZeroAbiPrologueOverhead",
    "ZeroGlobalWaterfillMiss",
    "ZeroLocalRegAllocSpill",
    "ZeroSimdVectorizeMiss",
    "FrontendLoweringGap",
    "PreconditionTimeout",
    "ConstantOutput",
    "Sub64SignedAbiMismatch",
    "ParityMismatch",
];

impl FailureClass {
    /// Canonical identifier for reports and JSON telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        FAILURE_CLASS_NAMES[self as usize]
    }
}

/// Configuration for `zero --harvest-bench`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HarvestBenchConfig {
    pub corpus_dir: PathBuf,
    pub out_dir: PathBuf,
    pub seed: u64,
    pub min_s: usize,
    pub min_m: usize,
    pub min_l: usize,
    pub min_total: usize,
    pub max_crates: usize,
    pub verify_tv: bool,
    pub self_check: bool,
    pub format: H2hFormat,
    pub holdout_sha256_path: PathBuf,
    pub exclusions_txt_path: PathBuf,
}

impl HarvestBenchConfig {
    /// Builds a default configuration targeting `corpus_dir` with `S>=40, M>=30, L>=30`.
    #[must_use]
    pub fn with_corpus(corpus_dir: PathBuf) -> Self {
        Self {
            corpus_dir,
            out_dir: std::env::temp_dir().join("zero_harvest_bench"),
            seed: 0x5EED_0047_4852_5631u64,
            min_s: 40,
            min_m: 30,
            min_l: 30,
            min_total: 100,
            max_crates: 300,
            verify_tv: false,
            self_check: false,
            format: H2hFormat::Md,
            holdout_sha256_path: PathBuf::from(DEFAULT_HOLDOUT_SHA256_PATH),
            exclusions_txt_path: PathBuf::from(DEFAULT_EXCLUSIONS_TXT_PATH),
        }
    }
}

/// One unmodified pure kernel harvested from the dev corpus and certified to native ELF64.
#[derive(Clone, Debug)]
pub struct HarvestedKernel {
    pub id: String,
    pub crate_name: String,
    pub crate_rank: usize,
    pub fn_name: String,
    pub source_file: String,
    pub line: usize,
    pub consts_source: String,
    pub fn_source: String,
    pub stratum: Stratum,
    pub structural_hash: u64,
    pub direct_insns: usize,
    pub has_theta: bool,
    pub has_simd: bool,
    pub hot_spills: usize,
    pub moves: usize,
    pub candidates_evaluated: usize,
    pub func: Function,
    pub lowered: LoweredFunction,
}

/// Summary of the selection + exclusion pass before timing.
#[derive(Clone, Debug)]
pub struct HarvestSelectionResult {
    pub kernels: Vec<HarvestedKernel>,
    pub total_crates_scanned: usize,
    pub excluded_e987_skipped: usize,
    pub frontend_lowering_gaps: usize,
    pub duplicates_deduped: usize,
    pub count_s: usize,
    pub count_m: usize,
    pub count_l: usize,
}

/// Measured raw output from executing the symmetric C driver.
#[derive(Clone, Debug)]
pub struct ExecutedKernelMetrics {
    pub id: String,
    pub zero_ns: f64,
    pub rustc_ns: f64,
    pub alloc_bytes: usize,
    pub parity_failures: usize,
    pub zero_insns: usize,
    pub rustc_insns: usize,
    pub rustc_has_ymm: bool,
    pub timed_out: bool,
    pub constant_output: bool,
    pub first_err: String,
}

/// Measured timing, parity, and taxonomy row for one harvested kernel.
#[derive(Clone, Debug)]
pub struct HarvestRow {
    pub id: String,
    pub crate_name: String,
    pub fn_name: String,
    pub stratum: Stratum,
    pub zero_ns: f64,
    pub rustc_ns: f64,
    pub speedup: f64,
    pub zero_insns: usize,
    pub rustc_insns: usize,
    pub rustc_has_ymm: bool,
    pub alloc_bytes: usize,
    pub parity_failures: usize,
    pub failure_class: FailureClass,
    pub detail: String,
}

/// Full stratified benchmark report and hard-gate verdict.
#[derive(Clone, Debug)]
pub struct HarvestReport {
    pub corpus_dir: String,
    pub seed: u64,
    pub total_crates_scanned: usize,
    pub excluded_e987_skipped: usize,
    pub frontend_lowering_gaps: usize,
    pub duplicates_deduped: usize,
    pub count_s: usize,
    pub count_m: usize,
    pub count_l: usize,
    pub total_kernels: usize,
    pub min_s_speedup: f64,
    pub geomean_s: f64,
    pub geomean_m: f64,
    pub geomean_l: f64,
    pub raw_geomean_all: f64,
    pub winsorized_geomean_all: f64,
    pub min_all_speedup: f64,
    pub p10_all_speedup: f64,
    pub total_alloc_bytes: usize,
    pub total_parity_failures: usize,
    pub call_reg_overhead_delta_ns: f64,
    pub self_check_passed: bool,
    pub gate_pass: bool,
    pub failure_reasons: Vec<String>,
    pub rows: Vec<HarvestRow>,
}
