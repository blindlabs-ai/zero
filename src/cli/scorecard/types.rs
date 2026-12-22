//! Data types for the unified Anti-Goodhart Measurement & Strong-Convergence Scorecard CLI:
//! - `--corpus-funnel <dir>`: monotonic denominator funnel + top-5 Zipfian rejections
//! - `check-tcb --full-chain`: structural TCB + online ELF `QF_BV` bisimulation + Dudect Welch `|t|`
//! - `--scorecard`: unified `ZeroScorecard` report across all 5 anti-Goodhart systems

#![forbid(unsafe_code)]

/// Monotonic 6-stage denominator counts for `--corpus-funnel <dir>`.
///
/// Invariant: `n_total >= n_fe >= n_tcb >= n_exec >= n_loops >= n_monoid_hit`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunnelStageCounts {
    pub n_total: usize,
    pub n_fe: usize,
    pub n_tcb: usize,
    pub n_exec: usize,
    pub n_loops: usize,
    pub n_monoid_hit: usize,
    /// All lowered `Op::Theta` loop functions (including those with `HostEffect` or TCB blockers).
    pub n_fe_loops: usize,
}

impl FunnelStageCounts {
    /// Returns `true` iff the denominator funnel is strictly monotonic at every stage.
    #[must_use]
    pub const fn is_monotonic(&self) -> bool {
        self.n_total >= self.n_fe
            && self.n_fe >= self.n_tcb
            && self.n_tcb >= self.n_exec
            && self.n_exec >= self.n_loops
            && self.n_loops >= self.n_monoid_hit
    }
}

/// One bucket in the Zipfian rejection histogram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectionBucket {
    pub reason: String,
    pub count: usize,
}

/// Per-corpus Tri-Regime RVSDG effect and theta-loop purity breakdown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CorpusTriRegimeCounts {
    pub unlowered_pure_nodes: usize,
    pub capability_call_nodes: usize,
    pub unsafe_obligation_nodes: usize,
    pub n_pure_theta_body_loops: usize,
    pub n_impure_theta_body_loops: usize,
}

/// Complete `--corpus-funnel <dir>` report.
#[derive(Clone, Debug)]
pub struct CorpusFunnelReport {
    pub source_dir: String,
    pub counts: FunnelStageCounts,
    pub tri_regime: CorpusTriRegimeCounts,
    pub monoid_hit_rate: f64,
    pub top_rejections: Vec<RejectionBucket>,
    pub total_rejections: usize,
    pub elapsed_ms: u64,
}

/// One adversarial Dudect Welch `|t|` timing probe alongside `B_inner` and `H_spill`.
#[derive(Clone, Debug)]
pub struct DudectProbeResult {
    pub probe_name: String,
    pub kernel: String,
    pub len: usize,
    pub welch_t_abs: f64,
    pub threshold: f64,
    pub constant_time_pass: bool,
    pub expect_constant_time: bool,
    pub b_inner: u32,
    pub h_spill: usize,
    pub class_a_median_ns: f64,
    pub class_b_median_ns: f64,
}

/// Split structural TCB + online ELF `QF_BV` bisimulation + live Dudect report (`check-tcb --full-chain`).
#[derive(Clone, Debug)]
pub struct FullChainTcbReport {
    pub lean_path: String,
    pub lean_sha256: String,
    pub tcb_spec_sha256: String,
    pub forbidden_tokens: usize,
    pub tcb_files: usize,
    pub tcb_loc: usize,
    pub tcb_max_file_bytes: usize,
    pub all_files_under_40kib: bool,
    pub host_call_trampoline_checked: bool,
    pub structural_tcb_pass: bool,
    pub rule_basis_bytes: usize,
    pub vex_opcode_checked: bool,
    pub online_elf_bisim_checked: usize,
    pub online_elf_bisim_unsat: usize,
    pub online_elf_coverage: f64,
    pub dudect_probes: Vec<DudectProbeResult>,
    pub dudect_constant_time_pass: bool,
    pub lean_locks_verified: usize,
    pub all_6_lean_locks_ok: bool,
    pub agda_locks_verified: usize,
    pub all_4_agda_locks_ok: bool,
    pub workspace_unlocked_clones: usize,
    pub pass: bool,
}

/// System 1 scorecard slice (SQ-Bench & strict SIMD peer).
#[derive(Clone, Debug)]
pub struct ScorecardSqBench {
    pub raw_geomean_vs_rustc: f64,
    pub winsorized_geomean_4x: f64,
    pub min_kernel_ratio: f64,
    pub p10_kernel_ratio: f64,
    pub setup_ratio_s_zero_over_rustc: f64,
    pub memchr_vs_simd_peer: f64,
    pub strict_simd_geomean_vs_rustc: f64,
    pub strict_simd_winsorized_4x: f64,
    pub max_b_inner: u32,
    pub total_h_spill: usize,
    pub kernel_count: usize,
    pub nostd_utf8_ascii_scan_ratio: f64,
    pub soma_virtio_queue_avail_b_inner: u32,
    pub pass: bool,
}

/// System 2 scorecard slice (real-Rust corpus denominator funnel).
#[derive(Clone, Debug)]
pub struct ScorecardCorpusFunnel {
    pub source_dir: String,
    pub counts: FunnelStageCounts,
    pub tri_regime: CorpusTriRegimeCounts,
    pub monoid_hit_rate: f64,
    pub top_rejections: Vec<RejectionBucket>,
    pub pass: bool,
}

/// System 3 scorecard slice (`--fuzz-monoid-tv` support + online ELF bisim + mutation kills).
#[derive(Clone, Debug)]
pub struct ScorecardMonoidFuzz {
    pub seed: u64,
    pub generated: usize,
    pub monoid_compiled: usize,
    pub p_sup_monoid_avx2: f64,
    pub unverified_zero_support: bool,
    pub online_elf_bisim_unsat: usize,
    pub mutation_kill_count: usize,
    pub mutation_attempts: usize,
    pub sound_outliers: usize,
    pub exec_parity_ok: usize,
    pub pass: bool,
}

/// System 4 scorecard slice (`--commutator-audit` `[opt, asm]` / pass-order commutativity).
#[derive(Clone, Debug)]
pub struct ScorecardCommutator {
    pub seed: u64,
    pub total_trials: usize,
    pub defect_count: usize,
    pub commutator_defect_rate: f64,
    pub oos_algebra_monoid_hits: (usize, usize),
    pub non_associative_rejected: usize,
    pub non_associative_total: usize,
    pub pass: bool,
}

/// System 6 scorecard slice (v0.3.0.3 live native SOMA loop execution).
#[derive(Clone, Debug)]
pub struct ScorecardSomaExec {
    pub source_dir: String,
    pub total_fns: usize,
    pub theta_fns: usize,
    pub tcb_verified_loops: usize,
    pub native_exec_loops: usize,
    pub real_monoid_hits: usize,
    pub parity_mismatches: usize,
    pub pass: bool,
}

/// System 7 scorecard slice (v0.3.1 Tri-Regime Holdout accounting).
#[derive(Clone, Debug)]
pub struct ScorecardTriRegimeHoldout {
    pub source_dir: String,
    pub total_lowered_fns: usize,
    pub regime1_uncond_proven: usize,
    pub regime2_guarded_safe_bailout: usize,
    pub regime3_unproven_opaque: usize,
    pub regime2_tcb_reverified: usize,
    pub regime2_to_regime1_inflation_count: usize,
    pub lean_guarded_bailout_sha256_ok: bool,
    pub pass: bool,
}

/// Unified Anti-Goodhart `ZeroScorecard` across all 7 systems.
#[derive(Clone, Debug)]
pub struct ZeroScorecard {
    pub version: String,
    pub sq_bench: ScorecardSqBench,
    pub corpus_funnel: ScorecardCorpusFunnel,
    pub monoid_fuzz: ScorecardMonoidFuzz,
    pub commutator: ScorecardCommutator,
    pub full_chain_tcb: FullChainTcbReport,
    pub soma_exec: ScorecardSomaExec,
    pub tri_regime_holdout: ScorecardTriRegimeHoldout,
    pub overall_pass: bool,
    pub failure_reasons: Vec<String>,
}
