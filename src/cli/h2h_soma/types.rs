//! Data types for whole-crate unmodified SOMA `native_elf` replay and SQ-Fiber telemetry.

#![forbid(unsafe_code)]

use crate::ir::{Function, ProofTier};

/// Discovered unmodified pure `native_elf` candidate (`0` `Op::HostEffect` nodes).
#[derive(Clone, Debug)]
pub struct SomaReplayCandidate {
    pub fn_name: String,
    pub source_file: String,
    pub line: usize,
    pub frontend: &'static str,
    pub func: Function,
}

/// Measured 6-tuple SQ-Fiber telemetry and live `X86Exec` parity row for one unmodified function.
#[derive(Clone, Debug)]
pub struct SomaReplayRow {
    pub fn_name: String,
    pub source_file: String,
    pub line: usize,
    pub frontend: String,
    pub s_zero_us: f64,
    pub tcb_us: f64,
    pub b_inner: u32,
    pub h_spill: usize,
    pub insns: usize,
    pub code_bytes: usize,
    pub proof_tier: ProofTier,
    pub s1_out: u64,
    pub s2_out: u64,
    pub ir_nodes_before: usize,
    pub ir_nodes_after: usize,
    pub cubical_steps: usize,
    pub exec_ns_per_call: f64,
    pub energy_pj: u64,
    pub energy_source: String,
}

/// Aggregate `--h2h-soma-replay` report across unmodified `native_elf` functions.
#[derive(Clone, Debug)]
pub struct SomaReplayReport {
    pub source_dir: String,
    pub used_fallback: bool,
    pub candidates_discovered: usize,
    pub replayed_count: usize,
    pub total_fns_scanned: usize,
    pub total_loop_fns: usize,
    pub monoid_hits: usize,
    pub monoid_hit_rate: f64,
    pub total_s_zero_us: f64,
    pub total_tcb_us: f64,
    pub total_code_bytes: usize,
    pub total_insns: usize,
    pub total_energy_pj: u64,
    pub mean_ir_compression_ratio: f64,
    pub energy_source: String,
    pub rows: Vec<SomaReplayRow>,
}
