//! Report types for the executable `[opt_passes, classify]` commutator and
//! OOS-algebra combinator audit, plus 64-seed Church-Rosser confluence checks.

/// Summary returned by `run_commutator_audit(seed)`.
#[derive(Clone, Debug, PartialEq)]
pub struct CommutatorAuditReport {
    pub seed: u64,
    pub total_trials: usize,
    pub defect_count: usize,
    pub commutator_defect_rate: f64,
    pub eval_parity_ok: usize,
    pub oos_algebra_monoid_hits: (usize, usize),
    pub non_associative_rejected: usize,
    pub non_associative_total: usize,
    pub pass: bool,
}

/// Witness of non-confluent aegraph saturation between two schedule seeds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfluenceViolation {
    pub kernel_name: String,
    pub seed_a: u64,
    pub seed_b: u64,
    pub hash_a: u64,
    pub hash_b: u64,
    pub eval_diverged: bool,
}

/// Error returned by the 64-seed Church-Rosser confluence verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfluenceError {
    OptimizeFailed {
        kernel_name: String,
        seed: u64,
        detail: String,
    },
    EvalFailed {
        kernel_name: String,
        seed: u64,
        detail: String,
    },
    Divergence(ConfluenceViolation),
}

/// Summary of a 64-seed SplitMix64 Church-Rosser confluence check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfluenceReport {
    pub base_seed: u64,
    pub num_seeds: usize,
    pub kernels_checked: usize,
    pub baseline_hash: u64,
    pub all_hashes_equal: bool,
    pub all_evals_equal: bool,
    pub distinct_hashes: Vec<u64>,
}
