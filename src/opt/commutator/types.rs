//! Report types for the executable `[opt_passes, classify]` commutator and
//! OOS-algebra combinator audit.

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
