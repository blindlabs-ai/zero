//! Public report types and anti-Goodhart support predicates for `monoid_fuzz`.

/// Per-`MonoidVecKind`-drawer compiled kernel counts in a fuzz campaign.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MonoidClassCounts {
    pub assoc_fold: usize,
    pub byte_pred_scan: usize,
    pub lut16_map: usize,
    pub masked_ring_stride: usize,
}

impl MonoidClassCounts {
    /// Returns `true` iff every one of the 4 `MonoidVecKind` drawers compiled at least once.
    #[must_use]
    pub const fn all_nonzero(&self) -> bool {
        self.assoc_fold > 0
            && self.byte_pred_scan > 0
            && self.lut16_map > 0
            && self.masked_ring_stride > 0
    }
}

/// Fail-closed anti-Goodhart zero-support predicate (`#1153` Lock #2).
#[must_use]
pub const fn compute_unverified_zero_support(
    p_sup_monoid_avx2: f64,
    monoid_compiled: usize,
    online_elf_bisim_unsat: usize,
    mutation_kill_count: usize,
) -> bool {
    p_sup_monoid_avx2 < 0.05
        || monoid_compiled == 0
        || online_elf_bisim_unsat == 0
        || mutation_kill_count == 0
}

/// Aggregate report returned by [`crate::monoid_fuzz::run_monoid_fuzz_tv`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MonoidFuzzReport {
    pub seed: u64,
    pub generated: usize,
    pub monoid_generated: usize,
    pub monoid_compiled: usize,
    pub compiled_ok: usize,
    pub p_sup_monoid_avx2: f64,
    pub unverified_zero_support: bool,
    pub class_counts: MonoidClassCounts,
    pub tcb_verified: usize,
    pub online_elf_bisim_unsat: usize,
    pub mutation_kill_count: usize,
    pub mutation_attempts: usize,
    pub opt_asm_commutator_defects: usize,
    pub sound_outliers: usize,
    pub exec_parity_ok: usize,
    pub rejected_fail_closed: usize,
    pub elapsed_ms: u64,
}
