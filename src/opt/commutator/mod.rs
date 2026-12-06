//! Executable commutator defect, OOS-algebra, and 64-seed Church-Rosser
//! confluence audits.

mod ops;
mod types;

pub use ops::audit::run_commutator_audit;
pub use ops::confluence::{
    CONFLUENCE_SEED_COUNT, build_confluence_oos_kernels, build_eval_inputs, canonical_struct_hash,
    check_confluence_with_extra_rules, check_kernel_confluence_64, run_confluence_audit_64,
};
pub use types::{CommutatorAuditReport, ConfluenceError, ConfluenceReport, ConfluenceViolation};
