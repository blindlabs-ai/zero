//! Executable commutator defect and out-of-sample (OOS) algebra audit.

mod ops;
mod types;

pub use ops::audit::run_commutator_audit;
pub use types::CommutatorAuditReport;
