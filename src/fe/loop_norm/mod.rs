//! Canonical counted-loop quotient normalization and `WhyNotFe` diagnostics
//! for `zero-fe`.

mod ops;
pub mod types;

pub use ops::{
    HotPathThetaClass, classify_hot_path_theta, diagnose_fe_function, diagnose_fe_source,
    normalize_counted_loops,
};
pub use types::{FeFuncDiagnostic, FeRejectionReason};
