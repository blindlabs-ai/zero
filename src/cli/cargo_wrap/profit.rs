//! SSOT profitability gate for `zero cargo` splicing.

#![forbid(unsafe_code)]

use std::env;

use crate::cli::offload_tier::{OffloadAssessment, OffloadTier};

/// Decision returned by [`should_splice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfitDecision {
    pub splice: bool,
    pub reason: &'static str,
}

/// Returns `true` when `ZERO_WRAP_ALL_FNS=1` forces splicing of all lowered functions.
#[must_use]
pub fn wrap_all_enabled() -> bool {
    env::var("ZERO_WRAP_ALL_FNS").as_deref() == Ok("1")
}

/// Returns `true` when `ZERO_WRAP_TRACE=1` enables skip telemetry on stderr.
#[must_use]
pub fn trace_enabled() -> bool {
    env::var("ZERO_WRAP_TRACE").as_deref() == Ok("1")
}

/// Decides whether splicing a compiled native kernel is profitable over `rustc -O3` inlining.
#[must_use]
pub fn should_splice(assess: &OffloadAssessment, wrap_all: bool) -> ProfitDecision {
    if wrap_all {
        return ProfitDecision {
            splice: true,
            reason: "wrap_all_override",
        };
    }
    if assess.tier == OffloadTier::Avx2OffloadRecommended {
        return ProfitDecision {
            splice: true,
            reason: "avx2_offload_recommended",
        };
    }
    ProfitDecision {
        splice: false,
        reason: assess.reason,
    }
}
