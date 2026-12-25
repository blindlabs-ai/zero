// Copyright 2026 BlindLabs
//! Proof-carrying dispatch helpers for per-function `OptHint` contracts.
//!
//! - `OptHint::None`: runs full reduced-product safety verification and
//!   chordal register allocation while skipping ALL rewrite passes
//!   (`trace.steps.is_empty()`).
//! - `OptHint::Size`: disables speculative hot-path splitting, loop unrolling,
//!   and strip-mining while retaining algebraic simplification and proofs.
//! - `OptHint::Speed` / `OptHint::Default`: runs the full optimization pipeline.

#![forbid(unsafe_code)]

use crate::ir::{ArchProfile, DangerSignal, Function, RewriteTrace};

use super::aegraph::OptimizedFunction;
use super::fixpoint::{self, FunctionFixpoint};
use super::{VerifiedOptResult, allocate_or_rescue_base_map, rebase_local_dbm_hints};

/// Verifies `func` and allocates registers without applying ANY optimization rewrites.
pub(crate) fn optimize_none_direct(
    func: &Function,
    profile: ArchProfile,
    pre_fix: Option<FunctionFixpoint>,
) -> Result<VerifiedOptResult, DangerSignal> {
    let mut pre_fixpoint = match pre_fix {
        Some(pf) => pf,
        None => fixpoint::analyze_function(func)?,
    };
    rebase_local_dbm_hints(func, &mut pre_fixpoint.witness);
    let mut opt_func = func.clone();
    let (reg_map, rescued) = allocate_or_rescue_base_map(&mut opt_func, profile)?;
    let post_fixpoint = if rescued {
        fixpoint::analyze_function_prevalidated(&opt_func)?
    } else {
        pre_fixpoint.clone()
    };
    let trace = RewriteTrace::default();
    let witness = post_fixpoint.witness.clone();
    Ok(VerifiedOptResult {
        pre_fixpoint,
        optimized: OptimizedFunction {
            func: opt_func,
            trace: trace.clone(),
        },
        post_fixpoint,
        reg_map,
        witness,
        trace,
    })
}
