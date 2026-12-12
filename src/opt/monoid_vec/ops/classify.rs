//! Thin `zero::opt` adapter delegating 1D counted-`Theta` classification to
//! [`crate::monoid::classify_monoid_theta_raw`] with algebraic pre-normalization
//! and [`FunctionFixpoint`] DBM oracle backing.

use crate::ir::Function;
use crate::monoid::{BoundsOracle, classify_monoid_theta_raw};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::monoid_vec::types::{MonoidLoopPlan, plan_from_canon};

use super::normalize::normalize_monoid_theta_ir;

/// Classifies an RVSDG `Function` into a canonical `MonoidLoopPlan` in `O(V)` time
/// using pure structural IR inspection (zero kernel-name matching).
#[must_use]
pub fn classify_monoid_theta(func: &Function) -> Option<MonoidLoopPlan> {
    classify_with_norm(func, None, classify_monoid_theta_raw).map(plan_from_canon)
}

/// Classifies an RVSDG `Function` using an existing `FunctionFixpoint` to
/// strengthen `PackedDbm` upper-bound discharge.
#[must_use]
pub fn classify_monoid_theta_with_fixpoint(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Option<MonoidLoopPlan> {
    classify_with_norm(func, Some(fix), classify_monoid_theta_raw).map(plan_from_canon)
}

pub(super) fn classify_with_norm<T>(
    func: &Function,
    fix: Option<&FunctionFixpoint>,
    raw: fn(&Function, Option<&dyn BoundsOracle>) -> Option<T>,
) -> Option<T> {
    if func.validate().is_err() {
        return None;
    }
    let oracle: Option<&dyn BoundsOracle> = fix.map(|f| f as &dyn BoundsOracle);
    if let Some(plan) = raw(func, oracle) {
        return Some(plan);
    }
    let mut norm = func.clone();
    if normalize_monoid_theta_ir(&mut norm) > 0 {
        return raw(&norm, oracle);
    }
    None
}
