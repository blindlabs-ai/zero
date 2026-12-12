//! Canonical signature quotient (`MonoidPlanSig`) and closed failure
//! diagnostics (`WhyNotMonoid`) delegating to [`crate::monoid`].

use crate::ir::Function;
use crate::monoid::{algebra_fold_op_tag, build_plan_sig, diagnose_failure_reason};
pub use crate::monoid::{epilogue_op_tag, monoid_kind_tag};
use crate::opt::monoid_vec::types::{
    MonoidLoopPlan, MonoidPlanSig, VecAlgebraKind, VecAlgebraPlan, WhyNotMonoid,
};

use super::classify::classify_monoid_theta;
use super::normalize::normalized_valid_fn;

fn format_multi_op_tag(kind: &VecAlgebraKind) -> Option<String> {
    match kind {
        VecAlgebraKind::TwoAccFold {
            op1,
            op2,
            elem_bits,
            acc1_bits,
            acc2_bits,
            coupled_adler,
        } => Some(format!(
            "TwoAccFold({},{},e{elem_bits},a{acc1_bits},b{acc2_bits},adler={coupled_adler})",
            algebra_fold_op_tag(*op1),
            algebra_fold_op_tag(*op2)
        )),
        VecAlgebraKind::PrefixScan {
            op,
            elem_bits,
            acc_bits,
            inclusive,
        } => Some(format!(
            "PrefixScan({},e{elem_bits},a{acc_bits},inc={inclusive})",
            algebra_fold_op_tag(*op)
        )),
        _ => None,
    }
}

/// Formats the canonical kind tag shared with `zero-asm` and `zero-tv` for an
/// extended `VecAlgebraKind`.
#[must_use]
pub fn vec_algebra_kind_tag(kind: &VecAlgebraKind) -> String {
    if let Some(tag) = format_multi_op_tag(kind) {
        return tag;
    }
    match kind {
        VecAlgebraKind::LegacyMonoid(k) => monoid_kind_tag(*k),
        VecAlgebraKind::FusedMapFold {
            op,
            elem_bits,
            acc_bits,
            map_ops,
        } => format!(
            "FusedMapFold({},e{elem_bits},a{acc_bits},m{map_ops})",
            algebra_fold_op_tag(*op)
        ),
        VecAlgebraKind::PopcountBitmap {
            elem_bits,
            acc_bits,
            slice_count,
        } => format!("PopcountBitmap(e{elem_bits},a{acc_bits},s{slice_count})"),
        VecAlgebraKind::ArgMax {
            elem_bits,
            idx_bits,
            is_min,
            signed,
        } => format!("ArgMax(e{elem_bits},i{idx_bits},min={is_min},s={signed})"),
        VecAlgebraKind::PrefixScan { .. } | VecAlgebraKind::TwoAccFold { .. } => unreachable!(),
    }
}

/// Projects a certified `MonoidLoopPlan` onto its canonical cross-crate quotient
/// signature `MonoidPlanSig`.
#[must_use]
pub fn monoid_plan_signature(plan: &MonoidLoopPlan) -> MonoidPlanSig {
    build_plan_sig(
        monoid_kind_tag(plan.kind),
        plan.epilogue_op,
        plan.iv_stride,
        &plan.slice_args,
        plan.branchless_inner,
    )
}

/// Projects a certified compositional `VecAlgebraPlan` onto its canonical
/// cross-crate quotient signature `MonoidPlanSig`.
#[must_use]
pub fn vec_algebra_plan_signature(plan: &VecAlgebraPlan) -> MonoidPlanSig {
    if let Some(ref legacy) = plan.legacy_plan {
        return monoid_plan_signature(legacy);
    }
    build_plan_sig(
        vec_algebra_kind_tag(&plan.kind),
        plan.epilogue_op,
        plan.iv_stride,
        &plan.slice_args,
        plan.branchless_inner,
    )
}

/// Returns `true` iff `func` classifies as an eligible 4-drawer monoid loop.
#[must_use]
pub fn is_monoid_eligible(func: &Function) -> bool {
    classify_monoid_theta(func).is_some()
}

/// Diagnoses monoid eligibility after canonical pre-normalization, returning
/// either the canonical `MonoidPlanSig` or a precise `WhyNotMonoid` reason.
pub fn diagnose_monoid_eligibility(func: &Function) -> Result<MonoidPlanSig, WhyNotMonoid> {
    let norm = normalized_valid_fn(func)?;
    if let Some(plan) = classify_monoid_theta(&norm) {
        return Ok(monoid_plan_signature(&plan));
    }
    Err(diagnose_failure_reason(&norm))
}
