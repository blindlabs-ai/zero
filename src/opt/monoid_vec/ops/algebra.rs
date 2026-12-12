//! Thin `zero::opt` adapter delegating compositional `VecAlgebra` classification
//! to [`crate::monoid::classify_vec_algebra_raw`] after algebraic normalization.

use crate::ir::Function;
use crate::monoid::{
    CanonVecAlgebraKind, CanonVecAlgebraPlan, classify_monoid_theta_raw, classify_vec_algebra_raw,
};
use crate::opt::monoid_vec::types::{
    MonoidLoopPlan, VecAlgebraKind, VecAlgebraPlan, WhyNotMonoid, plan_from_canon,
};

use super::normalize::normalized_valid_fn;

fn lift_monoid_plan(plan: MonoidLoopPlan, keep_legacy: bool) -> VecAlgebraPlan {
    let acc_slots = plan.acc_slot.into_iter().collect();
    VecAlgebraPlan {
        kind: VecAlgebraKind::LegacyMonoid(plan.kind),
        theta_node: plan.theta_node,
        theta_body: plan.theta_body,
        outer_gamma: plan.outer_gamma,
        iv_slot: plan.iv_slot,
        iv_stride: plan.iv_stride,
        slice_args: plan.slice_args.clone(),
        acc_slots,
        branchless_inner: plan.branchless_inner,
        dbm_bound_certified: plan.dbm_bound_certified,
        epilogue_op: plan.epilogue_op,
        legacy_plan: keep_legacy.then_some(plan),
    }
}

fn vec_algebra_from_canon(plan: CanonVecAlgebraPlan) -> VecAlgebraPlan {
    let kind = match plan.kind {
        CanonVecAlgebraKind::BytePredScan(mono) => {
            return lift_monoid_plan(plan_from_canon(mono), false);
        }
        CanonVecAlgebraKind::FusedMapFold {
            op,
            elem_ty,
            acc_ty,
            map_ops,
            ..
        } => VecAlgebraKind::FusedMapFold {
            op,
            elem_bits: elem_ty.bits(),
            acc_bits: acc_ty.bits(),
            map_ops,
        },
        CanonVecAlgebraKind::PopcountBitmap {
            elem_ty,
            acc_ty,
            slice_count,
            ..
        } => VecAlgebraKind::PopcountBitmap {
            elem_bits: elem_ty.bits(),
            acc_bits: acc_ty.bits(),
            slice_count,
        },
        CanonVecAlgebraKind::ArgMax {
            elem_ty,
            idx_ty,
            is_min,
            signed,
            ..
        } => VecAlgebraKind::ArgMax {
            elem_bits: elem_ty.bits(),
            idx_bits: idx_ty.bits(),
            is_min,
            signed,
        },
        CanonVecAlgebraKind::PrefixScan {
            op,
            elem_ty,
            acc_ty,
            inclusive,
            ..
        } => VecAlgebraKind::PrefixScan {
            op,
            elem_bits: elem_ty.bits(),
            acc_bits: acc_ty.bits(),
            inclusive,
        },
        CanonVecAlgebraKind::TwoAccFold {
            op1,
            op2,
            elem_ty,
            acc1_ty,
            acc2_ty,
            adler,
            ..
        } => VecAlgebraKind::TwoAccFold {
            op1,
            op2,
            elem_bits: elem_ty.bits(),
            acc1_bits: acc1_ty.bits(),
            acc2_bits: acc2_ty.bits(),
            coupled_adler: adler.is_some(),
        },
    };
    VecAlgebraPlan {
        kind,
        theta_node: plan.loc.theta_node,
        theta_body: plan.loc.theta_body,
        outer_gamma: plan.loc.outer_gamma,
        iv_slot: plan.iv.iv_slot,
        iv_stride: plan.iv.iv_stride,
        slice_args: plan.slice_args,
        acc_slots: plan.acc_slots,
        branchless_inner: true,
        dbm_bound_certified: true,
        epilogue_op: plan.epilogue_op,
        legacy_plan: None,
    }
}

/// Classifies `func` into a compositional `VecAlgebraPlan`, lifting any matching
/// 4-drawer `MonoidLoopPlan` (`legacy_plan: Some(..)`) or classifying unseen
/// algebraic combinators (`ArgMax`, `PrefixScan`, `TwoAccFold`, `PopcountBitmap`,
/// `FusedMapFold`).
pub fn classify_vec_algebra(func: &Function) -> Result<VecAlgebraPlan, WhyNotMonoid> {
    let norm = normalized_valid_fn(func)?;

    if let Some(plan) = classify_monoid_theta_raw(&norm, None) {
        return Ok(lift_monoid_plan(plan_from_canon(plan), true));
    }

    classify_vec_algebra_raw(&norm, None, true).map(vec_algebra_from_canon)
}
