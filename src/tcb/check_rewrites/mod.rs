mod conditions;
mod specs;

use std::collections::BTreeMap;

pub use crate::ir::util::sha256_hex;
use crate::ir::{
    AxiomId, CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, ReducedState, RegionId,
    RewriteStep, RewriteTrace, RvsdgModule, SafetyWitness, SideCondition,
};
pub use specs::axiom_lean_spec;

use crate::tcb::check_safety::eval_region_state;
use conditions::{
    check_barrett_math, check_pure_region, check_side_condition, collect_theta_body_stores,
    is_bool_expr, resolve_const_int, resolve_theta_const, unwrap_cmp_kind,
    unwrap_gamma_passthrough,
};

/// Exact SHA-256 hex digest of `lean/ZeroAxioms.lean`
/// verified by Lean 4.36.0 + `lean4checker`.
pub const ZERO_AXIOMS_SHA256: &str =
    "a5b7a84f6df6c36870bf18e653566092962fd94ad6515008521a7e1f0d0420b8";

/// Verifies that `ZeroAxioms.lean` bytes match the locked SHA-256 digest.
pub fn verify_zero_axioms_digest(lean_bytes: &[u8]) -> Result<(), DangerSignal> {
    let got = sha256_hex(lean_bytes);
    if got != ZERO_AXIOMS_SHA256 {
        return Err(DangerSignal::MalformedBinary {
            detail: format!(
                "ZeroAxioms.lean SHA-256 mismatch: got {got}, expected {ZERO_AXIOMS_SHA256}"
            ),
        });
    }
    Ok(())
}

pub(self) fn fail_rewrite(node: NodeId, detail: impl Into<String>) -> DangerSignal {
    DangerSignal::TcbRefinementFailure {
        node,
        detail: detail.into(),
    }
}

fn verify_step(
    in_func: &Function,
    opt_func: &Function,
    state: &ReducedState,
    step: &RewriteStep,
) -> Result<(), DangerSignal> {
    if step.before_node >= in_func.nodes.len() {
        return Err(fail_rewrite(step.before_node, "before_node out of range"));
    }
    if step.after_node >= opt_func.nodes.len() {
        return Err(fail_rewrite(step.after_node, "after_node out of range"));
    }
    let before = &in_func.nodes[step.before_node];
    let after = &opt_func.nodes[step.after_node];
    let allow_flattened_region = matches!(
        step.axiom,
        AxiomId::PureGammaToSelect | AxiomId::SelectBoolIdentity | AxiomId::ConstTripThetaUnroll
    ) && step.region != in_func.root_region
        && after.region == opt_func.root_region;
    if before.region != step.region || (after.region != step.region && !allow_flattened_region) {
        return Err(fail_rewrite(
            step.before_node,
            format!("rewrite region mismatch for step {}", step.before_node),
        ));
    }

    for sc in &step.side_conditions {
        check_side_condition(in_func, state, step.region, step.before_node, sc)?;
    }

    let _spec = axiom_lean_spec(step.axiom);
    match step.axiom {
        AxiomId::BarrettUnsigned => {
            if !before.ty.is_int() {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("BarrettUnsigned requires integer type, got {:?}", before.ty),
                ));
            }
            let Some(SideCondition::BarrettValid {
                divisor,
                max_x,
                mul_const,
                shift,
            }) = step
                .side_conditions
                .iter()
                .find(|s| matches!(s, SideCondition::BarrettValid { .. }))
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "BarrettUnsigned missing BarrettValid side condition",
                ));
            };
            let x_node = match before.op {
                Op::Div(x, d_node) | Op::Rem(x, d_node) => {
                    if state.domain(d_node).is_const() != Some(i128::from(*divisor)) {
                        return Err(fail_rewrite(
                            step.before_node,
                            "BarrettUnsigned divisor mismatch",
                        ));
                    }
                    x
                }
                _ => {
                    return Err(fail_rewrite(
                        step.before_node,
                        "BarrettUnsigned before_node must be Div or Rem",
                    ));
                }
            };
            let dx = state.domain(x_node);
            if !dx.is_nonneg()
                || dx.lo < 0
                || dx.hi > i128::from(i64::MAX)
                || dx.hi > i128::from(*max_x)
            {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "BarrettUnsigned operand domain [{}, {}] exceeds [0, {max_x}]",
                        dx.lo, dx.hi
                    ),
                ));
            }
            if before.ty.bits() < 64 && dx.hi > before.ty.natural_domain().hi {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "BarrettUnsigned operand hi={} exceeds {:?} max {}",
                        dx.hi,
                        before.ty,
                        before.ty.natural_domain().hi
                    ),
                ));
            }
            if before.ty == ElemTy::U64 {
                if let Some(xn) = in_func.nodes.get(x_node) {
                    let wrapped_neg = match xn.op {
                        Op::Cast { val, .. } => !state.domain(val).is_nonneg(),
                        Op::Div(a, _) | Op::Rem(a, _) => !state.domain(a).is_nonneg(),
                        _ => false,
                    };
                    if wrapped_neg {
                        return Err(fail_rewrite(
                            step.before_node,
                            "BarrettUnsigned U64 operand may wrap negative source value",
                        ));
                    }
                }
            }
            if let Op::BarrettDiv {
                divisor: ad,
                mul_const: am,
                shift: ash,
                signed,
                ..
            } = after.op
            {
                if signed || ad != *divisor || am != *mul_const || ash != *shift {
                    return Err(fail_rewrite(
                        step.after_node,
                        "BarrettDiv node parameters disagree with BarrettValid",
                    ));
                }
            }
        }
        AxiomId::BarrettSigned => {
            if !before.ty.is_signed() || !after.ty.is_signed() {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "BarrettSigned requires signed integer types, got {:?} -> {:?}",
                        before.ty, after.ty
                    ),
                ));
            }
            let Some(SideCondition::BarrettValid {
                divisor,
                max_x,
                mul_const,
                shift,
            }) = step
                .side_conditions
                .iter()
                .find(|s| matches!(s, SideCondition::BarrettValid { .. }))
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "BarrettSigned missing BarrettValid side condition",
                ));
            };
            if *max_x < 0 {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("BarrettSigned max_x={max_x} must be non-negative"),
                ));
            }
            let Some(neg_max_x) = max_x.checked_neg() else {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("BarrettSigned max_x={max_x} overflows negation"),
                ));
            };
            check_barrett_math(*divisor, *max_x, *mul_const, *shift)
                .map_err(|e| fail_rewrite(step.before_node, e))?;
            let x_node = match before.op {
                Op::Div(x, d_node) | Op::Rem(x, d_node) => {
                    if state.domain(d_node).is_const() != Some(i128::from(*divisor)) {
                        return Err(fail_rewrite(
                            step.before_node,
                            "BarrettSigned divisor mismatch",
                        ));
                    }
                    x
                }
                _ => {
                    return Err(fail_rewrite(
                        step.before_node,
                        "BarrettSigned before_node must be Div or Rem",
                    ));
                }
            };
            let dx = state.domain(x_node);
            if dx.is_empty()
                || dx.lo < i128::from(neg_max_x)
                || dx.hi > i128::from(i64::MAX)
                || dx.hi > i128::from(*max_x)
            {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "BarrettSigned operand [{}, {}] outside [{neg_max_x}, {max_x}]",
                        dx.lo, dx.hi
                    ),
                ));
            }
            let check_signed_bdiv = |nid: NodeId| -> Result<(), DangerSignal> {
                match opt_func.nodes.get(nid).map(|n| &n.op) {
                    Some(Op::BarrettDiv {
                        divisor: ad,
                        mul_const: am,
                        shift: ash,
                        signed,
                        ..
                    }) if *signed && *ad == *divisor && *am == *mul_const && *ash == *shift => {
                        Ok(())
                    }
                    _ => Err(fail_rewrite(
                        nid,
                        "BarrettDiv node parameters disagree with BarrettValid",
                    )),
                }
            };
            match (&before.op, &after.op) {
                (Op::Div(..), _) => check_signed_bdiv(step.after_node)?,
                (Op::Rem(..), Op::BarrettDiv { .. }) => check_signed_bdiv(step.after_node)?,
                (Op::Rem(..), Op::Sub(_, rhs)) => {
                    let Some(mul_node) = opt_func.nodes.get(*rhs) else {
                        return Err(fail_rewrite(
                            step.after_node,
                            "BarrettSigned Rem Sub rhs missing",
                        ));
                    };
                    let Op::Mul(a, b) = mul_node.op else {
                        return Err(fail_rewrite(
                            step.after_node,
                            "BarrettSigned Rem Sub rhs must be Op::Mul",
                        ));
                    };
                    if check_signed_bdiv(a).is_err() && check_signed_bdiv(b).is_err() {
                        return Err(fail_rewrite(
                            step.after_node,
                            "BarrettSigned Rem Sub missing signed BarrettDiv",
                        ));
                    }
                }
                (Op::Rem(..), _) => {
                    return Err(fail_rewrite(
                        step.after_node,
                        "BarrettSigned Rem after_node must be Sub or BarrettDiv",
                    ));
                }
                _ => {}
            }
        }
        AxiomId::MersenneRem => {
            let Some(SideCondition::MersenneValid { k, max_x }) = step
                .side_conditions
                .iter()
                .find(|s| matches!(s, SideCondition::MersenneValid { .. }))
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "MersenneRem missing MersenneValid side condition",
                ));
            };
            let m_const = i128::from((1u64 << u32::from(*k)) - 1);
            let x_node = match before.op {
                Op::Rem(x, d_node) | Op::Div(x, d_node) => {
                    if state.domain(d_node).is_const() != Some(m_const) {
                        return Err(fail_rewrite(
                            step.before_node,
                            "MersenneRem divisor mismatch",
                        ));
                    }
                    x
                }
                _ => {
                    return Err(fail_rewrite(
                        step.before_node,
                        "MersenneRem before_node must be Rem or Div",
                    ));
                }
            };
            let dx = state.domain(x_node);
            let max_allowed = if before.ty == ElemTy::U64 && *k >= 33 {
                i128::from(u64::MAX)
            } else {
                i128::from(i64::MAX)
            };
            if dx.is_empty() || dx.lo < 0 || dx.hi > *max_x || dx.hi > max_allowed {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "MersenneRem operand [{}, {}] outside [0, {max_x}]",
                        dx.lo, dx.hi
                    ),
                ));
            }
            if let Op::MersenneRem { k: ak, .. } = after.op {
                if ak != *k {
                    return Err(fail_rewrite(
                        step.after_node,
                        "MersenneRem node k disagrees with MersenneValid",
                    ));
                }
            }
        }
        AxiomId::VpackusdwSafe | AxiomId::VpackuswbSafe => {
            let max_bound = if step.axiom == AxiomId::VpackusdwSafe {
                65_535
            } else {
                255
            };
            let has_in_range = step.side_conditions.iter().any(|sc| {
                matches!(
                    sc,
                    SideCondition::InRange { lo, hi, .. } if *lo >= 0 && *hi <= max_bound
                )
            });
            if !has_in_range {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("{:?} requires InRange within [0, {max_bound}]", step.axiom),
                ));
            }
        }
        AxiomId::DivPow2 | AxiomId::RemPow2 => {
            let has_nonneg = step.side_conditions.iter().any(|sc| {
                matches!(sc, SideCondition::NonNeg(_))
                    || matches!(sc, SideCondition::InRange { lo, .. } if *lo >= 0)
            });
            if !has_nonneg {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("{:?} requires NonNeg side condition", step.axiom),
                ));
            }
        }
        AxiomId::DeadBranch | AxiomId::SelectConst => {
            let has_pred = step
                .side_conditions
                .iter()
                .any(|sc| matches!(sc, SideCondition::BranchPredConst { .. }));
            if !has_pred {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("{:?} requires BranchPredConst side condition", step.axiom),
                ));
            }
        }
        AxiomId::BoundsElim | AxiomId::DbmOobDischarge => {
            let has_dbm = step
                .side_conditions
                .iter()
                .any(|sc| matches!(sc, SideCondition::DbmDiffLe { bound, .. } if *bound <= -1));
            let has_nonneg = step.side_conditions.iter().any(|sc| {
                matches!(sc, SideCondition::NonNeg(_))
                    || matches!(sc, SideCondition::InRange { lo, .. } if *lo >= 0)
            });
            if !has_dbm || !has_nonneg {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "{:?} requires NonNeg and DbmDiffLe(<= -1) side conditions",
                        step.axiom
                    ),
                ));
            }
        }
        AxiomId::StoreForward => {
            let has_mem = step
                .side_conditions
                .iter()
                .any(|sc| matches!(sc, SideCondition::NoInterveningStore { .. }));
            if !has_mem {
                return Err(fail_rewrite(
                    step.before_node,
                    "StoreForward requires NoInterveningStore side condition",
                ));
            }
        }
        AxiomId::ZigzagEncode => {
            let has_range = step.side_conditions.iter().any(|sc| {
                matches!(
                    sc,
                    SideCondition::InRange { lo, hi, .. } if *lo >= -128 && *hi <= 127
                )
            });
            if !has_range {
                return Err(fail_rewrite(
                    step.before_node,
                    "ZigzagEncode requires InRange within [-128, 127]",
                ));
            }
        }
        AxiomId::PaethAbsDiff => {
            let has_u8 = step.side_conditions.iter().any(|sc| {
                matches!(
                    sc,
                    SideCondition::InRange { lo, hi, .. } if *lo >= 0 && *hi <= 255
                )
            });
            if !has_u8 {
                return Err(fail_rewrite(
                    step.before_node,
                    "PaethAbsDiff requires InRange within [0, 255]",
                ));
            }
        }
        AxiomId::AddZero => {
            if !matches!(before.op, Op::Add(..)) {
                return Err(fail_rewrite(step.before_node, "AddZero requires Op::Add"));
            }
        }
        AxiomId::SubZero | AxiomId::SubSelf => {
            if !matches!(before.op, Op::Sub(..)) {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("{:?} requires Op::Sub", step.axiom),
                ));
            }
        }
        AxiomId::MulOne | AxiomId::MulZero | AxiomId::MulPow2 => {
            if !matches!(before.op, Op::Mul(..)) {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("{:?} requires Op::Mul", step.axiom),
                ));
            }
        }
        AxiomId::MulSmallConstShiftAdd => {
            let Op::Mul(lhs, rhs) = before.op else {
                return Err(fail_rewrite(
                    step.before_node,
                    "MulSmallConstShiftAdd requires Op::Mul before_node",
                ));
            };
            if before.ty != after.ty {
                return Err(fail_rewrite(
                    step.after_node,
                    "MulSmallConstShiftAdd type mismatch",
                ));
            }
            let c_lhs = resolve_const_int(in_func, state, lhs);
            let c_rhs = resolve_const_int(in_func, state, rhs);
            let small_c = [c_rhs, c_lhs]
                .into_iter()
                .flatten()
                .find(|c| matches!(c, 3 | 5 | 7 | 9));
            let Some(c) = small_c else {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "MulSmallConstShiftAdd requires factor in {{3, 5, 7, 9}}, got ({c_lhs:?}, {c_rhs:?})"
                    ),
                ));
            };
            let (expected_sh, is_add) = match c {
                3 => (1i128, true),
                5 => (2i128, true),
                7 => (3i128, false),
                9 => (3i128, true),
                _ => unreachable!(),
            };
            let shl_base = |nid: NodeId| -> Option<NodeId> {
                let Op::Shl(base, amt) = opt_func.nodes.get(nid)?.op else {
                    return None;
                };
                let amt_node = opt_func.nodes.get(amt)?;
                if let Op::ConstInt(k) = amt_node.op
                    && amt_node.ty.cast_i128(i128::from(k)) == expected_sh
                {
                    Some(base)
                } else {
                    None
                }
            };
            let ok = match after.op {
                Op::Add(u, v) if is_add => shl_base(u) == Some(v) || shl_base(v) == Some(u),
                Op::Sub(u, v) if !is_add => shl_base(u) == Some(v),
                _ => false,
            };
            if !ok {
                return Err(fail_rewrite(
                    step.after_node,
                    format!(
                        "MulSmallConstShiftAdd factor {c} requires (x << {expected_sh}) {} x",
                        if is_add { "+" } else { "-" }
                    ),
                ));
            }
        }
        AxiomId::ShiftZero | AxiomId::ShiftCoalesce => {
            if !matches!(before.op, Op::Shl(..) | Op::Shr(..) | Op::Ushr(..)) {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("{:?} requires shift op", step.axiom),
                ));
            }
        }
        AxiomId::XorSelf => {
            if !matches!(before.op, Op::BitXor(..)) {
                return Err(fail_rewrite(
                    step.before_node,
                    "XorSelf requires Op::BitXor",
                ));
            }
        }
        AxiomId::PureGammaToSelect => {
            let Op::Gamma {
                pred,
                branches,
                output_tys,
                ..
            } = &before.op
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "PureGammaToSelect requires Op::Gamma",
                ));
            };
            if branches.len() != 2 || output_tys.is_empty() {
                return Err(fail_rewrite(
                    step.before_node,
                    "PureGammaToSelect requires two-branch non-empty Gamma",
                ));
            }
            let pred_node = in_func
                .nodes
                .get(*pred)
                .ok_or_else(|| fail_rewrite(step.before_node, "Gamma predicate out of range"))?;
            if pred_node.ty != ElemTy::Bool && !state.domain(*pred).is_nonneg() {
                return Err(fail_rewrite(
                    step.before_node,
                    "PureGammaToSelect requires Bool or non-negative predicate",
                ));
            }
            for &br in branches {
                check_pure_region(in_func, br, step.before_node, 0)?;
            }
            for (out_idx, ty) in output_tys.iter().enumerate() {
                if ty.is_mem_token() {
                    for &br in branches {
                        let br_reg = &in_func.regions[br];
                        let Some(&res_id) = br_reg.results.get(out_idx) else {
                            return Err(fail_rewrite(
                                step.before_node,
                                "PureGammaToSelect branch missing MemToken result",
                            ));
                        };
                        let unwrapped_res = unwrap_gamma_passthrough(in_func, res_id);
                        let res_ok = matches!(
                            in_func.nodes.get(unwrapped_res).map(|n| &n.op),
                            Some(Op::RegionArg { region, .. }) if *region == br
                        ) || matches!(
                            in_func.nodes.get(unwrapped_res).map(|n| &n.op),
                            Some(Op::MemInit)
                        );
                        if !res_ok {
                            return Err(fail_rewrite(
                                step.before_node,
                                "PureGammaToSelect MemToken result is not pure pass-through",
                            ));
                        }
                    }
                }
            }
            if matches!(
                after.op,
                Op::Gamma { .. }
                    | Op::Theta { .. }
                    | Op::BoundsCheck { .. }
                    | Op::Div(..)
                    | Op::Rem(..)
            ) || !after.op.is_pure()
            {
                return Err(fail_rewrite(
                    step.after_node,
                    "PureGammaToSelect after_node must be pure non-control-flow op",
                ));
            }
        }
        AxiomId::SelectBoolIdentity => {
            let Op::Select { cond, t_val, f_val } = before.op else {
                return Err(fail_rewrite(
                    step.before_node,
                    "SelectBoolIdentity requires Op::Select",
                ));
            };
            if in_func.nodes.get(cond).is_none() {
                return Err(fail_rewrite(step.before_node, "Select cond out of range"));
            }
            if !is_bool_expr(in_func, state, cond) {
                return Err(fail_rewrite(
                    step.before_node,
                    "SelectBoolIdentity requires Bool/{0,1} condition",
                ));
            }
            let t_const = resolve_const_int(in_func, state, t_val);
            let f_const = resolve_const_int(in_func, state, f_val);
            let negated = match (t_const, f_const) {
                (Some(1), Some(0)) => false,
                (Some(0), Some(1)) => true,
                _ => {
                    return Err(fail_rewrite(
                        step.before_node,
                        format!(
                            "SelectBoolIdentity requires (1, 0) or (0, 1) branches, got ({t_const:?}, {f_const:?})"
                        ),
                    ));
                }
            };
            if !after.op.is_pure()
                || matches!(
                    after.op,
                    Op::Gamma { .. }
                        | Op::Theta { .. }
                        | Op::BoundsCheck { .. }
                        | Op::Div(..)
                        | Op::Rem(..)
                )
                || (negated && matches!(after.op, Op::RegionArg { .. }))
            {
                return Err(fail_rewrite(
                    step.after_node,
                    "SelectBoolIdentity after_node must be pure",
                ));
            }
            if let (Some(bk), Some(ak)) = (
                unwrap_cmp_kind(in_func, cond),
                unwrap_cmp_kind(opt_func, step.after_node),
            ) {
                let expected = if negated { bk.negate() } else { bk };
                if ak != expected {
                    return Err(fail_rewrite(
                        step.after_node,
                        format!(
                            "SelectBoolIdentity CmpKind mismatch: got {ak:?}, expected {expected:?}"
                        ),
                    ));
                }
            }
        }
        AxiomId::ConstTripThetaUnroll => {
            let Some(SideCondition::ConstTripCount { trip_count }) = step
                .side_conditions
                .iter()
                .find(|sc| matches!(sc, SideCondition::ConstTripCount { .. }))
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll requires ConstTripCount side condition",
                ));
            };
            if !matches!(*trip_count, 4 | 8 | 16 | 32) {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("ConstTripThetaUnroll trip_count {trip_count} not in {{4, 8, 16, 32}}"),
                ));
            }
            let Op::Theta { inputs, body, .. } = &before.op else {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll requires Op::Theta",
                ));
            };
            let body_reg = in_func
                .regions
                .get(*body)
                .ok_or_else(|| fail_rewrite(step.before_node, "Theta body region missing"))?;
            if body_reg.results.len() != 1 + body_reg.arguments.len()
                || inputs.len() != body_reg.arguments.len()
            {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll Theta arity mismatch",
                ));
            }
            let cont_pred = body_reg.results[0];
            let back_results = &body_reg.results[1..];
            let Op::Cmp(cmp_kind, next_iv, limit_node) = in_func
                .nodes
                .get(cont_pred)
                .ok_or_else(|| fail_rewrite(step.before_node, "Theta cont_pred missing"))?
                .op
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll exit condition must be Op::Cmp",
                ));
            };
            if !matches!(cmp_kind, CmpKind::Lt | CmpKind::Ult) {
                return Err(fail_rewrite(
                    step.before_node,
                    format!("ConstTripThetaUnroll exit must be Lt/Ult, got {cmp_kind:?}"),
                ));
            }
            let limit_val = resolve_theta_const(in_func, state, *body, inputs, limit_node);
            if limit_val != Some(i128::from(*trip_count)) {
                return Err(fail_rewrite(
                    step.before_node,
                    format!(
                        "ConstTripThetaUnroll exit bound {limit_val:?} != ConstTripCount {trip_count}"
                    ),
                ));
            }
            let Op::Add(lhs, rhs) = in_func
                .nodes
                .get(next_iv)
                .ok_or_else(|| fail_rewrite(step.before_node, "Theta next_iv missing"))?
                .op
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll step must be Op::Add(iv, 1)",
                ));
            };
            let lhs_unwrapped = unwrap_gamma_passthrough(in_func, lhs);
            let rhs_unwrapped = unwrap_gamma_passthrough(in_func, rhs);
            let iv_slot = match (
                in_func.nodes.get(lhs_unwrapped).map(|n| &n.op),
                in_func.nodes.get(rhs_unwrapped).map(|n| &n.op),
            ) {
                (Some(Op::RegionArg { region, index }), _)
                    if *region == *body
                        && resolve_theta_const(in_func, state, *body, inputs, rhs) == Some(1) =>
                {
                    *index
                }
                (_, Some(Op::RegionArg { region, index }))
                    if *region == *body
                        && resolve_theta_const(in_func, state, *body, inputs, lhs) == Some(1) =>
                {
                    *index
                }
                _ => {
                    return Err(fail_rewrite(
                        step.before_node,
                        "ConstTripThetaUnroll step must increment induction arg by +1",
                    ));
                }
            };
            if back_results
                .get(iv_slot)
                .is_none_or(|&r| unwrap_gamma_passthrough(in_func, r) != next_iv)
            {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll back-edge does not carry next_iv",
                ));
            }
            if resolve_const_int(in_func, state, inputs[iv_slot]) != Some(0) {
                return Err(fail_rewrite(
                    step.before_node,
                    "ConstTripThetaUnroll requires constant init 0",
                ));
            }

            let mut theta_stores = BTreeMap::new();
            collect_theta_body_stores(in_func, *body, step.before_node, &mut theta_stores, 0)?;
            if matches!(after.op, Op::Theta { .. }) {
                return Err(fail_rewrite(
                    step.after_node,
                    "ConstTripThetaUnroll after_node cannot remain Op::Theta",
                ));
            }
            let after_reg = opt_func
                .regions
                .get(after.region)
                .ok_or_else(|| fail_rewrite(step.after_node, "after region missing"))?;
            for (buf, per_iter) in theta_stores {
                let actual = after_reg
                    .nodes
                    .iter()
                    .filter(|&&nid| {
                        matches!(
                            opt_func.nodes.get(nid).map(|n| &n.op),
                            Some(Op::Store { buf: b, .. }) if *b == buf
                        )
                    })
                    .count();
                let expected = per_iter * usize::from(*trip_count);
                if actual < expected {
                    return Err(fail_rewrite(
                        step.after_node,
                        format!(
                            "ConstTripThetaUnroll buffer {buf} has {actual} unrolled stores < expected {expected}"
                        ),
                    ));
                }
            }
        }
        AxiomId::HostEffectBarrier => match (&before.op, &after.op) {
            (
                Op::HostEffect {
                    op_tag: tag_a,
                    args: args_a,
                    ..
                },
                Op::HostEffect {
                    op_tag: tag_b,
                    args: args_b,
                    ..
                },
            ) => {
                if tag_a != tag_b || args_a.len() != args_b.len() || before.ty != after.ty {
                    return Err(fail_rewrite(
                        step.after_node,
                        "HostEffectBarrier altered HostEffect tag, arity, or return type",
                    ));
                }
            }
            _ => {
                if !before.op.is_pure() || !after.op.is_pure() {
                    return Err(fail_rewrite(
                        step.before_node,
                        "HostEffectBarrier forbids reordering or dropping impure ops across HostEffect",
                    ));
                }
            }
        },
        AxiomId::StripMineLoop => {
            let Some(SideCondition::StripMineFactor { vec_lanes, .. }) = step
                .side_conditions
                .iter()
                .find(|sc| matches!(sc, SideCondition::StripMineFactor { .. }))
            else {
                return Err(fail_rewrite(
                    step.before_node,
                    "StripMineLoop requires StripMineFactor side condition",
                ));
            };
            let Op::Theta { body, .. } = &before.op else {
                return Err(fail_rewrite(
                    step.before_node,
                    "StripMineLoop requires Op::Theta before_node",
                ));
            };
            let body_reg = in_func
                .regions
                .get(*body)
                .ok_or_else(|| fail_rewrite(step.before_node, "StripMineLoop body missing"))?;
            if body_reg.nodes.iter().any(|&nid| {
                matches!(
                    in_func.nodes.get(nid).map(|n| &n.op),
                    Some(Op::HostEffect { .. })
                )
            }) {
                return Err(fail_rewrite(
                    step.before_node,
                    "StripMineLoop cannot strip-mine a Theta body containing HostEffect",
                ));
            }
            if !matches!(after.op, Op::Theta { .. } | Op::Project { .. }) {
                return Err(fail_rewrite(
                    step.after_node,
                    format!(
                        "StripMineLoop (vec_lanes={vec_lanes}) after_node must be Op::Theta or Op::Project"
                    ),
                ));
            }
        }
        AxiomId::ColdPathSpill => {
            if !step
                .side_conditions
                .iter()
                .any(|sc| matches!(sc, SideCondition::DisjointStackSlot { .. }))
            {
                return Err(fail_rewrite(
                    step.before_node,
                    "ColdPathSpill requires DisjointStackSlot side condition",
                ));
            }
            if matches!(
                opt_func.regions.get(after.region).map(|r| &r.kind),
                Some(crate::ir::RegionKind::ThetaBody { .. })
            ) {
                return Err(fail_rewrite(
                    step.after_node,
                    "ColdPathSpill cannot place stack spill inside ThetaBody",
                ));
            }
        }
        AxiomId::IsleBasisRule => {
            if before.ty != after.ty
                || before.op.is_pure() != after.op.is_pure()
                || matches!(before.op, Op::HostEffect { .. })
                || matches!(after.op, Op::HostEffect { .. })
            {
                return Err(fail_rewrite(
                    step.after_node,
                    "IsleBasisRule must preserve type, purity, and cannot alter HostEffect",
                ));
            }
        }
        AxiomId::CrtMeet
        | AxiomId::ShiftMask
        | AxiomId::ShiftMaskAlign
        | AxiomId::MaskRedundant
        | AxiomId::CseIdentical
        | AxiomId::FmaFuse
        | AxiomId::DbmTriangle => {}
    }
    Ok(())
}

/// Verifies every rewrite step in `trace` against `safety` and Lean-4-backed axioms.
pub fn check_rewrites(
    input_ir: &RvsdgModule,
    opt_ir: &RvsdgModule,
    safety: &SafetyWitness,
    trace: &RewriteTrace,
) -> Result<usize, DangerSignal> {
    input_ir.validate()?;
    opt_ir.validate()?;

    let in_func = input_ir
        .functions
        .iter()
        .find(|f| f.name == safety.function_name)
        .ok_or_else(|| fail_rewrite(0, "input function missing for RewriteTrace"))?;
    let opt_func = opt_ir
        .functions
        .iter()
        .find(|f| f.name == safety.function_name)
        .ok_or_else(|| fail_rewrite(0, "optimized function missing for RewriteTrace"))?;

    let mut region_states: BTreeMap<RegionId, ReducedState> = BTreeMap::new();
    for step in &trace.steps {
        if !region_states.contains_key(&step.region) {
            let st = eval_region_state(in_func, step.region, &safety.regions)?;
            region_states.insert(step.region, st);
        }
        let state = &region_states[&step.region];
        verify_step(in_func, opt_func, state, step)?;
    }

    Ok(trace.steps.len())
}
