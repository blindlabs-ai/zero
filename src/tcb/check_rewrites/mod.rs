mod alias_slice;
mod conditions;
mod inline_check;
mod specs;

pub use alias_slice::verify_alias_slice_relax;
pub use inline_check::verify_pure_dag_inline_step;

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
    "4107f8aacbf0ca02b15c0e892bbb54df85ba8d5c6761140f747f46e0920924bf";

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

fn has_nonneg_cond(step: &RewriteStep) -> bool {
    step.side_conditions.iter().any(|sc| {
        matches!(sc, SideCondition::NonNeg(_))
            || matches!(sc, SideCondition::InRange { lo, .. } if *lo >= 0)
    })
}

fn has_in_range(step: &RewriteStep, lo_min: i128, hi_max: i128) -> bool {
    step.side_conditions.iter().any(|sc| {
        matches!(
            sc,
            SideCondition::InRange { lo, hi, .. } if *lo >= lo_min && *hi <= hi_max
        )
    })
}

fn is_pure_non_ctrl_op(op: &Op) -> bool {
    op.is_pure()
        && !matches!(
            op,
            Op::Gamma { .. }
                | Op::Theta { .. }
                | Op::BoundsCheck { .. }
                | Op::Div(..)
                | Op::Rem(..)
        )
}

fn check_div_rem_domain(
    before_op: &Op,
    state: &ReducedState,
    divisor: i64,
    lo_bound: i128,
    hi_bound: i128,
    node: NodeId,
    label: &str,
) -> Result<(NodeId, i128), DangerSignal> {
    let x_node = match *before_op {
        Op::Div(x, d_node) | Op::Rem(x, d_node) => {
            if state.domain(d_node).is_const() != Some(i128::from(divisor)) {
                return Err(fail_rewrite(node, format!("{label} divisor mismatch")));
            }
            x
        }
        _ => {
            return Err(fail_rewrite(
                node,
                format!("{label} before_node must be Div or Rem"),
            ));
        }
    };
    let dx = state.domain(x_node);
    if dx.is_empty() || dx.lo < lo_bound || dx.hi > hi_bound {
        return Err(fail_rewrite(
            node,
            format!(
                "{label} operand [{}, {}] outside [{lo_bound}, {hi_bound}]",
                dx.lo, dx.hi
            ),
        ));
    }
    Ok((x_node, dx.hi))
}

fn ensure(ok: bool, node: NodeId, detail: impl Into<String>) -> Result<(), DangerSignal> {
    if ok {
        Ok(())
    } else {
        Err(fail_rewrite(node, detail))
    }
}

fn find_barrett_valid(
    step: &RewriteStep,
    label: &str,
) -> Result<(i64, i64, i64, u8), DangerSignal> {
    step.side_conditions
        .iter()
        .find_map(|sc| match *sc {
            SideCondition::BarrettValid {
                divisor,
                max_x,
                mul_const,
                shift,
            } => Some((divisor, max_x, mul_const, shift)),
            _ => None,
        })
        .ok_or_else(|| {
            fail_rewrite(
                step.before_node,
                format!("{label} missing BarrettValid side condition"),
            )
        })
}

fn check_barrett_div_params(
    func: &Function,
    nid: NodeId,
    divisor: i64,
    mul_const: i64,
    shift: u8,
    want_signed: bool,
) -> Result<(), DangerSignal> {
    match func.nodes.get(nid).map(|n| &n.op) {
        Some(Op::BarrettDiv {
            divisor: ad,
            mul_const: am,
            shift: ash,
            signed,
            ..
        }) if *signed == want_signed && *ad == divisor && *am == mul_const && *ash == shift => {
            Ok(())
        }
        _ => Err(fail_rewrite(
            nid,
            "BarrettDiv node parameters disagree with BarrettValid",
        )),
    }
}

fn verify_step(
    input_ir: &RvsdgModule,
    in_func: &Function,
    opt_func: &Function,
    state: &ReducedState,
    step: &RewriteStep,
) -> Result<(), DangerSignal> {
    let (b, a) = (step.before_node, step.after_node);
    ensure(b < in_func.nodes.len(), b, "before_node out of range")?;
    ensure(a < opt_func.nodes.len(), a, "after_node out of range")?;
    let before = &in_func.nodes[b];
    let after = &opt_func.nodes[a];
    let allow_flattened_region = (matches!(
        step.axiom,
        AxiomId::PureGammaToSelect | AxiomId::SelectBoolIdentity | AxiomId::ConstTripThetaUnroll
    ) && step.region != in_func.root_region
        && after.region == opt_func.root_region)
        || step.axiom == AxiomId::PureDagInline;
    if before.region != step.region || (after.region != step.region && !allow_flattened_region) {
        return Err(fail_rewrite(
            b,
            format!("rewrite region mismatch for step {b}"),
        ));
    }

    for sc in &step.side_conditions {
        check_side_condition(in_func, state, step.region, b, sc)?;
    }

    let _spec = axiom_lean_spec(step.axiom);
    match step.axiom {
        AxiomId::BarrettUnsigned => {
            if !before.ty.is_int() {
                return Err(fail_rewrite(
                    b,
                    format!("BarrettUnsigned requires integer type, got {:?}", before.ty),
                ));
            }
            let (divisor, max_x, mul_const, shift) = find_barrett_valid(step, "BarrettUnsigned")?;
            let (x_node, dx_hi) = check_div_rem_domain(
                &before.op,
                state,
                divisor,
                0,
                i128::from(max_x).min(i128::from(i64::MAX)),
                b,
                "BarrettUnsigned",
            )?;
            if before.ty.bits() < 64 && dx_hi > before.ty.natural_domain().hi {
                return Err(fail_rewrite(
                    b,
                    format!(
                        "BarrettUnsigned operand hi={dx_hi} exceeds {:?} max {}",
                        before.ty,
                        before.ty.natural_domain().hi
                    ),
                ));
            }
            if before.ty == ElemTy::U64
                && let Some(xn) = in_func.nodes.get(x_node)
            {
                let wrapped_neg = match xn.op {
                    Op::Cast { val, .. } => !state.domain(val).is_nonneg(),
                    Op::Div(x, _) | Op::Rem(x, _) => !state.domain(x).is_nonneg(),
                    _ => false,
                };
                ensure(
                    !wrapped_neg,
                    b,
                    "BarrettUnsigned U64 operand may wrap negative source value",
                )?;
            }
            if matches!(after.op, Op::BarrettDiv { .. }) {
                check_barrett_div_params(opt_func, a, divisor, mul_const, shift, false)?;
            }
        }
        AxiomId::BarrettSigned => {
            if !before.ty.is_signed() || !after.ty.is_signed() {
                return Err(fail_rewrite(
                    b,
                    format!(
                        "BarrettSigned requires signed integer types, got {:?} -> {:?}",
                        before.ty, after.ty
                    ),
                ));
            }
            let (divisor, max_x, mul_const, shift) = find_barrett_valid(step, "BarrettSigned")?;
            if max_x < 0 {
                return Err(fail_rewrite(
                    b,
                    format!("BarrettSigned max_x={max_x} must be non-negative"),
                ));
            }
            let neg_max_x = max_x.checked_neg().ok_or_else(|| {
                fail_rewrite(b, format!("BarrettSigned max_x={max_x} overflows negation"))
            })?;
            check_barrett_math(divisor, max_x, mul_const, shift).map_err(|e| fail_rewrite(b, e))?;
            check_div_rem_domain(
                &before.op,
                state,
                divisor,
                i128::from(neg_max_x),
                i128::from(max_x).min(i128::from(i64::MAX)),
                b,
                "BarrettSigned",
            )?;
            match (&before.op, &after.op) {
                (Op::Div(..), _) | (Op::Rem(..), Op::BarrettDiv { .. }) => {
                    check_barrett_div_params(opt_func, a, divisor, mul_const, shift, true)?;
                }
                (Op::Rem(..), Op::Sub(_, rhs)) => {
                    let mul_node = opt_func
                        .nodes
                        .get(*rhs)
                        .ok_or_else(|| fail_rewrite(a, "BarrettSigned Rem Sub rhs missing"))?;
                    let Op::Mul(u, v) = mul_node.op else {
                        return Err(fail_rewrite(a, "BarrettSigned Rem Sub rhs must be Op::Mul"));
                    };
                    if check_barrett_div_params(opt_func, u, divisor, mul_const, shift, true)
                        .is_err()
                        && check_barrett_div_params(opt_func, v, divisor, mul_const, shift, true)
                            .is_err()
                    {
                        return Err(fail_rewrite(
                            a,
                            "BarrettSigned Rem Sub missing signed BarrettDiv",
                        ));
                    }
                }
                (Op::Rem(..), _) => {
                    return Err(fail_rewrite(
                        a,
                        "BarrettSigned Rem after_node must be Sub or BarrettDiv",
                    ));
                }
                _ => {}
            }
        }
        AxiomId::MersenneRem => {
            let (k, max_x) = step
                .side_conditions
                .iter()
                .find_map(|s| match *s {
                    SideCondition::MersenneValid { k, max_x } => Some((k, max_x)),
                    _ => None,
                })
                .ok_or_else(|| {
                    fail_rewrite(b, "MersenneRem missing MersenneValid side condition")
                })?;
            let max_allowed = if before.ty == ElemTy::U64 && k >= 33 {
                i128::from(u64::MAX)
            } else {
                i128::from(i64::MAX)
            };
            check_div_rem_domain(
                &before.op,
                state,
                ((1u64 << u32::from(k)) - 1) as i64,
                0,
                max_x.min(max_allowed),
                b,
                "MersenneRem",
            )?;
            if let Op::MersenneRem { k: ak, .. } = after.op {
                ensure(
                    ak == k,
                    a,
                    "MersenneRem node k disagrees with MersenneValid",
                )?;
            }
        }
        AxiomId::VpackusdwSafe
        | AxiomId::VpackuswbSafe
        | AxiomId::DivPow2
        | AxiomId::RemPow2
        | AxiomId::DeadBranch
        | AxiomId::SelectConst
        | AxiomId::BoundsElim
        | AxiomId::DbmOobDischarge
        | AxiomId::StoreForward
        | AxiomId::ZigzagEncode
        | AxiomId::PaethAbsDiff => {
            let has_sc = |pred: fn(&SideCondition) -> bool| step.side_conditions.iter().any(pred);
            let ok = match step.axiom {
                AxiomId::VpackusdwSafe => has_in_range(step, 0, 65_535),
                AxiomId::VpackuswbSafe | AxiomId::PaethAbsDiff => has_in_range(step, 0, 255),
                AxiomId::ZigzagEncode => has_in_range(step, -128, 127),
                AxiomId::DivPow2 | AxiomId::RemPow2 => has_nonneg_cond(step),
                AxiomId::DeadBranch | AxiomId::SelectConst => {
                    has_sc(|sc| matches!(sc, SideCondition::BranchPredConst { .. }))
                }
                AxiomId::BoundsElim | AxiomId::DbmOobDischarge => {
                    has_nonneg_cond(step)
                        && has_sc(
                            |sc| matches!(sc, SideCondition::DbmDiffLe { bound, .. } if *bound <= -1),
                        )
                }
                AxiomId::StoreForward => {
                    has_sc(|sc| matches!(sc, SideCondition::NoInterveningStore { .. }))
                }
                _ => unreachable!(),
            };
            if !ok {
                return Err(fail_rewrite(
                    b,
                    format!("{:?} missing required side condition", step.axiom),
                ));
            }
        }
        AxiomId::AddZero
        | AxiomId::SubZero
        | AxiomId::SubSelf
        | AxiomId::MulOne
        | AxiomId::MulZero
        | AxiomId::MulPow2
        | AxiomId::ShiftZero
        | AxiomId::ShiftCoalesce
        | AxiomId::XorSelf => {
            let ok = match step.axiom {
                AxiomId::AddZero => matches!(before.op, Op::Add(..)),
                AxiomId::SubZero | AxiomId::SubSelf => matches!(before.op, Op::Sub(..)),
                AxiomId::MulOne | AxiomId::MulZero | AxiomId::MulPow2 => {
                    matches!(before.op, Op::Mul(..))
                }
                AxiomId::ShiftZero | AxiomId::ShiftCoalesce => {
                    matches!(before.op, Op::Shl(..) | Op::Shr(..) | Op::Ushr(..))
                }
                AxiomId::XorSelf => matches!(before.op, Op::BitXor(..)),
                _ => unreachable!(),
            };
            if !ok {
                return Err(fail_rewrite(b, format!("{:?} op mismatch", step.axiom)));
            }
        }
        AxiomId::MulSmallConstShiftAdd => {
            let Op::Mul(lhs, rhs) = before.op else {
                return Err(fail_rewrite(
                    b,
                    "MulSmallConstShiftAdd requires Op::Mul before_node",
                ));
            };
            ensure(
                before.ty == after.ty,
                a,
                "MulSmallConstShiftAdd type mismatch",
            )?;
            let c_lhs = resolve_const_int(in_func, state, lhs);
            let c_rhs = resolve_const_int(in_func, state, rhs);
            let Some(c) = [c_rhs, c_lhs]
                .into_iter()
                .flatten()
                .find(|c| matches!(c, 3 | 5 | 7 | 9))
            else {
                return Err(fail_rewrite(
                    b,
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
                (matches!(amt_node.op, Op::ConstInt(k) if amt_node.ty.cast_i128(i128::from(k)) == expected_sh))
                    .then_some(base)
            };
            let ok = match after.op {
                Op::Add(u, v) if is_add => shl_base(u) == Some(v) || shl_base(v) == Some(u),
                Op::Sub(u, v) if !is_add => shl_base(u) == Some(v),
                _ => false,
            };
            if !ok {
                return Err(fail_rewrite(
                    a,
                    format!(
                        "MulSmallConstShiftAdd factor {c} requires (x << {expected_sh}) {} x",
                        if is_add { "+" } else { "-" }
                    ),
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
                return Err(fail_rewrite(b, "PureGammaToSelect requires Op::Gamma"));
            };
            ensure(
                branches.len() == 2 && !output_tys.is_empty(),
                b,
                "PureGammaToSelect requires two-branch non-empty Gamma",
            )?;
            let pred_node = in_func
                .nodes
                .get(*pred)
                .ok_or_else(|| fail_rewrite(b, "Gamma predicate out of range"))?;
            ensure(
                pred_node.ty == ElemTy::Bool || state.domain(*pred).is_nonneg(),
                b,
                "PureGammaToSelect requires Bool or non-negative predicate",
            )?;
            for &br in branches {
                check_pure_region(in_func, br, b, 0)?;
            }
            for (out_idx, _) in output_tys
                .iter()
                .enumerate()
                .filter(|(_, ty)| ty.is_mem_token())
            {
                for &br in branches {
                    let &res_id = in_func.regions[br].results.get(out_idx).ok_or_else(|| {
                        fail_rewrite(b, "PureGammaToSelect branch missing MemToken result")
                    })?;
                    let unwrapped = unwrap_gamma_passthrough(in_func, res_id);
                    let res_ok = match in_func.nodes.get(unwrapped).map(|n| &n.op) {
                        Some(Op::RegionArg { region, .. }) => *region == br,
                        Some(Op::MemInit) => true,
                        _ => false,
                    };
                    ensure(
                        res_ok,
                        b,
                        "PureGammaToSelect MemToken result is not pure pass-through",
                    )?;
                }
            }
            ensure(
                is_pure_non_ctrl_op(&after.op),
                a,
                "PureGammaToSelect after_node must be pure non-control-flow op",
            )?;
        }
        AxiomId::SelectBoolIdentity => {
            let Op::Select { cond, t_val, f_val } = before.op else {
                return Err(fail_rewrite(b, "SelectBoolIdentity requires Op::Select"));
            };
            ensure(
                in_func.nodes.get(cond).is_some(),
                b,
                "Select cond out of range",
            )?;
            ensure(
                is_bool_expr(in_func, state, cond),
                b,
                "SelectBoolIdentity requires Bool/{0,1} condition",
            )?;
            let t_const = resolve_const_int(in_func, state, t_val);
            let f_const = resolve_const_int(in_func, state, f_val);
            let negated = match (t_const, f_const) {
                (Some(1), Some(0)) => false,
                (Some(0), Some(1)) => true,
                _ => {
                    return Err(fail_rewrite(
                        b,
                        format!(
                            "SelectBoolIdentity requires (1, 0) or (0, 1) branches, got ({t_const:?}, {f_const:?})"
                        ),
                    ));
                }
            };
            ensure(
                is_pure_non_ctrl_op(&after.op)
                    && !(negated && matches!(after.op, Op::RegionArg { .. })),
                a,
                "SelectBoolIdentity after_node must be pure",
            )?;
            if let (Some(bk), Some(ak)) =
                (unwrap_cmp_kind(in_func, cond), unwrap_cmp_kind(opt_func, a))
            {
                let expected = if negated { bk.negate() } else { bk };
                if ak != expected {
                    return Err(fail_rewrite(
                        a,
                        format!(
                            "SelectBoolIdentity CmpKind mismatch: got {ak:?}, expected {expected:?}"
                        ),
                    ));
                }
            }
        }
        AxiomId::ConstTripThetaUnroll => {
            let trip_count = step
                .side_conditions
                .iter()
                .find_map(|sc| match *sc {
                    SideCondition::ConstTripCount { trip_count } => Some(trip_count),
                    _ => None,
                })
                .ok_or_else(|| {
                    fail_rewrite(
                        b,
                        "ConstTripThetaUnroll requires ConstTripCount side condition",
                    )
                })?;
            if !matches!(trip_count, 4 | 8 | 16 | 32) {
                return Err(fail_rewrite(
                    b,
                    format!("ConstTripThetaUnroll trip_count {trip_count} not in {{4, 8, 16, 32}}"),
                ));
            }
            let Op::Theta { inputs, body, .. } = &before.op else {
                return Err(fail_rewrite(b, "ConstTripThetaUnroll requires Op::Theta"));
            };
            let body_reg = in_func
                .regions
                .get(*body)
                .ok_or_else(|| fail_rewrite(b, "Theta body region missing"))?;
            ensure(
                body_reg.results.len() == 1 + body_reg.arguments.len()
                    && inputs.len() == body_reg.arguments.len(),
                b,
                "ConstTripThetaUnroll Theta arity mismatch",
            )?;
            let cont_pred = body_reg.results[0];
            let back_results = &body_reg.results[1..];
            let Op::Cmp(cmp_kind, next_iv, limit_node) = in_func
                .nodes
                .get(cont_pred)
                .ok_or_else(|| fail_rewrite(b, "Theta cont_pred missing"))?
                .op
            else {
                return Err(fail_rewrite(
                    b,
                    "ConstTripThetaUnroll exit condition must be Op::Cmp",
                ));
            };
            if !matches!(cmp_kind, CmpKind::Lt | CmpKind::Ult) {
                return Err(fail_rewrite(
                    b,
                    format!("ConstTripThetaUnroll exit must be Lt/Ult, got {cmp_kind:?}"),
                ));
            }
            let limit_val = resolve_theta_const(in_func, state, *body, inputs, limit_node);
            if limit_val != Some(i128::from(trip_count)) {
                return Err(fail_rewrite(
                    b,
                    format!(
                        "ConstTripThetaUnroll exit bound {limit_val:?} != ConstTripCount {trip_count}"
                    ),
                ));
            }
            let Op::Add(lhs, rhs) = in_func
                .nodes
                .get(next_iv)
                .ok_or_else(|| fail_rewrite(b, "Theta next_iv missing"))?
                .op
            else {
                return Err(fail_rewrite(
                    b,
                    "ConstTripThetaUnroll step must be Op::Add(iv, 1)",
                ));
            };
            let is_arg_plus_one = |a_n: NodeId, b_n: NodeId| -> Option<usize> {
                match in_func
                    .nodes
                    .get(unwrap_gamma_passthrough(in_func, a_n))
                    .map(|n| &n.op)
                {
                    Some(Op::RegionArg { region, index })
                        if *region == *body
                            && resolve_theta_const(in_func, state, *body, inputs, b_n)
                                == Some(1) =>
                    {
                        Some(*index)
                    }
                    _ => None,
                }
            };
            let iv_slot = is_arg_plus_one(lhs, rhs)
                .or_else(|| is_arg_plus_one(rhs, lhs))
                .ok_or_else(|| {
                    fail_rewrite(
                        b,
                        "ConstTripThetaUnroll step must increment induction arg by +1",
                    )
                })?;
            ensure(
                back_results
                    .get(iv_slot)
                    .is_some_and(|&r| unwrap_gamma_passthrough(in_func, r) == next_iv),
                b,
                "ConstTripThetaUnroll back-edge does not carry next_iv",
            )?;
            ensure(
                resolve_const_int(in_func, state, inputs[iv_slot]) == Some(0),
                b,
                "ConstTripThetaUnroll requires constant init 0",
            )?;

            let mut theta_stores = BTreeMap::new();
            collect_theta_body_stores(in_func, *body, b, &mut theta_stores, 0)?;
            ensure(
                !matches!(after.op, Op::Theta { .. }),
                a,
                "ConstTripThetaUnroll after_node cannot remain Op::Theta",
            )?;
            let after_reg = opt_func
                .regions
                .get(after.region)
                .ok_or_else(|| fail_rewrite(a, "after region missing"))?;
            for (buf, per_iter) in theta_stores {
                let actual = after_reg
                    .nodes
                    .iter()
                    .filter(|&&nid| {
                        matches!(
                            opt_func.nodes.get(nid).map(|n| &n.op),
                            Some(Op::Store { buf: bf, .. }) if *bf == buf
                        )
                    })
                    .count();
                let expected = per_iter * usize::from(trip_count);
                if actual < expected {
                    return Err(fail_rewrite(
                        a,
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
            ) => ensure(
                tag_a == tag_b && args_a.len() == args_b.len() && before.ty == after.ty,
                a,
                "HostEffectBarrier altered HostEffect tag, arity, or return type",
            )?,
            _ => ensure(
                before.op.is_pure() && after.op.is_pure(),
                b,
                "HostEffectBarrier forbids reordering or dropping impure ops across HostEffect",
            )?,
        },
        AxiomId::StripMineLoop => {
            let vec_lanes = step
                .side_conditions
                .iter()
                .find_map(|sc| match *sc {
                    SideCondition::StripMineFactor { vec_lanes, .. } => Some(vec_lanes),
                    _ => None,
                })
                .ok_or_else(|| {
                    fail_rewrite(b, "StripMineLoop requires StripMineFactor side condition")
                })?;
            let Op::Theta { body, .. } = &before.op else {
                return Err(fail_rewrite(
                    b,
                    "StripMineLoop requires Op::Theta before_node",
                ));
            };
            let body_reg = in_func
                .regions
                .get(*body)
                .ok_or_else(|| fail_rewrite(b, "StripMineLoop body missing"))?;
            ensure(
                !body_reg.nodes.iter().any(|&nid| {
                    matches!(
                        in_func.nodes.get(nid).map(|n| &n.op),
                        Some(Op::HostEffect { .. })
                    )
                }),
                b,
                "StripMineLoop cannot strip-mine a Theta body containing HostEffect",
            )?;
            if !matches!(after.op, Op::Theta { .. } | Op::Project { .. }) {
                return Err(fail_rewrite(
                    a,
                    format!(
                        "StripMineLoop (vec_lanes={vec_lanes}) after_node must be Op::Theta or Op::Project"
                    ),
                ));
            }
        }
        AxiomId::ColdPathSpill => {
            ensure(
                step.side_conditions
                    .iter()
                    .any(|sc| matches!(sc, SideCondition::DisjointStackSlot { .. })),
                b,
                "ColdPathSpill requires DisjointStackSlot side condition",
            )?;
            ensure(
                !matches!(
                    opt_func.regions.get(after.region).map(|r| &r.kind),
                    Some(crate::ir::RegionKind::ThetaBody { .. })
                ),
                a,
                "ColdPathSpill cannot place stack spill inside ThetaBody",
            )?;
        }
        AxiomId::IsleBasisRule => ensure(
            before.ty == after.ty
                && before.op.is_pure() == after.op.is_pure()
                && !matches!(before.op, Op::HostEffect { .. })
                && !matches!(after.op, Op::HostEffect { .. }),
            a,
            "IsleBasisRule must preserve type, purity, and cannot alter HostEffect",
        )?,
        AxiomId::DisjointSliceCommute => {
            verify_alias_slice_relax(in_func, opt_func, step)?;
        }
        AxiomId::PureDagInline => {
            verify_pure_dag_inline_step(input_ir, in_func, opt_func, step)?;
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
        verify_step(input_ir, in_func, opt_func, state, step)?;
    }

    Ok(trace.steps.len())
}
