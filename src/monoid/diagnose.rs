//! Canonical signature quotient (`MonoidPlanSig`) and closed failure
//! diagnostics (`WhyNotMonoid`) shared across `opt` and `asm`.

use std::collections::BTreeSet;

use crate::ir::{BufAccess, Function, NodeId, Op};

use super::classify::{
    active_non_iv_mut_slots, extract_iv_and_bounds, locate_theta_site, scan_theta_body,
};
use super::helpers::{build_slice_args, certify_bounds_with_dbm, dag_references_node};
use super::types::{
    AlgebraFoldOp, MonoidEpilogueOp, MonoidFoldOp, MonoidPlanSig, MonoidSliceArg, MonoidVecKind,
    ThetaLoc, WhyNotMonoid,
};

/// Formats the canonical epilogue tag shared across `zero-opt`, `zero-asm`, and `zero-tv`.
#[must_use]
pub const fn epilogue_op_tag(epilogue: MonoidEpilogueOp) -> &'static str {
    const TAGS: [&str; 5] = [
        "Identity",
        "HighBitZeroBool",
        "Rfc1071Fold16",
        "FirstMatchIndexOrBound",
        "None",
    ];
    TAGS[epilogue as usize]
}

/// Formats the canonical kind tag shared across `zero-opt`, `zero-asm`, and `zero-tv`.
#[must_use]
pub fn monoid_kind_tag(kind: MonoidVecKind) -> String {
    let op_name = |op: MonoidFoldOp| -> &'static str {
        match op {
            MonoidFoldOp::BitOr => "BitOr",
            MonoidFoldOp::BitAnd => "BitAnd",
            MonoidFoldOp::BitXor => "BitXor",
            MonoidFoldOp::Add => "Add",
            MonoidFoldOp::Popcnt => "Popcnt",
        }
    };
    match kind {
        MonoidVecKind::AssocFold {
            op,
            elem_bits,
            acc_bits,
            high_bit_only,
        } => format!(
            "AssocFold({},e{},a{},hb={})",
            op_name(op),
            elem_bits,
            acc_bits,
            high_bit_only
        ),
        MonoidVecKind::BytePredScan { elem_bits } => format!("BytePredScan(e{elem_bits})"),
        MonoidVecKind::Lut16Map {
            in_elem_bits,
            out_elem_bits,
        } => format!("Lut16Map(in{in_elem_bits},out{out_elem_bits})"),
        MonoidVecKind::MaskedRingStride {
            op,
            elem_bits,
            acc_bits,
        } => format!(
            "MaskedRingStride({},e{},a{})",
            op_name(op),
            elem_bits,
            acc_bits
        ),
    }
}

/// Formats a canonical `AlgebraFoldOp` name.
#[must_use]
pub const fn algebra_fold_op_tag(op: AlgebraFoldOp) -> &'static str {
    match op {
        AlgebraFoldOp::Add => "Add",
        AlgebraFoldOp::Mul => "Mul",
        AlgebraFoldOp::BitOr => "BitOr",
        AlgebraFoldOp::BitAnd => "BitAnd",
        AlgebraFoldOp::BitXor => "BitXor",
        AlgebraFoldOp::Min => "Min",
        AlgebraFoldOp::Max => "Max",
        AlgebraFoldOp::Popcnt => "Popcnt",
    }
}

/// Builds a canonical `MonoidPlanSig` from components.
#[must_use]
pub fn build_plan_sig(
    kind_tag: String,
    epilogue_op: MonoidEpilogueOp,
    iv_stride: u8,
    slice_args: &[MonoidSliceArg],
    branchless_inner: bool,
) -> MonoidPlanSig {
    MonoidPlanSig {
        kind_tag,
        epilogue_tag: epilogue_op_tag(epilogue_op).to_owned(),
        iv_stride,
        slice_count: slice_args.len(),
        branchless_inner,
    }
}

/// Diagnoses the structural rejection reason for a `Function` without mutating it.
#[must_use]
pub fn diagnose_failure_reason(func: &Function) -> WhyNotMonoid {
    if func.validate().is_err() {
        return WhyNotMonoid::InvalidFunction;
    }
    let Some(loc) = locate_theta_site(func) else {
        return WhyNotMonoid::NoCountedTheta;
    };
    diagnose_theta_body_failure(func, &loc)
}

fn diagnose_theta_body_failure(func: &Function, loc: &ThetaLoc) -> WhyNotMonoid {
    let breg = &func.regions[loc.theta_body];
    let mut has_mem = false;
    let mut has_div_rem = false;
    let mut has_bad_mem_effect = false;
    let mut has_nested_loop_or_deep_gamma = false;

    for &nid in &breg.nodes {
        match &func.nodes[nid].op {
            Op::Load { .. } | Op::Store { .. } => has_mem = true,
            Op::Div(..) | Op::Rem(..) => has_div_rem = true,
            Op::HostEffect { .. } | Op::Alloc { .. } | Op::Free { .. } | Op::CheckGen { .. } => {
                has_bad_mem_effect = true;
            }
            Op::Theta { .. } => has_nested_loop_or_deep_gamma = true,
            Op::Gamma { branches, .. } => {
                if branches.len() != 2 {
                    has_nested_loop_or_deep_gamma = true;
                }
                for &br in branches {
                    for &bn in &func.regions[br].nodes {
                        match &func.nodes[bn].op {
                            Op::Div(..) | Op::Rem(..) => has_div_rem = true,
                            Op::Load { .. } | Op::Store { .. } => has_mem = true,
                            Op::Theta { .. } | Op::Gamma { .. } => {
                                has_nested_loop_or_deep_gamma = true;
                            }
                            Op::HostEffect { .. }
                            | Op::Alloc { .. }
                            | Op::Free { .. }
                            | Op::CheckGen { .. } => has_bad_mem_effect = true,
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if has_bad_mem_effect {
        return WhyNotMonoid::UnsupportedMemoryEffect;
    }
    if has_nested_loop_or_deep_gamma {
        return WhyNotMonoid::UnsupportedControlFlow;
    }
    if has_div_rem {
        return WhyNotMonoid::NonAssociativeOp;
    }
    if !has_mem {
        return WhyNotMonoid::NoCountedTheta;
    }

    let Some(inv) = scan_theta_body(func, loc.theta_body, &loc.theta_inputs) else {
        return check_aliasing_or_effect(func, loc);
    };
    let Some(iv) = extract_iv_and_bounds(func, loc) else {
        return WhyNotMonoid::NonCanonicalInductionVar;
    };

    let non_iv_mut_slots = active_non_iv_mut_slots(func, loc, &inv, &iv);

    if non_iv_mut_slots.len() > 1 {
        return WhyNotMonoid::MultiStateRecurrence;
    }
    if non_iv_mut_slots.len() == 1 {
        let acc_slot = non_iv_mut_slots[0];
        let tb_acc = breg.arguments[acc_slot];
        let next_acc = breg.results[acc_slot + 1];
        if expr_has_non_assoc_acc_use(func, next_acc, tb_acc) {
            return WhyNotMonoid::NonAssociativeOp;
        }
        if !inv.inner_gammas.is_empty() {
            return WhyNotMonoid::UnsupportedControlFlow;
        }
        if let Some(slices) = build_slice_args(func, &inv.loads, &inv.stores) {
            let bufs: Vec<u8> = slices.iter().map(|s| s.buf).collect();
            if !certify_bounds_with_dbm(func, None, iv.tb_i, &iv.bound_nodes, &bufs, iv.iv_stride) {
                return WhyNotMonoid::UnboundedOrUnsafeSlice;
            }
        }
        return WhyNotMonoid::NonAssociativeOp;
    }

    if let Some(slices) = build_slice_args(func, &inv.loads, &inv.stores) {
        let bufs: Vec<u8> = slices.iter().map(|s| s.buf).collect();
        if !certify_bounds_with_dbm(func, None, iv.tb_i, &iv.bound_nodes, &bufs, iv.iv_stride) {
            return WhyNotMonoid::UnboundedOrUnsafeSlice;
        }
    }
    WhyNotMonoid::UnsupportedControlFlow
}

fn check_aliasing_or_effect(func: &Function, loc: &ThetaLoc) -> WhyNotMonoid {
    let breg = &func.regions[loc.theta_body];
    let mut read_bufs = BTreeSet::new();
    let mut read_groups = BTreeSet::new();
    for &nid in &breg.nodes {
        if let Op::Load { buf, .. } = func.nodes[nid].op
            && let Some(decl) = func.bufs.get(usize::from(buf))
        {
            read_bufs.insert(buf);
            read_groups.insert(decl.alias_group);
        }
    }
    for &nid in &breg.nodes {
        if let Op::Store { buf, .. } = func.nodes[nid].op
            && let Some(decl) = func.bufs.get(usize::from(buf))
            && (matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_))
                || read_bufs.contains(&buf)
                || read_groups.contains(&decl.alias_group))
        {
            return WhyNotMonoid::UnsupportedAliasing;
        }
    }
    WhyNotMonoid::UnsupportedMemoryEffect
}

/// Returns `true` iff `root` contains a non-associative or float use of `tb_acc`.
#[must_use]
pub fn expr_has_non_assoc_acc_use(func: &Function, root: NodeId, tb_acc: NodeId) -> bool {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            continue;
        }
        let op = &func.nodes[nid].op;
        if func.nodes[nid].ty.is_float() {
            return true;
        }
        match op {
            Op::Sub(a, b)
            | Op::Div(a, b)
            | Op::Rem(a, b)
            | Op::Shl(a, b)
            | Op::Shr(a, b)
            | Op::Ushr(a, b) => {
                if *a == tb_acc
                    || *b == tb_acc
                    || dag_references_node(func, *a, tb_acc)
                    || dag_references_node(func, *b, tb_acc)
                {
                    return true;
                }
            }
            Op::Mul(a, b) => {
                if dag_references_node(func, *a, tb_acc) || dag_references_node(func, *b, tb_acc) {
                    if root != nid
                        || (dag_references_node(func, *a, tb_acc)
                            && dag_references_node(func, *b, tb_acc))
                    {
                        return true;
                    }
                }
            }
            Op::Fma(a, b, c) => {
                if dag_references_node(func, *a, tb_acc)
                    || dag_references_node(func, *b, tb_acc)
                    || dag_references_node(func, *c, tb_acc)
                {
                    return true;
                }
            }
            Op::Load { idx, .. } if dag_references_node(func, *idx, tb_acc) => return true,
            Op::Add(a, b) | Op::BitOr(a, b) | Op::BitAnd(a, b) | Op::BitXor(a, b) => {
                if dag_references_node(func, *a, tb_acc) && dag_references_node(func, *b, tb_acc) {
                    return true;
                }
            }
            _ => {}
        }
        ops.clear();
        op.operands(&mut ops);
        for &o in &ops {
            if o != tb_acc {
                stack.push(o);
            }
        }
    }
    false
}
