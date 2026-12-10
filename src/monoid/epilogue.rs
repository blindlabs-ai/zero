//! Post-loop epilogue recognition for `AssocFold` monoid plans
//! (`HighBitZeroBool` and `Rfc1071Fold16`).

use std::collections::BTreeSet;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op};

use super::const_eval::{const_i64, unwrap_cast_only};
use super::types::{MonoidEpilogueOp, MonoidFoldOp, ThetaLoc};

/// Resolves the root-region output projection corresponding to `acc_slot` across
/// any outer guard `Gamma` chain.
pub fn find_root_acc_node(func: &Function, loc: &ThetaLoc, acc_slot: usize) -> Option<NodeId> {
    let mut cur_owner = loc.theta_node;
    let mut cur_index = acc_slot;
    for &(gamma_id, cont_br) in loc.outer_gamma_chain.iter().rev() {
        let proj = func.nodes.iter().find(|n| {
            matches!(
                n.op,
                Op::Project { owner, index } if owner == cur_owner && index == cur_index
            )
        })?;
        let Op::Gamma { branches, .. } = &func.nodes[gamma_id].op else {
            return None;
        };
        let cont_reg = *branches.get(cont_br)?;
        let out_idx = func.regions[cont_reg].results.iter().position(|&r| {
            r == proj.id
                || (func.nodes[r].ty == func.nodes[proj.id].ty
                    && unwrap_cast_only(func, r) == proj.id)
        })?;
        cur_owner = gamma_id;
        cur_index = out_idx;
    }
    func.nodes
        .iter()
        .find(|n| {
            matches!(
                n.op,
                Op::Project { owner, index } if owner == cur_owner && index == cur_index
            )
        })
        .map(|n| n.id)
}

/// Detects whether a fold accumulator undergoes `HighBitZeroBool`, `Rfc1071Fold16`,
/// or `Identity` epilogue in the root region.
pub fn detect_fold_epilogue(
    func: &Function,
    loc: &ThetaLoc,
    acc_slot: usize,
    fold_op: MonoidFoldOp,
    elem_ty: ElemTy,
) -> Option<(bool, MonoidEpilogueOp)> {
    let acc_out = find_root_acc_node(func, loc, acc_slot)?;
    let acc_bits = func
        .regions
        .get(loc.theta_body)
        .and_then(|r| r.arguments.get(acc_slot))
        .map_or_else(
            || func.nodes[acc_out].ty.bits(),
            |&nid| func.nodes[nid].ty.bits(),
        );
    let root = &func.regions[func.root_region];

    if fold_op == MonoidFoldOp::BitOr && elem_ty == ElemTy::U8 {
        for &ret_id in &root.results {
            if is_high_bit_zero_bool(func, ret_id, acc_out) {
                return Some((true, MonoidEpilogueOp::HighBitZeroBool));
            }
        }
    }

    if fold_op == MonoidFoldOp::Add && elem_ty == ElemTy::U16 {
        for &ret_id in &root.results {
            if is_rfc1071_epilogue(func, ret_id, acc_out) {
                return (acc_bits <= 32).then_some((false, MonoidEpilogueOp::Rfc1071Fold16));
            }
        }
    }

    Some((false, MonoidEpilogueOp::Identity))
}

fn extract_high_bit_expr(func: &Function, expr: NodeId, acc_out: NodeId) -> Option<bool> {
    let e = unwrap_cast_only(func, expr);
    match func.nodes[e].op {
        Op::BitAnd(x, y)
            if (unwrap_cast_only(func, x) == acc_out && const_i64(func, y) == Some(0x80))
                || (unwrap_cast_only(func, y) == acc_out && const_i64(func, x) == Some(0x80)) =>
        {
            Some(false)
        }
        Op::Ushr(x, s) | Op::Shr(x, s)
            if unwrap_cast_only(func, x) == acc_out && const_i64(func, s) == Some(7) =>
        {
            Some(true)
        }
        _ => None,
    }
}

fn is_high_bit_zero_bool(func: &Function, nid: NodeId, acc_out: NodeId) -> bool {
    check_high_bit_pred(func, nid, acc_out, true, 0)
}

fn check_high_bit_pred(
    func: &Function,
    nid: NodeId,
    acc_out: NodeId,
    want_zero: bool,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let core = unwrap_cast_only(func, nid);
    match func.nodes[core].op {
        Op::Select { cond, t_val, f_val } => match (const_i64(func, t_val), const_i64(func, f_val))
        {
            (Some(1), Some(0)) => check_high_bit_pred(func, cond, acc_out, want_zero, depth + 1),
            (Some(0), Some(1)) => check_high_bit_pred(func, cond, acc_out, !want_zero, depth + 1),
            _ => false,
        },
        Op::Project { owner, index } => {
            let Op::Gamma { pred, branches, .. } = &func.nodes[owner].op else {
                return false;
            };
            if branches.len() != 2 {
                return false;
            }
            let Some(&r0) = func.regions[branches[0]].results.get(index) else {
                return false;
            };
            let Some(&r1) = func.regions[branches[1]].results.get(index) else {
                return false;
            };
            match (const_i64(func, r1), const_i64(func, r0)) {
                (Some(1), Some(0)) => {
                    check_high_bit_pred(func, *pred, acc_out, want_zero, depth + 1)
                }
                (Some(0), Some(1)) => {
                    check_high_bit_pred(func, *pred, acc_out, !want_zero, depth + 1)
                }
                _ => false,
            }
        }
        Op::Cmp(ck, a, b) if want_zero => {
            let (lhs, rhs) = (unwrap_cast_only(func, a), unwrap_cast_only(func, b));
            match ck {
                CmpKind::Eq => {
                    (const_i64(func, rhs) == Some(0)
                        && extract_high_bit_expr(func, lhs, acc_out).is_some())
                        || (const_i64(func, lhs) == Some(0)
                            && extract_high_bit_expr(func, rhs, acc_out).is_some())
                }
                CmpKind::Ult => lhs == acc_out && const_i64(func, rhs) == Some(0x80),
                CmpKind::Ugt => rhs == acc_out && const_i64(func, lhs) == Some(0x80),
                CmpKind::Ule => lhs == acc_out && const_i64(func, rhs) == Some(0x7F),
                CmpKind::Uge => rhs == acc_out && const_i64(func, lhs) == Some(0x7F),
                CmpKind::Ne => {
                    let chk = |expr: NodeId, z: NodeId| {
                        const_i64(func, z) == Some(0)
                            && matches!(
                                func.nodes[unwrap_cast_only(func, expr)].op,
                                Op::BitXor(x, y)
                                    if const_i64(func, y) == Some(1)
                                        && extract_high_bit_expr(func, x, acc_out) == Some(true)
                            )
                    };
                    chk(lhs, rhs) || chk(rhs, lhs)
                }
                _ => false,
            }
        }
        Op::Cmp(ck, a, b) => {
            let (lhs, rhs) = (unwrap_cast_only(func, a), unwrap_cast_only(func, b));
            match ck {
                CmpKind::Ne => {
                    (const_i64(func, rhs) == Some(0)
                        && extract_high_bit_expr(func, lhs, acc_out).is_some())
                        || (const_i64(func, lhs) == Some(0)
                            && extract_high_bit_expr(func, rhs, acc_out).is_some())
                }
                CmpKind::Eq => {
                    let chk = |expr: NodeId, c: NodeId| match extract_high_bit_expr(
                        func, expr, acc_out,
                    ) {
                        Some(false) => const_i64(func, c) == Some(0x80),
                        Some(true) => const_i64(func, c) == Some(1),
                        None => false,
                    };
                    chk(lhs, rhs) || chk(rhs, lhs)
                }
                CmpKind::Uge => lhs == acc_out && const_i64(func, rhs) == Some(0x80),
                CmpKind::Ule => rhs == acc_out && const_i64(func, lhs) == Some(0x80),
                CmpKind::Ugt => lhs == acc_out && const_i64(func, rhs) == Some(0x7F),
                CmpKind::Ult => rhs == acc_out && const_i64(func, lhs) == Some(0x7F),
                _ => false,
            }
        }
        _ => false,
    }
}

fn is_rfc1071_epilogue(func: &Function, nid: NodeId, acc_out: NodeId) -> bool {
    let mut stack = vec![nid];
    let mut visited = BTreeSet::new();
    let mut saw_acc = false;
    let mut saw_sh16 = false;
    let mut saw_not = false;

    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if cur == acc_out {
            saw_acc = true;
            continue;
        }
        match func.nodes[cur].op {
            Op::Cast { val, .. } => stack.push(val),
            Op::BitNot(x) => {
                saw_not = true;
                stack.push(x);
            }
            Op::Ushr(x, s) | Op::Shr(x, s) => {
                if const_i64(func, s) == Some(16) {
                    saw_sh16 = true;
                }
                stack.push(x);
            }
            Op::BitAnd(x, m) => {
                stack.push(x);
                if const_i64(func, m).is_none() {
                    stack.push(m);
                }
            }
            Op::Add(a, b) => {
                stack.push(a);
                stack.push(b);
            }
            Op::BitXor(a, b) => {
                if const_i64(func, a).is_some_and(|c| c == 0xFFFF || c == -1)
                    || const_i64(func, b).is_some_and(|c| c == 0xFFFF || c == -1)
                {
                    saw_not = true;
                }
                stack.push(a);
                stack.push(b);
            }
            Op::ConstInt(_) => {}
            _ => return false,
        }
    }

    saw_acc && saw_sh16 && saw_not
}
