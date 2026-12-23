// Copyright 2026 BlindLabs
//! Multi-width carrier predicates, Zen 2 switching-energy (`pJ`) DAG cost evaluation,
//! opportunity screening, and extracted E-Graph root validation for region-local passes.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::ENode;
use super::extract::{MAX_RECURSION_DEPTH, enode_zen2_energy_pj};

/// Checks whether `nid` is a constant shift strictly inside `0..ty.bits()`.
#[inline]
pub(crate) fn is_safe_const_shift(func: &Function, nid: NodeId, ty: ElemTy) -> bool {
    let bits = i64::from(ty.bits());
    matches!(func.nodes.get(nid).map(|n| &n.op), Some(Op::ConstInt(k)) if (0..bits).contains(k))
}

/// Returns `true` iff `nid` is a pure, unguarded, homogeneous `ty` op eligible
/// for region-local cyclic E-Graph ingestion.
///
/// Carrier guards:
/// - `Op::Shl` requires constant shift `< ty.bits()`.
/// - `Op::Ushr` is excluded on `ElemTy::I32` (sign-extended eval vs logical `shr eax`
///   divergence) and otherwise requires constant shift `< ty.bits()`.
pub(crate) fn is_interior_data_op(
    func: &Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &HashSet<NodeId>,
    nid: NodeId,
) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if node.region != rid || node.checked_overflow || node.ty != ty || guarded.contains(&nid) {
        return false;
    }
    match node.op {
        Op::ConstInt(_)
        | Op::Add(_, _)
        | Op::Sub(_, _)
        | Op::Mul(_, _)
        | Op::BitXor(_, _)
        | Op::BitAnd(_, _)
        | Op::BitOr(_, _) => true,
        Op::Shl(_, b) => is_safe_const_shift(func, b, ty),
        Op::Ushr(_, b) => ty != ElemTy::I32 && is_safe_const_shift(func, b, ty),
        Op::Select { cond, t_val, f_val } => {
            let collapsible = t_val == f_val
                || matches!(func.nodes.get(cond).map(|n| &n.op), Some(Op::ConstInt(_)))
                || matches!(
                    func.nodes.get(cond).map(|n| &n.op),
                    Some(Op::Cmp(_, a, b))
                        if matches!(func.nodes.get(*a).map(|n| &n.op), Some(Op::ConstInt(_)))
                            && matches!(func.nodes.get(*b).map(|n| &n.op), Some(Op::ConstInt(_)))
                );
            collapsible
                && func.nodes.get(t_val).is_some_and(|n| n.ty == ty)
                && func.nodes.get(f_val).is_some_and(|n| n.ty == ty)
        }
        _ => false,
    }
}

pub(crate) fn is_interior_cmp_op(
    func: &Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &HashSet<NodeId>,
    nid: NodeId,
) -> bool {
    let Some(node) = func.nodes.get(nid) else {
        return false;
    };
    if node.region != rid
        || node.checked_overflow
        || node.ty != ElemTy::Bool
        || guarded.contains(&nid)
    {
        return false;
    }
    matches!(node.op, Op::Cmp(_, a, b)
        if func.nodes.get(a).is_some_and(|n| n.ty == ty)
            && func.nodes.get(b).is_some_and(|n| n.ty == ty))
}

/// Zen 2 switching-energy cost in picojoules (`pJ`) for one RVSDG operator.
#[must_use]
pub(crate) fn op_zen2_energy_pj_local(op: &Op) -> u64 {
    match op {
        Op::RegionArg { .. } | Op::ConstInt(_) => 0,
        Op::Add(_, _)
        | Op::Sub(_, _)
        | Op::BitXor(_, _)
        | Op::BitAnd(_, _)
        | Op::BitOr(_, _)
        | Op::Shl(_, _)
        | Op::Ushr(_, _)
        | Op::Cmp(_, _, _) => 8,
        Op::Select { .. } => 16,
        Op::Mul(_, _) => 28,
        _ => 0,
    }
}

pub(crate) fn compute_orig_dag_energy_pj(
    func: &Function,
    rid: RegionId,
    ty: ElemTy,
    guarded: &HashSet<NodeId>,
    interior: &BTreeSet<NodeId>,
    roots: &[NodeId],
) -> u64 {
    let mut visited = HashSet::new();
    let mut stack: Vec<(NodeId, bool)> = roots.iter().map(|&r| (r, false)).collect();
    let mut total = 0u64;
    while let Some((nid, allow_cmp)) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let is_cmp = allow_cmp && is_interior_cmp_op(func, rid, ty, guarded, nid);
        if !interior.contains(&nid) && !is_cmp {
            continue;
        }
        total = total.saturating_add(op_zen2_energy_pj_local(&func.nodes[nid].op));
        match func.nodes[nid].op {
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::BitXor(a, b)
            | Op::BitAnd(a, b)
            | Op::BitOr(a, b)
            | Op::Shl(a, b)
            | Op::Ushr(a, b)
            | Op::Cmp(_, a, b) => {
                stack.push((a, false));
                stack.push((b, false));
            }
            Op::Select { cond, t_val, f_val } => {
                stack.push((cond, func.nodes[cond].ty == ElemTy::Bool));
                stack.push((t_val, false));
                stack.push((f_val, false));
            }
            _ => {}
        }
    }
    total
}

pub(crate) fn compute_extracted_dag_energy_pj(
    best: &BTreeMap<usize, (u64, ENode)>,
    roots: &[usize],
) -> Option<u64> {
    let mut visited = HashSet::new();
    let mut stack = roots.to_vec();
    let mut total = 0u64;
    while let Some(cid) = stack.pop() {
        if !visited.insert(cid) {
            continue;
        }
        let (_, nd) = best.get(&cid)?;
        total = total.saturating_add(enode_zen2_energy_pj(nd));
        for ch in nd.children().into_iter().flatten() {
            stack.push(ch);
        }
    }
    Some(total)
}

/// Fast screen skipping saturation when no rule or constant fold can lower energy.
pub(crate) fn has_cubical_opportunity(
    func: &Function,
    ty: ElemTy,
    interior: &BTreeSet<NodeId>,
) -> bool {
    let is_const = |id: NodeId| matches!(func.nodes.get(id).map(|n| &n.op), Some(Op::ConstInt(_)));
    let is_zero = |id: NodeId| {
        matches!(func.nodes.get(id).map(|n| &n.op), Some(Op::ConstInt(k)) if ty.cast_i64(*k) == 0)
    };
    let is_add_sub_const = |id: NodeId| match func.nodes.get(id).map(|n| &n.op) {
        Some(Op::Add(x, y) | Op::Sub(x, y)) => is_const(*x) || is_const(*y),
        _ => false,
    };
    let is_xor_with = |id: NodeId, other: NodeId| {
        matches!(
            func.nodes.get(id).map(|n| &n.op),
            Some(Op::BitXor(u, v)) if *u == other || *v == other
        )
    };
    let is_and_with = |id: NodeId, other: NodeId| {
        matches!(
            func.nodes.get(id).map(|n| &n.op),
            Some(Op::BitAnd(u, v)) if *u == other || *v == other
        )
    };
    let is_or_with = |id: NodeId, other: NodeId| {
        matches!(
            func.nodes.get(id).map(|n| &n.op),
            Some(Op::BitOr(u, v)) if *u == other || *v == other
        )
    };
    let mut seen_ops: HashSet<(u8, NodeId, NodeId)> = HashSet::new();
    let mut mul_count = 0usize;
    for &nid in interior {
        match func.nodes[nid].op {
            Op::Mul(a, b) => {
                mul_count += 1;
                if mul_count >= 2 || is_const(a) || is_const(b) {
                    return true;
                }
            }
            Op::Select { cond, t_val, f_val } => {
                let cmp_consts = matches!(
                    func.nodes.get(cond).map(|n| &n.op),
                    Some(Op::Cmp(_, x, y)) if is_const(*x) && is_const(*y)
                );
                if t_val == f_val || is_const(cond) || cmp_consts {
                    return true;
                }
            }
            Op::Add(a, b) => {
                if is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || (is_const(a) && is_add_sub_const(b))
                    || (is_const(b) && is_add_sub_const(a))
                    || !seen_ops.insert((0, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::Sub(a, b) => {
                if a == b
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || (is_const(b) && is_add_sub_const(a))
                {
                    return true;
                }
            }
            Op::BitXor(a, b) => {
                if a == b
                    || is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || is_xor_with(a, b)
                    || is_xor_with(b, a)
                    || !seen_ops.insert((1, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::BitAnd(a, b) => {
                if a == b
                    || is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || is_or_with(a, b)
                    || is_or_with(b, a)
                    || !seen_ops.insert((2, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::BitOr(a, b) => {
                if a == b
                    || is_zero(a)
                    || is_zero(b)
                    || (is_const(a) && is_const(b))
                    || is_and_with(a, b)
                    || is_and_with(b, a)
                    || !seen_ops.insert((3, a.min(b), a.max(b)))
                {
                    return true;
                }
            }
            Op::Shl(a, b) | Op::Ushr(a, b) => {
                if is_zero(b) || (is_const(a) && is_const(b)) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

struct ValCtx<'a> {
    func: &'a Function,
    rid: RegionId,
    pos_in_reg: &'a HashMap<NodeId, usize>,
    root_pos: usize,
    carrier_ty: ElemTy,
    best: &'a BTreeMap<usize, (u64, ENode)>,
    visiting: HashSet<usize>,
    visited: HashSet<(usize, ElemTy)>,
}

impl ValCtx<'_> {
    fn check(&mut self, cid: usize, expected_ty: ElemTy, depth: usize) -> bool {
        if depth == 0 {
            return false;
        }
        if self.visited.contains(&(cid, expected_ty)) {
            return true;
        }
        if !self.visiting.insert(cid) {
            return false;
        }
        let Some((_, nd)) = self.best.get(&cid) else {
            self.visiting.remove(&cid);
            return false;
        };
        let d = depth - 1;
        let ty = self.carrier_ty;
        let bits = u64::from(ty.bits());
        let ok = match *nd {
            ENode::Param(_) => false,
            ENode::Const(_) => expected_ty == ty || expected_ty == ElemTy::Bool,
            ENode::Opaque(orig) => match self.func.nodes.get(orig) {
                Some(on) => {
                    let dom_ok = if on.region == self.rid {
                        self.pos_in_reg
                            .get(&orig)
                            .map_or(self.func.regions[self.rid].arguments.contains(&orig), |&p| {
                                p < self.root_pos
                            })
                    } else {
                        true
                    };
                    dom_ok && on.ty == expected_ty
                }
                None => false,
            },
            ENode::Add(a, b)
            | ENode::Sub(a, b)
            | ENode::Mul(a, b)
            | ENode::BitXor(a, b)
            | ENode::BitAnd(a, b)
            | ENode::BitOr(a, b) => expected_ty == ty && self.check(a, ty, d) && self.check(b, ty, d),
            ENode::Shl(a, b) => {
                expected_ty == ty
                    && matches!(self.best.get(&b), Some((_, ENode::Const(k))) if *k < bits)
                    && self.check(a, ty, d)
            }
            ENode::Ushr(a, b) => {
                expected_ty == ty
                    && ty != ElemTy::I32
                    && matches!(self.best.get(&b), Some((_, ENode::Const(k))) if *k < bits)
                    && self.check(a, ty, d)
            }
            ENode::Cmp(_, a, b) => {
                expected_ty == ElemTy::Bool && self.check(a, ty, d) && self.check(b, ty, d)
            }
            ENode::Select(c, t, f) => {
                let cty = match self.best.get(&c).map(|(_, x)| x) {
                    Some(ENode::Cmp(_, _, _)) => ElemTy::Bool,
                    Some(ENode::Opaque(orig)) => self.func.nodes.get(*orig).map_or(ty, |n| n.ty),
                    _ => ty,
                };
                expected_ty == ty
                    && self.check(c, cty, d)
                    && self.check(t, ty, d)
                    && self.check(f, ty, d)
            }
        };
        self.visiting.remove(&cid);
        if ok {
            self.visited.insert((cid, expected_ty));
        }
        ok
    }
}

pub(crate) fn validate_extracted_root(
    func: &Function,
    rid: RegionId,
    pos_in_reg: &HashMap<NodeId, usize>,
    root_nid: NodeId,
    root_cid: usize,
    carrier_ty: ElemTy,
    best: &BTreeMap<usize, (u64, ENode)>,
) -> bool {
    let Some((_, root_nd)) = best.get(&root_cid) else {
        return false;
    };
    if let ENode::Opaque(orig) = *root_nd {
        let Some(on) = func.nodes.get(orig) else {
            return false;
        };
        if !on.op.is_pure()
            || matches!(on.op, Op::HostEffect { .. })
            || on.ty != func.nodes[root_nid].ty
        {
            return false;
        }
    }
    let mut ctx = ValCtx {
        func,
        rid,
        pos_in_reg,
        root_pos: pos_in_reg.get(&root_nid).copied().unwrap_or(usize::MAX),
        carrier_ty,
        best,
        visiting: HashSet::new(),
        visited: HashSet::new(),
    };
    ctx.check(root_cid, carrier_ty, MAX_RECURSION_DEPTH)
}
