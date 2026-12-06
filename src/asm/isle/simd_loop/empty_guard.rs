//! Empty-guard predicate matching and skip-gamma structural matchers for `simd_loop`.

use std::collections::BTreeSet;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::monoid_avx2::cold_host::region_has_host_effect;
use super::detect::{
    collect_single_theta, empty_branch_const_val, is_discharged_safety_assert,
    region_contains_theta,
};
use super::plan::{const_int_val, resolve_invariant};
use super::{InvariantRef, OuterContext};

fn is_positive_bound_guard_rec(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if expect_pos_on_true && let Op::BitAnd(a, b) = func.nodes[pred].op {
        return is_positive_bound_guard_rec(func, a, true, depth + 1)
            && is_positive_bound_guard_rec(func, b, true, depth + 1);
    }
    let Op::Cmp(kind, lhs, rhs) = func.nodes[pred].op else {
        return false;
    };
    let lhs_c = const_int_val(func, lhs);
    let rhs_c = const_int_val(func, rhs);
    if expect_pos_on_true {
        matches!(
            (kind, lhs_c, rhs_c),
            (CmpKind::Ugt | CmpKind::Gt | CmpKind::Ne, _, Some(0))
                | (CmpKind::Ult | CmpKind::Lt | CmpKind::Ne, Some(0), _)
                | (CmpKind::Ge, _, Some(1))
                | (CmpKind::Le, Some(1), _)
        )
    } else {
        matches!(
            (kind, lhs_c, rhs_c),
            (CmpKind::Ule | CmpKind::Le | CmpKind::Eq, _, Some(0))
                | (CmpKind::Uge | CmpKind::Ge | CmpKind::Eq, Some(0), _)
        )
    }
}

pub(super) fn is_empty_guard_candidate(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
) -> bool {
    is_empty_guard_candidate_rec(func, pred, expect_pos_on_true, 0)
}

fn is_empty_guard_candidate_rec(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if expect_pos_on_true && let Op::BitAnd(a, b) = func.nodes[pred].op {
        return is_empty_guard_candidate_rec(func, a, true, depth + 1)
            && is_empty_guard_candidate_rec(func, b, true, depth + 1);
    }
    is_positive_bound_guard_rec(func, pred, expect_pos_on_true, depth)
        || matches!(
            (&func.nodes[pred].op, expect_pos_on_true),
            (
                Op::Cmp(
                    CmpKind::Ult | CmpKind::Lt | CmpKind::Ugt | CmpKind::Gt,
                    _,
                    _
                ),
                true,
            ) | (
                Op::Cmp(
                    CmpKind::Ule | CmpKind::Le | CmpKind::Uge | CmpKind::Ge,
                    _,
                    _
                ),
                false,
            )
        )
}

pub(in crate::asm::isle) fn empty_guard_matches(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    i_init: InvariantRef,
    bound: InvariantRef,
    cmp_kind: CmpKind,
    ctx: &OuterContext,
) -> bool {
    let resolve = |n: NodeId| resolve_invariant(func, n, ctx);
    empty_guard_matches_rec(
        func,
        pred,
        expect_pos_on_true,
        i_init,
        bound,
        cmp_kind,
        &resolve,
        0,
    )
}

pub(super) fn empty_guard_matches_fn(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    i_init: InvariantRef,
    bound: InvariantRef,
    cmp_kind: CmpKind,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
) -> bool {
    empty_guard_matches_rec(
        func,
        pred,
        expect_pos_on_true,
        i_init,
        bound,
        cmp_kind,
        resolve,
        0,
    )
}

impl PartialOrd for InvariantRef {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for InvariantRef {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        match (self, other) {
            (Self::Const(a), Self::Const(b)) => a.cmp(b),
            (Self::Const(_), Self::RootNode(_)) => std::cmp::Ordering::Less,
            (Self::RootNode(_), Self::Const(_)) => std::cmp::Ordering::Greater,
            (Self::RootNode(a), Self::RootNode(b)) => a.cmp(b),
        }
    }
}

fn flatten_min_leaves(
    func: &Function,
    n: NodeId,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
    depth: usize,
    out: &mut BTreeSet<InvariantRef>,
) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(node) = func.nodes.get(n) else {
        return false;
    };
    if let Op::Min(u, v) = node.op {
        if !node.ty.is_int()
            || node.ty == ElemTy::Bool
            || !func.nodes.get(u).is_some_and(|un| un.ty == node.ty)
            || !func.nodes.get(v).is_some_and(|vn| vn.ty == node.ty)
        {
            return false;
        }
        return flatten_min_leaves(func, u, resolve, depth + 1, out)
            && flatten_min_leaves(func, v, resolve, depth + 1, out);
    }
    let Some(leaf) = resolve(n) else {
        return false;
    };
    out.insert(leaf);
    true
}

fn flatten_bitand_cmp_leaves(
    func: &Function,
    pred: NodeId,
    i_init: InvariantRef,
    cmp_kind: CmpKind,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
    depth: usize,
    out: &mut BTreeSet<InvariantRef>,
) -> bool {
    if depth >= 8 {
        return false;
    }
    let Some(node) = func.nodes.get(pred) else {
        return false;
    };
    if let Op::BitAnd(a, b) = node.op {
        return flatten_bitand_cmp_leaves(func, a, i_init, cmp_kind, resolve, depth + 1, out)
            && flatten_bitand_cmp_leaves(func, b, i_init, cmp_kind, resolve, depth + 1, out);
    }
    let Op::Cmp(ck, lhs, rhs) = node.op else {
        return false;
    };
    let (pred_signed, l, r) = match ck {
        CmpKind::Ult => (false, lhs, rhs),
        CmpKind::Ugt => (false, rhs, lhs),
        CmpKind::Lt => (true, lhs, rhs),
        CmpKind::Gt => (true, rhs, lhs),
        _ => return false,
    };
    if (cmp_kind == CmpKind::Lt) != pred_signed || resolve(l) != Some(i_init) {
        return false;
    }
    let Some(rb) = resolve(r) else {
        return false;
    };
    out.insert(rb);
    true
}

fn empty_guard_matches_rec(
    func: &Function,
    pred: NodeId,
    expect_pos_on_true: bool,
    i_init: InvariantRef,
    bound: InvariantRef,
    cmp_kind: CmpKind,
    resolve: &dyn Fn(NodeId) -> Option<InvariantRef>,
    depth: usize,
) -> bool {
    if depth >= 8 {
        return false;
    }
    if depth == 0
        && expect_pos_on_true
        && let InvariantRef::RootNode(bn) = bound
        && let Some(bnode) = func.nodes.get(bn)
        && matches!(bnode.op, Op::Min(..))
    {
        if !bnode.ty.is_int()
            || bnode.ty == ElemTy::Bool
            || (cmp_kind == CmpKind::Lt) != bnode.ty.is_signed()
        {
            return false;
        }
        let mut min_leaves = BTreeSet::new();
        let mut pred_leaves = BTreeSet::new();
        if !flatten_min_leaves(func, bn, resolve, 0, &mut min_leaves)
            || !flatten_bitand_cmp_leaves(
                func,
                pred,
                i_init,
                cmp_kind,
                resolve,
                0,
                &mut pred_leaves,
            )
        {
            return false;
        }
        return (pred_leaves.len() == 1 && pred_leaves.contains(&bound))
            || (min_leaves.len() >= 2 && pred_leaves == min_leaves);
    }
    if expect_pos_on_true && let Op::BitAnd(a, b) = func.nodes[pred].op {
        return empty_guard_matches_rec(func, a, true, i_init, bound, cmp_kind, resolve, depth + 1)
            && empty_guard_matches_rec(func, b, true, i_init, bound, cmp_kind, resolve, depth + 1);
    }
    if matches!(i_init, InvariantRef::Const(0))
        && is_positive_bound_guard_rec(func, pred, expect_pos_on_true, depth)
    {
        return true;
    }
    let Op::Cmp(ck, lhs, rhs) = func.nodes[pred].op else {
        return false;
    };
    let (pred_signed, l, r) = match (expect_pos_on_true, ck) {
        (true, CmpKind::Ult) | (false, CmpKind::Uge) => (false, lhs, rhs),
        (true, CmpKind::Ugt) | (false, CmpKind::Ule) => (false, rhs, lhs),
        (true, CmpKind::Lt) | (false, CmpKind::Ge) => (true, lhs, rhs),
        (true, CmpKind::Gt) | (false, CmpKind::Le) => (true, rhs, lhs),
        _ => return false,
    };
    if (cmp_kind == CmpKind::Lt) != pred_signed {
        return false;
    }
    resolve(l) == Some(i_init) && resolve(r) == Some(bound)
}

pub(in crate::asm::isle) fn match_empty_skip_gamma(
    func: &Function,
    inner_g: NodeId,
    allow_cold_in_loop_br: bool,
) -> Option<(RegionId, NodeId, Option<i64>, bool, NodeId)> {
    let Op::Gamma { pred, branches, .. } = &func.nodes[inner_g].op else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let br0 = branches[0];
    let br1 = branches[1];
    let (empty_br, loop_br, expect_pos_on_true) = match (
        region_contains_theta(func, br0),
        region_contains_theta(func, br1),
    ) {
        (false, true) => (br0, br1, true),
        (true, false) => (br1, br0, false),
        _ => return None,
    };
    if region_has_host_effect(func, empty_br)
        || !is_empty_guard_candidate(func, *pred, expect_pos_on_true)
    {
        return None;
    }
    let (empty_val, _) = empty_branch_const_val(func, empty_br)?;
    if !allow_cold_in_loop_br && region_has_host_effect(func, loop_br) {
        return None;
    }
    if func.regions[loop_br].nodes.iter().any(|&n| {
        matches!(func.nodes[n].op, Op::Div(..) | Op::Rem(..))
            || (matches!(func.nodes[n].op, Op::SafetyAssert { .. })
                && !is_discharged_safety_assert(func, &func.nodes[n].op))
    }) {
        return None;
    }
    let theta_node = collect_single_theta(func, loop_br, allow_cold_in_loop_br)?;
    Some((loop_br, theta_node, empty_val, expect_pos_on_true, *pred))
}
