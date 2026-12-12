//! Sound bounds-proof verification and elision of provably redundant inner
//! `SafetyAssert` / checked-slice `Gamma` wrappers while ALWAYS retaining
//! `Op::BoundsCheck` on every `Op::Load` and NEVER eliding unguarded OOB checks.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, ObligationKind, Op};

use super::helpers::{
    ThetaSite, apply_subst, collect_bool_conjuncts, const_i64, for_each_theta_site,
    insert_node_before, region_has_side_effects, resolve_const_on_theta_entry, resolve_to_root,
};

/// Elides provably redundant inner `BufferBounds` / `AddWithOverflow(+1)`
/// `SafetyAssert` nodes and `emit_checked_slice_get` inner `Gamma` wrappers
/// ONLY when `0 <= tb_i < bound && bound <= SliceLen(buf)` is structurally proven.
pub(super) fn elide_proven_loop_guards(func: &mut Function, protected: &BTreeSet<NodeId>) -> usize {
    for_each_theta_site(func, protected, false, false, elide_for_site)
}

pub(super) struct ProvenIv {
    pub(super) tb_i: NodeId,
    pub(super) next_i: NodeId,
    pub(super) root_bounds: Vec<NodeId>,
}

pub(super) fn extract_proven_iv(func: &Function, site: &ThetaSite) -> Option<ProvenIv> {
    let tb = site.theta_body;
    let breg = &func.regions[tb];
    let cont = breg.results[0];
    let mut cmps = Vec::new();
    collect_lt_conjuncts(func, cont, &mut cmps);

    for slot in 0..site.theta_inputs.len() {
        let tb_i = breg.arguments[slot];
        if resolve_const_on_theta_entry(func, site, tb_i) != Some(0) {
            continue;
        }
        let next_i = breg.results[slot + 1];
        let Op::Add(a, b) = func.nodes.get(next_i)?.op else {
            continue;
        };
        let is_step1 = (a == tb_i && const_i64(func, b) == Some(1))
            || (b == tb_i && const_i64(func, a) == Some(1));
        if !is_step1 {
            continue;
        }
        let mut root_bounds = Vec::new();
        for &(lhs, rhs) in &cmps {
            if lhs == next_i
                && let Some(rb) = resolve_to_root(func, site, rhs)
                && entry_gt_zero_proven(func, site, rb)
            {
                root_bounds.push(rb);
            }
        }
        if !root_bounds.is_empty() {
            return Some(ProvenIv {
                tb_i,
                next_i,
                root_bounds,
            });
        }
    }
    None
}

fn collect_lt_conjuncts(func: &Function, root: NodeId, out: &mut Vec<(NodeId, NodeId)>) {
    let mut stack = vec![root];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || seen.len() > 16 {
            continue;
        }
        match func.nodes.get(nid).map(|n| &n.op) {
            Some(Op::BitAnd(a, b)) if func.nodes[nid].ty == ElemTy::Bool => {
                stack.push(*b);
                stack.push(*a);
            }
            Some(Op::Cmp(CmpKind::Ult | CmpKind::Lt, l, r)) => out.push((*l, *r)),
            Some(Op::Cmp(CmpKind::Ugt | CmpKind::Gt, l, r)) => out.push((*r, *l)),
            _ => {}
        }
    }
}

fn entry_gt_zero_proven(func: &Function, site: &ThetaSite, root_bound: NodeId) -> bool {
    entry_gt_zero_proven_depth(func, site, root_bound, 0)
}

fn entry_gt_zero_proven_depth(
    func: &Function,
    site: &ThetaSite,
    root_bound: NodeId,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    if const_i64(func, root_bound).is_some_and(|c| c > 0) {
        return true;
    }
    if let Some(opred) = site.outer_pred {
        let mut conjuncts = Vec::new();
        collect_bool_conjuncts(func, opred, &mut conjuncts);
        for c in conjuncts {
            match func.nodes.get(c).map(|n| &n.op) {
                Some(Op::Cmp(CmpKind::Ult, l, r))
                    if const_i64(func, *l) == Some(0) && *r == root_bound =>
                {
                    return true;
                }
                Some(Op::Cmp(CmpKind::Ugt, l, r))
                    if const_i64(func, *r) == Some(0) && *l == root_bound =>
                {
                    return true;
                }
                _ => {}
            }
        }
    }
    if let Some(Op::Min(a, b)) = func.nodes.get(root_bound).map(|n| &n.op) {
        return entry_gt_zero_proven_depth(func, site, *a, depth + 1)
            && entry_gt_zero_proven_depth(func, site, *b, depth + 1);
    }
    false
}

/// Structurally proves `root_bound <= SliceLen(buf)` via `SliceLen(buf)`,
/// `Min(_, SliceLen(buf))`, `Const <= static_len`, or a dominating
/// `SafetyAssert(Ule, leaf, SliceLen(buf))`.
pub(super) fn bound_le_slice_len(
    func: &Function,
    site: &ThetaSite,
    root_bound: NodeId,
    buf: u8,
) -> bool {
    let limit_nid = site.outer_gamma.unwrap_or(site.theta_node);
    let known_len = func.bufs.get(usize::from(buf)).and_then(|d| d.known_len());

    let mut stack = vec![root_bound];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) || seen.len() > 16 {
            continue;
        }
        match func.nodes.get(cur).map(|n| &n.op) {
            Some(Op::SliceLen(b)) if *b == buf => return true,
            Some(Op::Min(a, b)) => {
                stack.push(*b);
                stack.push(*a);
            }
            _ => {
                if let Some(kl) = known_len
                    && let Some(c) = const_i64(func, cur)
                    && c >= 0
                    && usize::try_from(c).is_ok_and(|u| u <= kl)
                {
                    return true;
                }
                if has_dominating_len_assert(func, limit_nid, cur, buf) {
                    return true;
                }
            }
        }
    }
    false
}

fn has_dominating_len_assert(
    func: &Function,
    before_node: NodeId,
    bound_leaf: NodeId,
    buf: u8,
) -> bool {
    for &nid in &func.regions[func.root_region].nodes {
        if nid == before_node {
            break;
        }
        let Op::SafetyAssert { cond, .. } = func.nodes[nid].op else {
            continue;
        };
        let is_len = |n: NodeId| matches!(func.nodes[n].op, Op::SliceLen(b) if b == buf);
        match func.nodes.get(cond).map(|n| &n.op) {
            Some(Op::Cmp(CmpKind::Ule | CmpKind::Ult | CmpKind::Eq, l, r))
                if *l == bound_leaf && is_len(*r) =>
            {
                return true;
            }
            Some(Op::Cmp(CmpKind::Uge | CmpKind::Ugt | CmpKind::Eq, l, r))
                if *r == bound_leaf && is_len(*l) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn is_proven_buffer_bounds_cond(
    func: &Function,
    site: &ThetaSite,
    iv: &ProvenIv,
    cond: NodeId,
    buf: u8,
) -> bool {
    let (lhs, rhs) = match func.nodes.get(cond).map(|n| &n.op) {
        Some(Op::Cmp(CmpKind::Ult, l, r)) => (*l, *r),
        Some(Op::Cmp(CmpKind::Ugt, l, r)) => (*r, *l),
        _ => return false,
    };
    if lhs != iv.tb_i {
        return false;
    }
    let rhs_ok = matches!(func.nodes.get(rhs).map(|n| &n.op), Some(Op::SliceLen(b)) if *b == buf)
        || resolve_to_root(func, site, rhs).is_some_and(|r| iv.root_bounds.contains(&r));
    rhs_ok
        && iv
            .root_bounds
            .iter()
            .any(|&rb| bound_le_slice_len(func, site, rb, buf))
}

fn is_proven_add_one_no_overflow(func: &Function, iv: &ProvenIv, cond: NodeId) -> bool {
    // Matches `Cmp(Eq, Cmp(Ult, Add(tb_i, 1), tb_i), 0)` emitted for checked `+ 1`.
    let inner = match func.nodes.get(cond).map(|n| &n.op) {
        Some(Op::Cmp(CmpKind::Eq, l, r)) if const_i64(func, *r) == Some(0) => *l,
        Some(Op::Cmp(CmpKind::Eq, l, r)) if const_i64(func, *l) == Some(0) => *r,
        _ => return false,
    };
    let Some(Op::Cmp(CmpKind::Ult, sum_n, base_n)) = func.nodes.get(inner).map(|n| &n.op) else {
        return false;
    };
    if *base_n != iv.tb_i {
        return false;
    }
    matches!(
        func.nodes.get(*sum_n).map(|n| &n.op),
        Some(Op::Add(a, b))
            if (*a == iv.tb_i && const_i64(func, *b) == Some(1))
                || (*b == iv.tb_i && const_i64(func, *a) == Some(1))
    )
}

fn elide_for_site(func: &mut Function, site: &ThetaSite, protected: &BTreeSet<NodeId>) -> usize {
    let Some(iv) = extract_proven_iv(func, site) else {
        return 0;
    };
    let tb = site.theta_body;
    let mut edits = 0usize;

    // 1. Simplify inner checked-slice Gammas (`if tb_i < len { s[tb_i] } else { 0 }`)
    //    into direct `BoundsCheck(tb_i, SliceLen(buf)) + Load` when proven.
    let nodes = func.regions[tb].nodes.clone();
    let mut subst = BTreeMap::new();
    for gid in nodes {
        if protected.contains(&gid) {
            continue;
        }
        let Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } = func.nodes[gid].op.clone()
        else {
            continue;
        };
        if branches.len() != 2 || output_tys.len() != 2 {
            continue;
        }
        let (br0, br1) = (branches[0], branches[1]);
        if region_has_side_effects(func, br0) || region_has_side_effects(func, br1) {
            continue;
        }
        let mut bc_len = None;
        let mut load_info = None;
        for &bn in &func.regions[br1].nodes {
            match func.nodes[bn].op {
                Op::BoundsCheck { idx, len } if matches!(func.nodes[idx].op, Op::RegionArg { region, index } if region == br1 && inputs[index] == iv.tb_i) =>
                {
                    bc_len = Some((bn, len));
                }
                Op::Load { mem, buf, idx } => {
                    load_info = Some((bn, mem, buf, idx));
                }
                _ => {
                    load_info = None;
                    break;
                }
            }
        }
        let (Some((bc_id, br1_len)), Some((ld_id, br1_mem, buf, ld_idx))) = (bc_len, load_info)
        else {
            continue;
        };
        if ld_idx != bc_id || func.regions[br1].results != [ld_id, br1_mem] {
            continue;
        }
        if !is_proven_buffer_bounds_cond(func, site, &iv, pred, buf) {
            continue;
        }
        let (Op::RegionArg { index: mi, .. }, Op::RegionArg { index: li, .. }) = (
            func.nodes[br1_mem].op.clone(),
            func.nodes[br1_len].op.clone(),
        ) else {
            continue;
        };
        let len_node = resolve_to_root(func, site, inputs[li])
            .filter(|&r| matches!(func.nodes[r].op, Op::SliceLen(b) if b == buf))
            .unwrap_or(inputs[li]);
        let bc = insert_node_before(
            func,
            tb,
            ElemTy::U64,
            Op::BoundsCheck {
                idx: iv.tb_i,
                len: len_node,
            },
            Some(gid),
        );
        let ld = insert_node_before(
            func,
            tb,
            func.nodes[ld_id].ty,
            Op::Load {
                mem: inputs[mi],
                buf,
                idx: bc,
            },
            Some(gid),
        );
        func.bind_proof_guard(tb, ld, bc);
        for &pn in &func.regions[tb].nodes {
            if let Op::Project { owner, index } = func.nodes[pn].op
                && owner == gid
            {
                subst.insert(pn, if index == 0 { ld } else { inputs[mi] });
            }
        }
        func.regions[tb].nodes.retain(|&n| n != gid);
        edits += 1;
    }
    edits += apply_subst(func, &subst);

    // 2. Elide inner BufferBounds / AddWithOverflow(+1) SafetyAsserts ONLY when
    //    both `0 <= tb_i < bound` and `bound <= SliceLen(buf)` are proven.
    let any_buf_proven = func.regions[tb].nodes.iter().any(|&nid| {
        matches!(func.nodes[nid].op, Op::Load { buf, .. }
            if iv.root_bounds.iter().any(|&rb| bound_le_slice_len(func, site, rb, buf)))
    });
    let mut sa_subst = BTreeMap::new();
    let tb_nodes = func.regions[tb].nodes.clone();
    for nid in tb_nodes {
        if protected.contains(&nid) {
            continue;
        }
        let Op::SafetyAssert { mem, cond, kind } = func.nodes[nid].op else {
            continue;
        };
        let safe = match kind {
            ObligationKind::BufferBounds { buf, k: 0 } => {
                is_proven_buffer_bounds_cond(func, site, &iv, cond, buf)
            }
            ObligationKind::IntegerOverflow { .. } => {
                any_buf_proven && is_proven_add_one_no_overflow(func, &iv, cond)
            }
            _ => false,
        };
        if safe {
            sa_subst.insert(nid, mem);
            func.regions[tb].nodes.retain(|&n| n != nid);
            edits += 1;
        }
    }
    edits += apply_subst(func, &sa_subst);
    edits
}
