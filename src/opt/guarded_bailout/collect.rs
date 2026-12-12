//! Entry-computable precondition collection and static domain helpers
//! for `GuardedSafeBailout`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    BufAccess, CmpKind, ElemTy, Function, NodeId, Op, ReducedState, RegionId, RegionKind, TOP_HI,
    ValueDomain, eval_op_domain_with_nodes,
};
use crate::opt::fixpoint::audit_fast::{FastLiveness, PredCone};

use super::{LenTarget, PrecondAtom};

pub(super) fn resolve_gamma_passthrough(func: &Function, nid: NodeId) -> Option<NodeId> {
    resolve_passthrough_rec(func, nid, 0)
}

fn resolve_passthrough_rec(func: &Function, nid: NodeId, depth: u8) -> Option<NodeId> {
    if depth > 32 {
        return None;
    }
    let Op::RegionArg { region, index } = func.nodes.get(nid)?.op else {
        return Some(nid);
    };
    if region == func.root_region {
        return Some(nid);
    }
    match func.regions.get(region)?.kind {
        RegionKind::GammaBranch { gamma_node, .. } => {
            let Op::Gamma { inputs, .. } = &func.nodes.get(gamma_node)?.op else {
                return None;
            };
            inputs
                .get(index)
                .copied()
                .and_then(|s| resolve_passthrough_rec(func, s, depth + 1))
        }
        RegionKind::ThetaBody { theta_node } => {
            let Op::Theta { inputs, body, .. } = &func.nodes.get(theta_node)?.op else {
                return None;
            };
            if func.regions.get(*body)?.results.get(1 + index).copied() == Some(nid) {
                inputs
                    .get(index)
                    .copied()
                    .and_then(|s| resolve_passthrough_rec(func, s, depth + 1))
            } else {
                None
            }
        }
        RegionKind::Root => None,
    }
}

fn is_pure_entry_op(func: &Function, nid: NodeId) -> bool {
    func.nodes.get(nid).is_some_and(|n| {
        crate::opt::ir_util::is_pure_scalar_alu_op(&n.op)
            || matches!(
                n.op,
                Op::RegionArg { .. }
                    | Op::Div(..)
                    | Op::Rem(..)
                    | Op::Shl(..)
                    | Op::Shr(..)
                    | Op::Ushr(..)
            )
    })
}

fn unwrap_proven_bc(func: &Function, mut nid: NodeId, proven_bcs: &BTreeSet<NodeId>) -> NodeId {
    for _ in 0..8 {
        if proven_bcs.contains(&nid)
            && let Some(Op::BoundsCheck { idx, .. }) = func.nodes.get(nid).map(|n| &n.op)
        {
            nid = *idx;
            continue;
        }
        break;
    }
    nid
}

fn is_entry_computable_bcs(
    func: &Function,
    nid: NodeId,
    proven_bcs: &BTreeSet<NodeId>,
    visiting: &mut BTreeSet<NodeId>,
) -> bool {
    let Some(canon) = resolve_gamma_passthrough(func, nid) else {
        return false;
    };
    if !visiting.insert(canon) {
        return false;
    }
    let ok = func.nodes.get(canon).is_some_and(|node| match &node.op {
        Op::RegionArg { region, .. } => *region == func.root_region && !node.ty.is_mem_token(),
        Op::ConstInt(_) | Op::SliceLen(_) => true,
        Op::BoundsCheck { idx, .. } if proven_bcs.contains(&canon) => {
            is_entry_computable_bcs(func, *idx, proven_bcs, visiting)
        }
        Op::Project { owner, index } if !node.ty.is_mem_token() => {
            if let Some(Op::Gamma { pred, branches, .. }) = func.nodes.get(*owner).map(|n| &n.op) {
                is_entry_computable_bcs(func, *pred, proven_bcs, visiting)
                    && branches.iter().all(|&br| {
                        func.regions
                            .get(br)
                            .and_then(|r| r.results.get(*index).copied())
                            .is_some_and(|r| is_entry_computable_bcs(func, r, proven_bcs, visiting))
                    })
            } else {
                false
            }
        }
        _ if is_pure_entry_op(func, canon) => {
            let mut ops = Vec::new();
            node.op.operands(&mut ops);
            ops.into_iter()
                .all(|op_id| is_entry_computable_bcs(func, op_id, proven_bcs, visiting))
        }
        _ => false,
    });
    visiting.remove(&canon);
    ok
}

pub(super) fn check_entry_computable(func: &Function, nid: NodeId) -> bool {
    is_entry_computable_bcs(func, nid, &BTreeSet::new(), &mut BTreeSet::new())
}

fn check_entry_computable_bcs(func: &Function, nid: NodeId, proven_bcs: &BTreeSet<NodeId>) -> bool {
    is_entry_computable_bcs(func, nid, proven_bcs, &mut BTreeSet::new())
}

fn step_node_state(
    func: &Function,
    node: &crate::ir::Node,
    st: &mut ReducedState,
    slice_lens: &BTreeMap<u8, NodeId>,
    lv: &FastLiveness,
) {
    let mut d = match &node.op {
        Op::SliceLen(buf) => {
            let _ = st.dbm.track(node.id);
            if let Some(len) = func.bufs.get(usize::from(*buf)).and_then(|b| b.known_len()) {
                let lv = len as i128;
                let _ = st.dbm.add_lower(node.id, lv);
                let _ = st.dbm.add_upper(node.id, lv);
                ValueDomain::exact(lv)
            } else {
                if let Some(&ex) = slice_lens.get(buf)
                    && ex != node.id
                {
                    let _ = st.dbm.assign_offset(node.id, ex, 0);
                } else {
                    let _ = st.dbm.add_lower(node.id, 0);
                    let _ = st.dbm.add_upper(node.id, i128::from(i64::MAX));
                }
                ValueDomain::range(0, i128::from(i64::MAX))
            }
        }
        Op::Project { .. } => node.ty.natural_domain(),
        Op::ConstInt(_)
        | Op::Add(..)
        | Op::Sub(..)
        | Op::Mul(..)
        | Op::Div(..)
        | Op::Rem(..)
        | Op::Shl(..)
        | Op::Shr(..)
        | Op::Ushr(..)
        | Op::BitAnd(..)
        | Op::BitOr(..)
        | Op::BitXor(..)
        | Op::BitNot(_)
        | Op::Neg(_)
        | Op::Abs(_)
        | Op::Min(..)
        | Op::Max(..)
        | Op::Cmp(..)
        | Op::Select { .. }
        | Op::Cast { .. }
        | Op::Popcnt(_)
        | Op::Tzcnt(_)
        | Op::Lzcnt(_)
        | Op::BoundsCheck { .. } => {
            eval_op_domain_with_nodes(&node.op, node.ty, st, &func.bufs, Some(&func.nodes))
        }
        _ => node.ty.natural_domain(),
    };
    if let Some(hint) = node.domain_hint
        && !matches!(node.op, Op::HostEffect { .. })
    {
        d = d.meet(hint);
    }
    st.values.insert(node.id, d);
    if !(node.ty.is_int() && !node.ty.is_mem_token()) || !lv.is_dbm_relevant(node.id) {
        return;
    }
    let nat = node.ty.natural_domain();
    match &node.op {
        Op::Add(a, b) => {
            let (da, db) = (st.domain(*a), st.domain(*b));
            if let Some(c) = db.is_const()
                && da.lo.checked_add(c).is_some_and(|v| v >= nat.lo)
                && da.hi.checked_add(c).is_some_and(|v| v <= nat.hi)
            {
                let _ = st.dbm.assign_offset(node.id, *a, c);
            } else if let Some(c) = da.is_const()
                && db.lo.checked_add(c).is_some_and(|v| v >= nat.lo)
                && db.hi.checked_add(c).is_some_and(|v| v <= nat.hi)
            {
                let _ = st.dbm.assign_offset(node.id, *b, c);
            }
        }
        Op::Sub(a, b) => {
            let da = st.domain(*a);
            if let Some(c) = st.domain(*b).is_const()
                && let Some(neg_c) = c.checked_neg()
                && da.lo.checked_sub(c).is_some_and(|v| v >= nat.lo)
                && da.hi.checked_sub(c).is_some_and(|v| v <= nat.hi)
            {
                let _ = st.dbm.assign_offset(node.id, *a, neg_c);
            }
        }
        Op::Cast { val, to, .. } if st.domain(*val).is_subset_of(to.natural_domain()) => {
            let _ = st.dbm.assign_offset(node.id, *val, 0);
        }
        Op::BoundsCheck { idx, len } => {
            let _ = st.dbm.add_lower(*idx, 0);
            let _ = st.dbm.add_constraint(*idx, *len, -1);
            let _ = st.dbm.assign_offset(node.id, *idx, 0);
            let _ = st.dbm.close();
        }
        _ => {}
    }
    if d.lo >= i128::from(i64::MIN) && d.hi <= TOP_HI {
        let _ = st.dbm.track(node.id);
        let _ = st.dbm.add_lower(node.id, d.lo);
        let _ = st.dbm.add_upper(node.id, d.hi);
    }
}

fn compute_root_domains_with_lv(
    func: &Function,
    lv: &FastLiveness,
    prop_asserts: bool,
) -> BTreeMap<NodeId, ValueDomain> {
    let (mut st, mut slice_lens, mut gamma_joined) = (
        crate::opt::fixpoint::init_root_state(func),
        BTreeMap::new(),
        BTreeMap::new(),
    );
    for &nid in &func.regions[func.root_region].nodes {
        let node = &func.nodes[nid];
        if let Op::SliceLen(buf) = node.op {
            slice_lens.entry(buf).or_insert(nid);
        }
        if let Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } = &node.op
        {
            let skip_b = binary_dead_branch(func, &st, *pred, branches.len());
            let pred_cone = if branches.len() == 2 {
                lv.gamma_pred_cone(func, *pred)
            } else {
                PredCone::Empty
            };
            let mut tracked_dbm = None;
            let mut joined = vec![ValueDomain::empty(); output_tys.len()];
            for (b_idx, &br_id) in branches.iter().enumerate() {
                if skip_b == Some(b_idx) {
                    continue;
                }
                let mut br_st = lv.project_region_state(
                    func,
                    &st,
                    &mut tracked_dbm,
                    br_id,
                    (branches.len() == 2).then_some((*pred, &pred_cone)),
                    inputs,
                    &[],
                );
                if branches.len() == 2 {
                    func.refine_pred_state(&mut br_st, *pred, b_idx == 1);
                }
                if br_st.is_bottom() {
                    continue;
                }
                let br_reg = &func.regions[br_id];
                for (&in_id, &arg_id) in inputs.iter().zip(&br_reg.arguments) {
                    if lv.is_live_arg(arg_id) {
                        br_st.values.insert(arg_id, br_st.domain(in_id));
                    }
                }
                for (pos, &bn) in br_reg.nodes.iter().enumerate() {
                    let bnode = &func.nodes[bn];
                    step_node_state(func, bnode, &mut br_st, &slice_lens, &lv);
                    if prop_asserts && let Op::SafetyAssert { cond, .. } = bnode.op {
                        func.refine_pred_state(&mut br_st, cond, true);
                    }
                    lv.prune_dead_after_step(br_id, pos, &mut br_st);
                }
                for (slot, &res_id) in joined.iter_mut().zip(&br_reg.results) {
                    *slot = slot.join(br_st.domain(res_id));
                }
            }
            for (out_idx, dom) in joined.into_iter().enumerate() {
                if !dom.is_empty() {
                    gamma_joined.insert((nid, out_idx), dom);
                }
            }
            continue;
        }
        if let Op::Project { owner, index } = node.op
            && let Some(&dom) = gamma_joined.get(&(owner, index))
        {
            st.values.insert(nid, dom.meet(node.ty.natural_domain()));
            continue;
        }
        step_node_state(func, node, &mut st, &slice_lens, &lv);
        if prop_asserts && let Op::SafetyAssert { cond, .. } = node.op {
            func.refine_pred_state(&mut st, cond, true);
        }
    }
    st.values
}

pub(super) fn root_domain_pair(
    func: &Function,
    lv: &FastLiveness,
) -> (BTreeMap<NodeId, ValueDomain>, BTreeMap<NodeId, ValueDomain>) {
    let has_assert = func
        .nodes
        .iter()
        .any(|n| matches!(n.op, Op::SafetyAssert { .. }));
    let unrefined = compute_root_domains_with_lv(func, lv, false);
    if has_assert {
        (compute_root_domains_with_lv(func, lv, true), unrefined)
    } else {
        (unrefined.clone(), unrefined)
    }
}

pub(super) fn static_dom(
    func: &Function,
    doms: &BTreeMap<NodeId, ValueDomain>,
    nid: NodeId,
) -> ValueDomain {
    let r = resolve_gamma_passthrough(func, nid).unwrap_or(nid);
    doms.get(&r)
        .or_else(|| doms.get(&nid))
        .copied()
        .unwrap_or_else(|| func.nodes[r].ty.natural_domain())
}

fn is_simple_dbm_atom(func: &Function, nid: NodeId) -> bool {
    resolve_gamma_passthrough(func, nid)
        .and_then(|r| func.nodes.get(r))
        .is_some_and(|n| {
            matches!(n.op, Op::RegionArg { region, .. } if region == func.root_region)
                || matches!(n.op, Op::ConstInt(_) | Op::SliceLen(_))
        })
}

fn needs_safety_assert_passthrough(func: &Function, cond: NodeId) -> bool {
    let Some(node) = func.nodes.get(cond) else {
        return true;
    };
    match node.op {
        Op::Cmp(k, a, b) => {
            matches!(k, CmpKind::Ne | CmpKind::Eq)
                || !is_simple_dbm_atom(func, a)
                || !is_simple_dbm_atom(func, b)
        }
        Op::BitAnd(a, b) => {
            needs_safety_assert_passthrough(func, a) || needs_safety_assert_passthrough(func, b)
        }
        Op::BitOr(..) | Op::BitNot(_) | Op::Select { .. } | Op::Cast { .. } => true,
        _ => false,
    }
}

fn push_unique(atoms: &mut Vec<PrecondAtom>, atom: PrecondAtom) {
    if !atoms.contains(&atom) {
        atoms.push(atom);
    }
}

fn is_step_plus_one(func: &Function, arg_id: NodeId, back_id: NodeId) -> bool {
    let Some(Op::Add(x, y)) = func.nodes.get(back_id).map(|n| &n.op) else {
        return false;
    };
    let mut cur = if *x == arg_id {
        *y
    } else if *y == arg_id {
        *x
    } else {
        return false;
    };
    for _ in 0..8 {
        match func.nodes.get(cur).map(|n| &n.op) {
            Some(Op::ConstInt(1)) => return true,
            Some(Op::Cast { val, .. }) => cur = *val,
            _ => return false,
        }
    }
    false
}

fn collect_conj_cmps(func: &Function, nid: NodeId, out: &mut Vec<(CmpKind, NodeId, NodeId)>) {
    match func.nodes.get(nid).map(|n| &n.op) {
        Some(Op::BitAnd(a, b)) => {
            collect_conj_cmps(func, *a, out);
            collect_conj_cmps(func, *b, out);
        }
        Some(Op::Cmp(k, a, b)) => out.push((*k, *a, *b)),
        _ => {}
    }
}

fn collect_theta_iv_bounds(
    func: &Function,
    theta_body: RegionId,
    inputs: &[NodeId],
    entry_st: &ReducedState,
    outer_iv_bounds: &BTreeMap<NodeId, NodeId>,
) -> BTreeMap<NodeId, NodeId> {
    let mut out = outer_iv_bounds.clone();
    let body_reg = &func.regions[theta_body];
    let Some(&cont_pred) = body_reg.results.first() else {
        return out;
    };
    let mut cmps = Vec::new();
    collect_conj_cmps(func, cont_pred, &mut cmps);
    for (k, a, b) in cmps {
        let (iv_expr, raw_bound) = match k {
            CmpKind::Ult | CmpKind::Lt => (a, b),
            CmpKind::Ugt | CmpKind::Gt => (b, a),
            _ => continue,
        };
        let bound = if let Some(Op::RegionArg { region, index }) =
            func.nodes.get(raw_bound).map(|n| &n.op)
            && *region == theta_body
            && body_reg.results.get(1 + *index) == Some(&raw_bound)
            && let Some(&inp) = inputs.get(*index)
        {
            inp
        } else {
            raw_bound
        };
        if !check_entry_computable(func, bound)
            || func.nodes.get(bound).is_none_or(|n| n.ty.bits() != 64)
        {
            continue;
        }
        let bound_dom = entry_st.domain(bound);
        if bound_dom.lo < 0 || bound_dom.hi > TOP_HI {
            continue;
        }
        for (slot, &arg_id) in body_reg.arguments.iter().enumerate() {
            let Some(&back_id) = body_reg.results.get(1 + slot) else {
                continue;
            };
            if back_id != iv_expr || !is_step_plus_one(func, arg_id, back_id) {
                continue;
            }
            let Some(&init_id) = inputs.get(slot) else {
                continue;
            };
            let init_dom = entry_st.domain(init_id);
            let lt_entry = init_dom.hi < bound_dom.lo
                || entry_st
                    .dbm
                    .diff_bound(init_id, bound)
                    .is_some_and(|c| c <= -1);
            if init_dom.lo >= 0 && lt_entry {
                out.insert(arg_id, bound);
            }
        }
    }
    out
}

fn resolve_iv_bound(
    func: &Function,
    mut nid: NodeId,
    iv_bounds: &BTreeMap<NodeId, NodeId>,
) -> Option<NodeId> {
    for _ in 0..8 {
        if let Some(&bound) = iv_bounds.get(&nid) {
            return Some(bound);
        }
        match func.nodes.get(nid).map(|n| &n.op) {
            Some(Op::Cast { val, .. }) => nid = *val,
            Some(Op::BoundsCheck { idx, .. }) => nid = *idx,
            _ => return None,
        }
    }
    None
}

fn maybe_push_bounded_iv_guard(
    func: &Function,
    st: &ReducedState,
    idx: NodeId,
    len_node: NodeId,
    iv_bounds: &BTreeMap<NodeId, NodeId>,
    atoms: &mut Vec<PrecondAtom>,
) {
    let Some(bound) = resolve_iv_bound(func, idx, iv_bounds) else {
        return;
    };
    if !check_entry_computable(func, len_node)
        || !check_entry_computable(func, bound)
        || func.nodes.get(len_node).is_none_or(|n| n.ty != ElemTy::U64)
        || func.nodes.get(bound).is_none_or(|n| n.ty.bits() != 64)
    {
        return;
    }
    let db = st.domain(bound);
    let dl = st.domain(len_node);
    let already_safe = (db.lo >= 0 && db.hi <= dl.lo)
        || st.dbm.diff_bound(bound, len_node).is_some_and(|c| c <= 0);
    if !already_safe {
        push_unique(
            atoms,
            PrecondAtom::NoAddSubOverflow {
                a: len_node,
                b: bound,
                ty: ElemTy::U64,
                is_sub: true,
            },
        );
    }
}

fn binary_dead_branch(
    func: &Function,
    st: &ReducedState,
    pred: NodeId,
    branch_count: usize,
) -> Option<usize> {
    if branch_count != 2 {
        return None;
    }
    let d = st.domain(pred);
    if d == ValueDomain::exact(0) {
        Some(1)
    } else if !d.contains(0) {
        Some(0)
    } else {
        func.eval_rel_bool(st, pred).map(|b| usize::from(!b))
    }
}

struct CollectCtx<'a> {
    func: &'a Function,
    lv: &'a FastLiveness,
    atoms: &'a mut Vec<PrecondAtom>,
}

pub(super) fn collect_precond_atoms(
    func: &Function,
    lv: &FastLiveness,
) -> Result<Vec<PrecondAtom>, ()> {
    let (mut st, mut slice_lens, mut atoms, iv_bounds, mut proven_bcs) = (
        crate::opt::fixpoint::init_root_state(func),
        BTreeMap::new(),
        Vec::new(),
        BTreeMap::new(),
        BTreeSet::new(),
    );
    let mut cx = CollectCtx {
        func,
        lv,
        atoms: &mut atoms,
    };
    collect_region_atoms(
        &mut cx,
        func.root_region,
        &mut st,
        &mut slice_lens,
        false,
        &iv_bounds,
        &mut proven_bcs,
    )?;
    Ok(atoms)
}

fn collect_region_atoms(
    cx: &mut CollectCtx<'_>,
    reg_id: RegionId,
    st: &mut ReducedState,
    slice_lens: &mut BTreeMap<u8, NodeId>,
    in_theta: bool,
    iv_bounds: &BTreeMap<NodeId, NodeId>,
    proven_bcs: &mut BTreeSet<NodeId>,
) -> Result<(), ()> {
    let mut gamma_joined: BTreeMap<(NodeId, usize), ValueDomain> = BTreeMap::new();
    for (pos, &nid) in cx.func.regions[reg_id].nodes.iter().enumerate() {
        step_region_atom_node(
            cx,
            nid,
            st,
            slice_lens,
            in_theta,
            iv_bounds,
            proven_bcs,
            &mut gamma_joined,
        )?;
        cx.lv.prune_dead_after_step(reg_id, pos, st);
    }
    Ok(())
}

fn step_region_atom_node(
    cx: &mut CollectCtx<'_>,
    nid: NodeId,
    st: &mut ReducedState,
    slice_lens: &mut BTreeMap<u8, NodeId>,
    in_theta: bool,
    iv_bounds: &BTreeMap<NodeId, NodeId>,
    proven_bcs: &mut BTreeSet<NodeId>,
    gamma_joined: &mut BTreeMap<(NodeId, usize), ValueDomain>,
) -> Result<(), ()> {
    let (func, lv) = (cx.func, cx.lv);
    let node = &func.nodes[nid];
    if let Op::SliceLen(buf) = node.op {
        slice_lens.entry(buf).or_insert(nid);
    }
    match &node.op {
        Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } => {
            let skip_b = binary_dead_branch(func, st, *pred, branches.len());
            let pred_cone = if branches.len() == 2 {
                lv.gamma_pred_cone(func, *pred)
            } else {
                PredCone::Empty
            };
            let mut tracked_dbm = None;
            let mut joined = vec![ValueDomain::empty(); output_tys.len()];
            for (b_idx, &br_id) in branches.iter().enumerate() {
                if skip_b == Some(b_idx) {
                    continue;
                }
                let mut br_st = lv.project_region_state(
                    func,
                    st,
                    &mut tracked_dbm,
                    br_id,
                    (branches.len() == 2).then_some((*pred, &pred_cone)),
                    inputs,
                    &[],
                );
                if branches.len() == 2 {
                    func.refine_pred_state(&mut br_st, *pred, b_idx == 1);
                }
                if br_st.is_bottom() {
                    continue;
                }
                let br_reg = &func.regions[br_id];
                let mut dbm_changed = false;
                for (&inp, &tgt) in inputs.iter().zip(&br_reg.arguments) {
                    if !lv.is_live_arg(tgt) {
                        continue;
                    }
                    br_st.values.insert(tgt, br_st.domain(inp));
                    let n = &func.nodes[tgt];
                    if n.ty.is_int()
                        && !n.ty.is_mem_token()
                        && tgt != inp
                        && lv.is_dbm_relevant(tgt)
                    {
                        dbm_changed |= br_st.dbm.assign_offset(tgt, inp, 0);
                    }
                }
                if dbm_changed {
                    let _ = br_st.dbm.close();
                }
                if lv.region_has_slice_op(br_id) {
                    collect_region_atoms(
                        cx,
                        br_id,
                        &mut br_st,
                        &mut slice_lens.clone(),
                        in_theta,
                        iv_bounds,
                        &mut proven_bcs.clone(),
                    )?;
                } else {
                    collect_region_atoms(
                        cx, br_id, &mut br_st, slice_lens, in_theta, iv_bounds, proven_bcs,
                    )?;
                }
                for (slot, &res_id) in joined.iter_mut().zip(&br_reg.results) {
                    *slot = slot.join(br_st.domain(res_id));
                }
            }
            for (out_idx, dom) in joined.into_iter().enumerate() {
                if !dom.is_empty() {
                    gamma_joined.insert((nid, out_idx), dom);
                }
            }
            return Ok(());
        }
        Op::Theta { inputs, body, .. } => {
            let body_reg = &func.regions[*body];
            let theta_iv_bounds = collect_theta_iv_bounds(func, *body, inputs, st, iv_bounds);
            let extra_keep: Vec<NodeId> = theta_iv_bounds.values().copied().collect();
            let mut tracked_dbm = None;
            let mut theta_st = lv.project_region_state(
                func,
                st,
                &mut tracked_dbm,
                *body,
                None,
                inputs,
                &extra_keep,
            );
            for (i, &arg_id) in body_reg.arguments.iter().enumerate() {
                if !lv.is_live_arg(arg_id) {
                    continue;
                }
                let an = &func.nodes[arg_id];
                let is_inv = body_reg.results.get(1 + i).copied() == Some(arg_id);
                let in_opt = is_inv.then(|| inputs.get(i).copied()).flatten();
                theta_st.values.insert(
                    arg_id,
                    in_opt.map_or_else(|| an.ty.natural_domain(), |id| st.domain(id)),
                );
                if an.ty.is_int() && !an.ty.is_mem_token() && lv.is_dbm_relevant(arg_id) {
                    if let Some(in_id) = in_opt {
                        let _ = theta_st.dbm.assign_offset(arg_id, in_id, 0);
                    } else {
                        theta_st.dbm.forget(arg_id);
                    }
                }
            }
            if lv.region_has_slice_op(*body) {
                collect_region_atoms(
                    cx,
                    *body,
                    &mut theta_st,
                    &mut slice_lens.clone(),
                    true,
                    &theta_iv_bounds,
                    &mut proven_bcs.clone(),
                )?;
            } else {
                collect_region_atoms(
                    cx,
                    *body,
                    &mut theta_st,
                    slice_lens,
                    true,
                    &theta_iv_bounds,
                    proven_bcs,
                )?;
            }
            return Ok(());
        }
        Op::SafetyAssert { cond, .. } => {
            if st.domain(*cond).contains(0) && func.eval_rel_bool(st, *cond) != Some(true) {
                if !check_entry_computable(func, *cond) {
                    if !in_theta {
                        return Err(());
                    }
                } else {
                    push_unique(
                        cx.atoms,
                        PrecondAtom::BoolExpr {
                            orig_cond: *cond,
                            needs_arg_passthrough: needs_safety_assert_passthrough(func, *cond),
                        },
                    );
                }
            }
            func.refine_pred_state(st, *cond, true);
            return Ok(());
        }
        Op::Load { buf, idx, .. } | Op::Store { buf, idx, .. } | Op::Init { buf, idx, .. } => {
            let decl = func.bufs.get(usize::from(*buf)).ok_or(())?;
            if matches!(node.op, Op::Store { .. } | Op::Init { .. })
                && matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_))
            {
                return Err(());
            }
            let di = st.domain(*idx);
            let idx_proven =
                !matches!(func.nodes[*idx].op, Op::BoundsCheck { .. }) || proven_bcs.contains(idx);
            let already_safe = !in_theta
                && idx_proven
                && if let Some(cap) = decl.known_len() {
                    di.lo >= 0 && di.hi < cap as i128
                } else {
                    di.lo >= 0
                        && slice_lens.get(buf).is_some_and(|&l| {
                            st.dbm.diff_bound(*idx, l).is_some_and(|c| c <= -1)
                                || di.hi < st.domain(l).lo
                        })
                };
            if already_safe {
                step_node_state(func, node, st, slice_lens, lv);
                return Ok(());
            }
            if !check_entry_computable_bcs(func, *idx, proven_bcs) {
                if in_theta {
                    if decl.known_len().is_none()
                        && let Some(&len_node) = slice_lens.get(buf)
                    {
                        maybe_push_bounded_iv_guard(func, st, *idx, len_node, iv_bounds, cx.atoms);
                        let dl = st.domain(len_node);
                        if resolve_iv_bound(func, *idx, iv_bounds).is_none()
                            && !matches!(
                                func.nodes.get(*idx).map(|n| &n.op),
                                Some(Op::BoundsCheck { .. })
                            )
                            && di.lo >= 0
                            && di.hi >= 0
                            && di.hi < i128::from(i64::MAX) - 1
                            && di.hi >= dl.lo
                            && dl.hi > di.hi
                        {
                            push_unique(
                                cx.atoms,
                                PrecondAtom::UpperBound {
                                    max_idx: di.hi as i64,
                                    len: LenTarget::BufSlice(*buf),
                                },
                            );
                        }
                    }
                    step_node_state(func, node, st, slice_lens, lv);
                    return Ok(());
                }
                return Err(());
            }
            let eff_idx = unwrap_proven_bc(func, *idx, proven_bcs);
            let len = if let Some(cap) = decl.known_len() {
                LenTarget::Static(cap)
            } else {
                LenTarget::BufSlice(*buf)
            };
            push_unique(cx.atoms, PrecondAtom::Bounds { idx: eff_idx, len });
        }
        Op::BoundsCheck { idx, len } => {
            let (di, dl) = (st.domain(*idx), st.domain(*len));
            if !in_theta
                && di.lo >= 0
                && (di.hi < dl.lo || st.dbm.diff_bound(*idx, *len).is_some_and(|c| c <= -1))
            {
                proven_bcs.insert(nid);
                step_node_state(func, node, st, slice_lens, lv);
                return Ok(());
            }
            if !check_entry_computable_bcs(func, *idx, proven_bcs)
                || !check_entry_computable_bcs(func, *len, proven_bcs)
            {
                if in_theta {
                    maybe_push_bounded_iv_guard(func, st, *idx, *len, iv_bounds, cx.atoms);
                    let eff_len = unwrap_proven_bc(func, *len, proven_bcs);
                    if resolve_iv_bound(func, *idx, iv_bounds).is_none()
                        && check_entry_computable(func, eff_len)
                        && di.lo >= 0
                        && di.hi >= 0
                        && di.hi < i128::from(i64::MAX) - 1
                        && di.hi >= dl.lo
                        && dl.hi > di.hi
                    {
                        push_unique(
                            cx.atoms,
                            PrecondAtom::UpperBound {
                                max_idx: di.hi as i64,
                                len: LenTarget::Node(eff_len),
                            },
                        );
                    }
                    step_node_state(func, node, st, slice_lens, lv);
                    return Ok(());
                }
                return Err(());
            }
            let eff_idx = unwrap_proven_bc(func, *idx, proven_bcs);
            let eff_len = unwrap_proven_bc(func, *len, proven_bcs);
            push_unique(
                cx.atoms,
                PrecondAtom::Bounds {
                    idx: eff_idx,
                    len: LenTarget::Node(eff_len),
                },
            );
            if in_theta
                || matches!(
                    func.nodes.get(eff_idx).map(|n| &n.op),
                    Some(Op::ConstInt(_))
                )
            {
                proven_bcs.insert(nid);
            }
        }
        Op::Div(a, b) | Op::Rem(a, b) => {
            if !check_entry_computable(func, *b) {
                if in_theta {
                    step_node_state(func, node, st, slice_lens, lv);
                    return Ok(());
                }
                return Err(());
            }
            let (da, db) = (st.domain(*a), st.domain(*b));
            let signed_risk =
                node.ty.is_signed() && da.contains(node.ty.natural_domain().lo) && db.contains(-1);
            if db.contains(0) || signed_risk {
                if signed_risk && !check_entry_computable(func, *a) {
                    push_unique(
                        cx.atoms,
                        PrecondAtom::DivisorPositive {
                            den: *b,
                            ty: node.ty,
                        },
                    );
                } else {
                    push_unique(
                        cx.atoms,
                        PrecondAtom::Divisor {
                            num: signed_risk.then_some(*a),
                            den: *b,
                            ty: node.ty,
                        },
                    );
                }
            }
        }
        Op::Shl(_, b) | Op::Shr(_, b) | Op::Ushr(_, b) => {
            if !check_entry_computable(func, *b) {
                if in_theta {
                    step_node_state(func, node, st, slice_lens, lv);
                    return Ok(());
                }
                return Err(());
            }
            let (db, w) = (st.domain(*b), node.ty.bits().max(1));
            if db.lo < 0 || db.hi >= i128::from(w) {
                push_unique(
                    cx.atoms,
                    PrecondAtom::Shift {
                        shift: *b,
                        width: w,
                    },
                );
            }
        }
        Op::Add(a, b) | Op::Sub(a, b) if node.checked_overflow && node.ty.is_int() => {
            let (is_sub, da, db, nat) = (
                matches!(node.op, Op::Sub(..)),
                st.domain(*a),
                st.domain(*b),
                node.ty.natural_domain(),
            );
            let dbm_ok = if is_sub {
                da.lo >= 0
                    && db.lo >= 0
                    && da.hi <= nat.hi
                    && st.dbm.diff_bound(*b, *a).is_some_and(|k| k <= 0)
            } else {
                db.is_const() == Some(1)
                    && da.lo >= 0
                    && slice_lens
                        .values()
                        .any(|&l| st.dbm.diff_bound(*a, l).is_some_and(|c| c <= -1))
            };
            let iv_ok = if is_sub {
                da.lo.checked_sub(db.hi).is_some_and(|v| v >= nat.lo)
                    && da.hi.checked_sub(db.lo).is_some_and(|v| v <= nat.hi)
            } else {
                da.lo.checked_add(db.lo).is_some_and(|v| v >= nat.lo)
                    && da.hi.checked_add(db.hi).is_some_and(|v| v <= nat.hi)
            };
            if !dbm_ok && !iv_ok {
                if !check_entry_computable(func, *a) || !check_entry_computable(func, *b) {
                    if in_theta {
                        step_node_state(func, node, st, slice_lens, lv);
                        return Ok(());
                    }
                    return Err(());
                }
                push_unique(
                    cx.atoms,
                    PrecondAtom::NoAddSubOverflow {
                        a: *a,
                        b: *b,
                        ty: node.ty,
                        is_sub,
                    },
                );
            }
        }
        Op::Neg(a) | Op::Abs(a) if node.checked_overflow && node.ty.is_signed() => {
            if st.domain(*a).contains(node.ty.natural_domain().lo) {
                if !check_entry_computable(func, *a) {
                    if in_theta {
                        step_node_state(func, node, st, slice_lens, lv);
                        return Ok(());
                    }
                    return Err(());
                }
                push_unique(
                    cx.atoms,
                    PrecondAtom::NotMin {
                        val: *a,
                        ty: node.ty,
                    },
                );
            }
        }
        Op::Mul(a, b) if node.checked_overflow && node.ty.is_int() => {
            let (da, db, nat) = (st.domain(*a), st.domain(*b), node.ty.natural_domain());
            let safe = [
                da.lo.checked_mul(db.lo),
                da.lo.checked_mul(db.hi),
                da.hi.checked_mul(db.lo),
                da.hi.checked_mul(db.hi),
            ]
            .into_iter()
            .all(|o| o.is_some_and(|v| v >= nat.lo && v <= nat.hi));
            if !safe {
                if !check_entry_computable(func, *a) || !check_entry_computable(func, *b) {
                    if in_theta {
                        step_node_state(func, node, st, slice_lens, lv);
                        return Ok(());
                    }
                    return Err(());
                }
                push_unique(
                    cx.atoms,
                    PrecondAtom::NoMulOverflow {
                        a: *a,
                        b: *b,
                        ty: node.ty,
                    },
                );
            }
        }
        Op::Free { .. } | Op::CheckGen { .. } => return Err(()),
        _ => {}
    }
    if let Op::Project { owner, index } = node.op
        && let Some(&dom) = gamma_joined.get(&(owner, index))
    {
        let d = dom.meet(node.ty.natural_domain());
        st.values.insert(nid, d);
        if node.ty.is_int()
            && !node.ty.is_mem_token()
            && lv.is_dbm_relevant(nid)
            && d.lo >= i128::from(i64::MIN)
            && d.hi <= TOP_HI
        {
            let _ = st.dbm.track(nid);
            let _ = st.dbm.add_lower(nid, d.lo);
            let _ = st.dbm.add_upper(nid, d.hi);
        }
    } else {
        step_node_state(func, node, st, slice_lens, lv);
    }
    Ok(())
}
