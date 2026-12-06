//! Induction-variable canonicalization (`pending` -> `0`-init stride-`1`,
//! duplicate IV collapsing, conditional `Select` step normalization).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op};

use super::helpers::{
    ThetaSite, apply_subst, collect_bool_conjuncts, const_i64, count_uses_reachable,
    for_each_theta_site, insert_node_before, resolve_const_on_theta_entry, resolve_to_root,
};
use super::prune::{prune_dead_pure_nodes, prune_dead_theta_slots};
use super::unrotate::unrotate_slice_iter_theta;

/// Canonicalizes counted induction variables and un-rotates pre-stepped
/// iterator loops across all `Theta` sites.
pub(super) fn canonicalize_counted_ivs(func: &mut Function, protected: &BTreeSet<NodeId>) -> usize {
    let mut edits = 0usize;
    edits += for_each_theta_site(func, protected, false, false, unrotate_slice_iter_theta);
    edits += for_each_theta_site(func, protected, false, false, canonicalize_pending_iv);
    edits += for_each_theta_site(func, protected, false, false, collapse_duplicate_ivs);
    edits += for_each_theta_site(func, protected, false, false, normalize_select_iv_step);
    edits += for_each_theta_site(func, protected, false, false, collapse_min_exit_condition);
    edits
}

pub(super) fn match_step_plus_one(
    func: &Function,
    nid: NodeId,
    arg: NodeId,
) -> Option<(Option<NodeId>, NodeId)> {
    match func.nodes.get(nid)?.op {
        Op::Add(a, b)
            if (a == arg && const_i64(func, b) == Some(1))
                || (b == arg && const_i64(func, a) == Some(1)) =>
        {
            Some((None, nid))
        }
        Op::Select { cond, t_val, f_val } if f_val == arg => {
            if let Op::Add(a, b) = func.nodes.get(t_val)?.op
                && ((a == arg && const_i64(func, b) == Some(1))
                    || (b == arg && const_i64(func, a) == Some(1)))
            {
                return Some((Some(cond), t_val));
            }
            None
        }
        _ => None,
    }
}

pub(super) fn extract_lt_cmp(func: &Function, nid: NodeId) -> Option<(NodeId, NodeId)> {
    match func.nodes.get(nid)?.op {
        Op::Cmp(CmpKind::Ult, l, r) | Op::Cmp(CmpKind::Lt, l, r) => Some((l, r)),
        Op::Cmp(CmpKind::Ugt, l, r) | Op::Cmp(CmpKind::Gt, l, r) => Some((r, l)),
        _ => None,
    }
}

pub(super) fn find_tail_cmp_in_cont(
    func: &Function,
    cont: NodeId,
    tb_pending: NodeId,
) -> Option<(NodeId, NodeId)> {
    let mut stack = vec![cont];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || seen.len() > 8 {
            continue;
        }
        match func.nodes.get(nid)?.op {
            Op::BitAnd(a, b) if func.nodes[nid].ty == ElemTy::Bool => {
                stack.push(b);
                stack.push(a);
            }
            _ => {
                if let Some((lhs, rhs)) = extract_lt_cmp(func, nid)
                    && lhs == tb_pending
                {
                    return Some((nid, rhs));
                }
            }
        }
    }
    None
}

pub(super) fn gamma_slot_is_live_outside(
    func: &Function,
    site: &ThetaSite,
    theta_slot: usize,
    uses: &[usize],
) -> bool {
    let theta_parent = func.nodes[site.theta_node].region;
    let mut proj_id = None;
    for &nid in &func.regions[theta_parent].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == site.theta_node
            && index == theta_slot
        {
            proj_id = Some(nid);
            break;
        }
    }
    let Some(pid) = proj_id else {
        return false;
    };
    if let Some(br1) = site.br1
        && let Some(gid) = site.outer_gamma
    {
        if uses[pid] == 0 {
            return false;
        }
        let mut br1_out_slots = Vec::new();
        for (gs, &r) in func.regions[br1].results.iter().enumerate() {
            if r == pid {
                br1_out_slots.push(gs);
            }
        }
        if br1_out_slots.len() != uses[pid] {
            return true;
        }
        for &nid in &func.regions[func.root_region].nodes {
            if let Op::Project { owner, index } = func.nodes[nid].op
                && owner == gid
                && br1_out_slots.contains(&index)
                && uses[nid] > 0
            {
                return true;
            }
        }
        return false;
    }
    uses[pid] > 0
}

fn canonicalize_pending_iv(
    func: &mut Function,
    site: &ThetaSite,
    protected: &BTreeSet<NodeId>,
) -> usize {
    let tb = site.theta_body;
    let uses = count_uses_reachable(func);
    let nslots = site.theta_inputs.len();
    let mut edits = 0usize;

    for cur_slot in 0..nslots {
        let tb_cur = func.regions[tb].arguments[cur_slot];
        if func.nodes[tb_cur].ty != ElemTy::U64
            || resolve_const_on_theta_entry(func, site, tb_cur) != Some(0)
        {
            continue;
        }
        let tb_pend = func.regions[tb].results[cur_slot + 1];
        let Op::RegionArg {
            region,
            index: pend_slot,
        } = func.nodes[tb_pend].op
        else {
            continue;
        };
        if region != tb || pend_slot == cur_slot {
            continue;
        }
        if resolve_const_on_theta_entry(func, site, tb_pend) != Some(1) {
            continue;
        }
        if match_step_plus_one(func, func.regions[tb].results[pend_slot + 1], tb_pend).is_none() {
            continue;
        }
        if gamma_slot_is_live_outside(func, site, pend_slot, &uses) || protected.contains(&tb_pend)
        {
            continue;
        }

        let first = func.regions[tb].nodes.first().copied();
        let one = insert_node_before(func, tb, ElemTy::U64, Op::ConstInt(1), first);
        let next_cur = insert_node_before(func, tb, ElemTy::U64, Op::Add(tb_cur, one), first);
        let mut subst = BTreeMap::new();
        subst.insert(tb_pend, next_cur);
        edits += apply_subst(func, &subst);
        func.regions[tb].results[cur_slot + 1] = next_cur;
        func.regions[tb].results[pend_slot + 1] = tb_pend;
        edits += 1;
        break;
    }

    if edits > 0 {
        edits += prune_dead_theta_slots(func, site.theta_node, tb);
        edits += prune_dead_pure_nodes(func, protected);
    }
    edits
}

fn collapse_duplicate_ivs(
    func: &mut Function,
    site: &ThetaSite,
    protected: &BTreeSet<NodeId>,
) -> usize {
    let tb = site.theta_body;
    let uses = count_uses_reachable(func);
    let nslots = site.theta_inputs.len();
    let mut subst = BTreeMap::new();
    let mut changed = 0usize;

    // 1. Merge slots with identical entry value and identical next-iteration result.
    for s1 in 0..nslots {
        let a1 = func.regions[tb].arguments[s1];
        if func.nodes[a1].ty.is_mem_token() {
            continue;
        }
        let r1 = func.regions[tb].results[s1 + 1];
        let c1 = resolve_const_on_theta_entry(func, site, a1);
        let root1 = resolve_to_root(func, site, a1);
        if c1.is_none() && root1.is_none() {
            continue;
        }
        for s2 in (s1 + 1)..nslots {
            let a2 = func.regions[tb].arguments[s2];
            if func.nodes[a2].ty != func.nodes[a1].ty {
                continue;
            }
            let r2 = func.regions[tb].results[s2 + 1];
            let same_init = (c1.is_some() && resolve_const_on_theta_entry(func, site, a2) == c1)
                || (root1.is_some() && resolve_to_root(func, site, a2) == root1);
            if !same_init || r2 != r1 {
                continue;
            }
            let (keep, drop) = if uses[a1] == 0 && uses[a2] > 0 {
                (s2, s1)
            } else {
                (s1, s2)
            };
            let keep_arg = func.regions[tb].arguments[keep];
            let drop_arg = func.regions[tb].arguments[drop];
            if !protected.contains(&drop_arg)
                && !gamma_slot_is_live_outside(func, site, drop, &uses)
            {
                subst.insert(drop_arg, keep_arg);
                func.regions[tb].results[drop + 1] = drop_arg;
                changed += 1;
            }
        }
    }

    // 2. Merge distinct 0-init stride-1 IV slots (`Add(tb_arg, 1)`).
    let mut zero_ivs = Vec::new();
    for s in 0..nslots {
        let arg = func.regions[tb].arguments[s];
        let res = func.regions[tb].results[s + 1];
        if res != arg
            && func.nodes[arg].ty == ElemTy::U64
            && resolve_const_on_theta_entry(func, site, arg) == Some(0)
            && match_step_plus_one(func, res, arg).is_some()
        {
            zero_ivs.push(s);
        }
    }
    if zero_ivs.len() >= 2 {
        let primary = zero_ivs[0];
        let primary_arg = func.regions[tb].arguments[primary];
        for &dup in zero_ivs.iter().skip(1) {
            let dup_arg = func.regions[tb].arguments[dup];
            if protected.contains(&dup_arg) || gamma_slot_is_live_outside(func, site, dup, &uses) {
                continue;
            }
            subst.insert(dup_arg, primary_arg);
            func.regions[tb].results[dup + 1] = dup_arg;
            changed += 1;
        }
    }

    if changed == 0 {
        return 0;
    }
    let mut edits = apply_subst(func, &subst);
    edits += changed;
    edits += prune_dead_theta_slots(func, site.theta_node, tb);
    edits += prune_dead_pure_nodes(func, protected);
    edits
}

fn normalize_select_iv_step(
    func: &mut Function,
    site: &ThetaSite,
    _protected: &BTreeSet<NodeId>,
) -> usize {
    let tb = site.theta_body;
    let uses = count_uses_reachable(func);
    let cont = func.regions[tb].results[0];
    let mut edits = 0usize;
    for s in 0..site.theta_inputs.len() {
        let arg = func.regions[tb].arguments[s];
        let res = func.regions[tb].results[s + 1];
        if resolve_const_on_theta_entry(func, site, arg) != Some(0) {
            continue;
        }
        if let Some((Some(sel_cond), add_node)) = match_step_plus_one(func, res, arg)
            && (sel_cond == cont || extract_lt_cmp(func, cont).is_some())
            && !gamma_slot_is_live_outside(func, site, s, &uses)
        {
            func.regions[tb].results[s + 1] = add_node;
            edits += 1;
        }
    }
    edits
}

fn collapse_min_exit_condition(
    func: &mut Function,
    site: &ThetaSite,
    _protected: &BTreeSet<NodeId>,
) -> usize {
    let tb = site.theta_body;
    let cont = func.regions[tb].results[0];
    if !func
        .nodes
        .get(cont)
        .is_some_and(|n| n.ty == ElemTy::Bool && matches!(n.op, Op::BitAnd(..)))
    {
        return 0;
    }

    let mut conjuncts = Vec::new();
    collect_bool_conjuncts(func, cont, &mut conjuncts);
    if conjuncts.len() < 2 {
        return 0;
    }

    let mut zero_nexts = Vec::new();
    for s in 0..site.theta_inputs.len() {
        let arg = func.regions[tb].arguments[s];
        let res = func.regions[tb].results[s + 1];
        if func.nodes[arg].ty == ElemTy::U64
            && resolve_const_on_theta_entry(func, site, arg) == Some(0)
            && match_step_plus_one(func, res, arg) == Some((None, res))
        {
            zero_nexts.push(res);
        }
    }

    for next_i in zero_nexts {
        let mut lt_bounds: Vec<(NodeId, NodeId)> = Vec::new();
        let mut others = Vec::new();
        for &c in &conjuncts {
            if let Some((lhs, rhs)) = extract_lt_cmp(func, c)
                && lhs == next_i
                && func.nodes[rhs].ty == ElemTy::U64
                && let Some(rb) = resolve_to_root(func, site, rhs)
                && matches!(func.nodes[rb].op, Op::SliceLen(_))
            {
                lt_bounds.push((rhs, rb));
            } else {
                others.push(c);
            }
        }
        if lt_bounds.len() < 2 {
            continue;
        }
        let mut root_bounds = Vec::new();
        for &(_, rb) in &lt_bounds {
            if !root_bounds.contains(&rb) {
                root_bounds.push(rb);
            }
        }
        let min_tb = if root_bounds.len() == 1 {
            lt_bounds[0].0
        } else {
            let anchor = Some(site.outer_gamma.unwrap_or(site.theta_node));
            let mut min_root = root_bounds[0];
            for &rb in &root_bounds[1..] {
                min_root = insert_node_before(
                    func,
                    func.root_region,
                    ElemTy::U64,
                    Op::Min(min_root, rb),
                    anchor,
                );
            }
            let theta_in = if let Some(gid) = site.outer_gamma {
                let (Some(br0), Some(br1)) = (site.br0, site.br1) else {
                    return 0;
                };
                let _br0_arg = func.add_region_arg(br0, ElemTy::U64, None);
                let br1_arg = func.add_region_arg(br1, ElemTy::U64, None);
                if let Op::Gamma { inputs, .. } = &mut func.nodes[gid].op {
                    inputs.push(min_root);
                }
                br1_arg
            } else {
                min_root
            };
            let tb_min = func.add_region_arg(tb, ElemTy::U64, None);
            func.regions[tb].results.push(tb_min);
            if let Op::Theta {
                inputs, output_tys, ..
            } = &mut func.nodes[site.theta_node].op
            {
                inputs.push(theta_in);
                output_tys.push(ElemTy::U64);
            }
            tb_min
        };
        let min_cmp = insert_node_before(
            func,
            tb,
            ElemTy::Bool,
            Op::Cmp(CmpKind::Ult, next_i, min_tb),
            None,
        );
        let mut new_cont = min_cmp;
        for other in others {
            new_cont =
                insert_node_before(func, tb, ElemTy::Bool, Op::BitAnd(new_cont, other), None);
        }
        func.regions[tb].results[0] = new_cont;
        return 1;
    }
    0
}
