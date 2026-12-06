//! Rewrites side-effect-free early-exit `stayed` / `__ret_flag` first-match
//! byte scans into canonical `BytePredScan` (`Select` over `0..bound`) when
//! `fallback >= bound` is structurally proven.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op};

use super::guard_elide::{bound_le_slice_len, extract_proven_iv};
use super::helpers::{
    ThetaSite, apply_subst, const_i64, count_uses_reachable, for_each_theta_site,
    insert_node_before, region_has_side_effects, resolve_const_on_theta_entry, resolve_to_root,
};
use super::prune::{prune_dead_pure_nodes, prune_dead_theta_slots};

/// Rewrites eligible early-exit first-match scans into canonical `BytePredScan`.
pub(super) fn normalize_early_exit_scans(
    func: &mut Function,
    protected: &BTreeSet<NodeId>,
) -> usize {
    for_each_theta_site(func, protected, false, false, rewrite_site_early_exit)
}

/// Proves `fallback >= bound` structurally in `root_region`.
fn fallback_ge_bound(func: &Function, fallback: NodeId, bound: NodeId) -> bool {
    if fallback == bound {
        return true;
    }
    let mut bstack = vec![bound];
    let mut bseen = BTreeSet::new();
    while let Some(cur) = bstack.pop() {
        if !bseen.insert(cur) || bseen.len() > 16 {
            continue;
        }
        if cur == fallback {
            return true;
        }
        if let Op::Min(a, b) = func.nodes[cur].op {
            bstack.push(b);
            bstack.push(a);
        }
    }
    if let (Some(fc), Some(bc)) = (const_i64(func, fallback), const_i64(func, bound))
        && fc >= 0
        && bc >= 0
        && (fc as u64) >= (bc as u64)
    {
        return true;
    }
    false
}

fn find_gamma_proj_for_theta_slot(
    func: &Function,
    site: &ThetaSite,
    theta_slot: usize,
) -> Option<(usize, NodeId)> {
    let gid = site.outer_gamma?;
    let br1 = site.br1?;
    let parent = func.nodes[site.theta_node].region;
    let theta_proj = func.regions[parent].nodes.iter().copied().find(|&nid| {
        matches!(func.nodes[nid].op, Op::Project { owner, index } if owner == site.theta_node && index == theta_slot)
    })?;
    let gs = func.regions[br1]
        .results
        .iter()
        .position(|&r| r == theta_proj)?;
    let gamma_proj = func.regions[func.root_region].nodes.iter().copied().find(|&nid| {
        matches!(func.nodes[nid].op, Op::Project { owner, index } if owner == gid && index == gs)
    })?;
    Some((gs, gamma_proj))
}

fn match_bool_select(
    func: &Function,
    nid: NodeId,
    want_true: i64,
    want_false: i64,
    tb_self: NodeId,
) -> Option<NodeId> {
    let Op::Select { cond, t_val, f_val } = func.nodes.get(nid)?.op else {
        return None;
    };
    let ok_t = const_i64(func, t_val) == Some(want_true);
    let ok_f = const_i64(func, f_val) == Some(want_false) || f_val == tb_self;
    (ok_t && ok_f).then_some(cond)
}

fn match_eq_load_cond(func: &Function, cond: NodeId, tb_i: NodeId) -> Option<(NodeId, u8)> {
    let Op::Cmp(CmpKind::Eq, l, r) = func.nodes.get(cond)?.op else {
        return None;
    };
    let check_side = |n: NodeId| -> Option<u8> {
        let Op::Load { buf, idx, .. } = func.nodes.get(n)?.op else {
            return None;
        };
        let base_idx = match func.nodes.get(idx)?.op {
            Op::BoundsCheck { idx: inner, .. } => inner,
            _ => idx,
        };
        (base_idx == tb_i).then_some(buf)
    };
    if let Some(buf) = check_side(l) {
        Some((cond, buf))
    } else if let Some(buf) = check_side(r) {
        Some((cond, buf))
    } else {
        None
    }
}

fn match_root_exit_select(
    func: &Function,
    out_flag: NodeId,
    out_ret: NodeId,
    is_exit_one: bool,
) -> Option<(NodeId, NodeId)> {
    for &nid in &func.regions[func.root_region].nodes {
        let Op::Select { cond, t_val, f_val } = func.nodes[nid].op else {
            continue;
        };
        if is_exit_one && cond == out_flag && t_val == out_ret {
            return Some((nid, f_val));
        }
        if !is_exit_one && cond == out_flag && f_val == out_ret {
            return Some((nid, t_val));
        }
    }
    None
}

fn rewrite_site_early_exit(
    func: &mut Function,
    site: &ThetaSite,
    protected: &BTreeSet<NodeId>,
) -> usize {
    let Some(outer_gid) = site.outer_gamma else {
        return 0;
    };
    let Some(br0) = site.br0 else {
        return 0;
    };
    let tb = site.theta_body;
    if region_has_side_effects(func, tb) {
        return 0;
    }
    let Some(iv) = extract_proven_iv(func, site) else {
        return 0;
    };
    let cont = func.regions[tb].results[0];
    let Op::BitAnd(ca, cb) = func.nodes[cont].op else {
        return 0;
    };

    let (stay_term, tail_cmp, bound_root) = [(&ca, &cb), (&cb, &ca)]
        .into_iter()
        .find_map(|(&st, &tc)| {
            if let Op::Cmp(CmpKind::Ult, l, r) = func.nodes[tc].op
                && l == iv.next_i
                && let Some(rb) = resolve_to_root(func, site, r)
                && iv.root_bounds.contains(&rb)
            {
                Some((st, tc, rb))
            } else {
                None
            }
        })
        .unwrap_or((usize::MAX, usize::MAX, usize::MAX));
    if stay_term == usize::MAX {
        return 0;
    }

    let (flag_pred_node, is_exit_one) = match func.nodes[stay_term].op {
        Op::Cmp(CmpKind::Eq, l, r) if const_i64(func, r) == Some(0) => (l, true),
        Op::Cmp(CmpKind::Eq, l, r) if const_i64(func, l) == Some(0) => (r, true),
        Op::BitNot(x) => (x, true),
        _ => (stay_term, false),
    };

    let uses = count_uses_reachable(func);
    let mut flag_slots = Vec::new();
    let mut ret_candidate = None;

    for slot in 0..site.theta_inputs.len() {
        let arg = func.regions[tb].arguments[slot];
        let res = func.regions[tb].results[slot + 1];
        if res == arg || arg == iv.tb_i || func.nodes[arg].ty.is_mem_token() {
            continue;
        }
        if is_exit_one
            && resolve_const_on_theta_entry(func, site, arg) == Some(0)
            && let Some(mc) = match_bool_select(func, res, 1, 0, arg)
        {
            flag_slots.push((slot, res, mc));
        } else if !is_exit_one
            && resolve_const_on_theta_entry(func, site, arg) == Some(1)
            && let Some(mc) = match_bool_select(func, res, 0, 1, arg)
        {
            flag_slots.push((slot, res, mc));
        } else if let Op::Select { cond, t_val, f_val } = func.nodes[res].op
            && t_val == iv.tb_i
            && f_val == arg
        {
            ret_candidate = Some((slot, cond));
        }
    }

    let Some((ret_slot, match_cond)) = ret_candidate else {
        return 0;
    };
    let Some((_, buf)) = match_eq_load_cond(func, match_cond, iv.tb_i) else {
        return 0;
    };
    if !bound_le_slice_len(func, site, bound_root, buf) {
        return 0;
    }
    if flag_slots.is_empty()
        || !flag_slots
            .iter()
            .any(|&(_, res, mc)| res == flag_pred_node && mc == match_cond)
        || !flag_slots.iter().all(|&(_, _, mc)| mc == match_cond)
    {
        return 0;
    }

    let Some((gamma_ret_slot, out_ret)) = find_gamma_proj_for_theta_slot(func, site, ret_slot)
    else {
        return 0;
    };
    let Some(gamma_ret_in_slot) = site
        .gamma_args
        .iter()
        .position(|&ga| ga == site.theta_inputs[ret_slot])
    else {
        return 0;
    };
    // br0 must pass ret_slot through unchanged (returns fallback when 0 >= bound).
    if func.regions[br0].results[gamma_ret_slot] != func.regions[br0].arguments[gamma_ret_in_slot] {
        return 0;
    }

    let mut matched_root_sel = None;
    for &(fslot, _, _) in &flag_slots {
        if let Some((gamma_flag_slot, out_flag)) = find_gamma_proj_for_theta_slot(func, site, fslot)
            && let Some((sel_nid, fallback)) =
                match_root_exit_select(func, out_flag, out_ret, is_exit_one)
        {
            let br0_ok = if is_exit_one {
                const_i64(func, func.regions[br0].results[gamma_flag_slot]) == Some(0)
                    || func.regions[br0]
                        .arguments
                        .iter()
                        .position(|&a| a == func.regions[br0].results[gamma_flag_slot])
                        .is_some_and(|gi| const_i64(func, site.gamma_inputs[gi]) == Some(0))
            } else {
                const_i64(func, func.regions[br0].results[gamma_flag_slot]) == Some(1)
            };
            if br0_ok && uses[out_flag] == 1 && uses[out_ret] == 1 && !protected.contains(&sel_nid)
            {
                matched_root_sel = Some((sel_nid, fallback));
                break;
            }
        }
    }
    let Some((sel_nid, fallback)) = matched_root_sel else {
        return 0;
    };
    if !fallback_ge_bound(func, fallback, bound_root) {
        return 0;
    }

    // Rewrite into canonical BytePredScan: found_init = fallback,
    // next_found = Select(BitAnd(match_cond, Cmp(Eq, tb_found, fallback)), tb_i, tb_found).
    if let Op::Gamma { inputs, .. } = &mut func.nodes[outer_gid].op {
        inputs[gamma_ret_in_slot] = fallback;
    }
    let tb_found = func.regions[tb].arguments[ret_slot];
    let not_yet = insert_node_before(
        func,
        tb,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Eq, tb_found, fallback),
        Some(tail_cmp),
    );
    let first_match = insert_node_before(
        func,
        tb,
        ElemTy::Bool,
        Op::BitAnd(match_cond, not_yet),
        Some(tail_cmp),
    );
    let next_found = insert_node_before(
        func,
        tb,
        func.nodes[tb_found].ty,
        Op::Select {
            cond: first_match,
            t_val: iv.tb_i,
            f_val: tb_found,
        },
        Some(tail_cmp),
    );
    func.regions[tb].results[0] = tail_cmp;
    func.regions[tb].results[ret_slot + 1] = next_found;
    for &(fslot, _, _) in &flag_slots {
        let farg = func.regions[tb].arguments[fslot];
        func.regions[tb].results[fslot + 1] = farg;
    }

    let mut subst = BTreeMap::new();
    subst.insert(sel_nid, out_ret);
    let mut edits = apply_subst(func, &subst) + 1;
    edits += prune_dead_theta_slots(func, site.theta_node, tb);
    edits += prune_dead_pure_nodes(func, protected);
    edits
}
