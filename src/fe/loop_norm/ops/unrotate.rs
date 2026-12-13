//! Un-rotation of pre-stepped `SliceIter` / `EnumerateIter` RVSDG `Theta` loops
//! (moving prefetch `0`-load and tail `pending < bound` load into a single
//! `0`-init stride-`1` loop body).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::helpers::{
    ThetaSite, apply_subst, collect_bool_conjuncts, const_i64, count_uses_reachable,
    insert_node_before, region_has_effects, region_has_side_effects, resolve_const_on_theta_entry,
    resolve_to_root,
};
use super::iv_canon::{
    extract_lt_cmp, find_tail_cmp_in_cont, gamma_slot_is_live_outside, match_step_plus_one,
};
use super::prune::{prune_dead_pure_nodes, prune_dead_theta_slots};

struct PrefetchMatch {
    pre_gamma: NodeId,
    orig_mem: NodeId,
    buf: u8,
}

fn match_prefetch_gamma(
    func: &Function,
    outer_pred: NodeId,
    gamma_item_in: NodeId,
    gamma_mem_in: NodeId,
    uses: &[usize],
) -> Option<PrefetchMatch> {
    let Op::Project {
        owner: g_item,
        index: item_idx,
    } = func.nodes.get(gamma_item_in)?.op
    else {
        return None;
    };
    let Op::Project {
        owner: g_mem,
        index: mem_idx,
    } = func.nodes.get(gamma_mem_in)?.op
    else {
        return None;
    };
    if g_item != g_mem || item_idx == mem_idx || uses[gamma_item_in] != 1 || uses[gamma_mem_in] != 1
    {
        return None;
    }
    let Op::Gamma {
        pred,
        inputs,
        branches,
        output_tys,
    } = &func.nodes.get(g_item)?.op
    else {
        return None;
    };
    if *pred != outer_pred || branches.len() != 2 || output_tys.len() != 2 {
        return None;
    }
    let br0 = branches[0];
    let br1 = branches[1];
    if region_has_side_effects(func, br0) || region_has_side_effects(func, br1) {
        return None;
    }
    let br1_reg = &func.regions[br1];
    let mut load_buf = None;
    for &bn in &br1_reg.nodes {
        match func.nodes[bn].op {
            Op::BoundsCheck { idx, .. } => {
                let is_zero = const_i64(func, idx) == Some(0)
                    || matches!(
                        func.nodes[idx].op,
                        Op::RegionArg { index, .. } if const_i64(func, inputs[index]) == Some(0)
                    );
                if !is_zero {
                    return None;
                }
            }
            Op::Load { buf, .. } => {
                if load_buf.is_some() {
                    return None;
                }
                load_buf = Some(buf);
            }
            _ => return None,
        }
    }
    let buf = load_buf?;
    let mem_res = br1_reg.results[mem_idx];
    let Op::RegionArg {
        region,
        index: mem_arg_idx,
    } = func.nodes[mem_res].op
    else {
        return None;
    };
    if region != br1 {
        return None;
    }
    Some(PrefetchMatch {
        pre_gamma: g_item,
        orig_mem: inputs[mem_arg_idx],
        buf,
    })
}

struct TailLoadMatch {
    tail_gamma: NodeId,
    tail_item_proj: NodeId,
    tail_mem_proj: NodeId,
    tail_mem_in: NodeId,
    buf: u8,
    elem_ty: ElemTy,
    bc_len_in_body: NodeId,
}

fn match_tail_load_gamma(
    func: &Function,
    tb: RegionId,
    tail_cmp: NodeId,
    tb_pending: NodeId,
    expected_buf: u8,
) -> Option<TailLoadMatch> {
    for &nid in &func.regions[tb].nodes {
        let Op::Gamma {
            pred,
            inputs,
            branches,
            output_tys,
        } = &func.nodes[nid].op
        else {
            continue;
        };
        if *pred != tail_cmp || branches.len() != 2 || output_tys.len() != 2 {
            continue;
        }
        let (br0, br1) = (branches[0], branches[1]);
        if region_has_side_effects(func, br0) || region_has_side_effects(func, br1) {
            continue;
        }
        if func.regions[br0]
            .nodes
            .iter()
            .any(|&n| matches!(func.nodes[n].op, Op::Load { .. }))
        {
            continue;
        }
        let br1_reg = &func.regions[br1];
        let mut bc_node = None;
        let mut load_node = None;
        let mut ok = true;
        for &bn in &br1_reg.nodes {
            match func.nodes[bn].op {
                Op::BoundsCheck { idx, len } => {
                    let idx_ok = matches!(
                        func.nodes[idx].op,
                        Op::RegionArg { region, index } if region == br1 && inputs[index] == tb_pending
                    );
                    if !idx_ok || bc_node.is_some() {
                        ok = false;
                        break;
                    }
                    bc_node = Some((bn, len));
                }
                Op::Load { mem, buf, idx } => {
                    if buf != expected_buf || load_node.is_some() {
                        ok = false;
                        break;
                    }
                    load_node = Some((bn, mem, idx));
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            continue;
        }
        let (Some((bc_id, br1_len)), Some((ld_id, br1_mem, ld_idx))) = (bc_node, load_node) else {
            continue;
        };
        if ld_idx != bc_id || br1_reg.results[0] != ld_id || br1_reg.results[1] != br1_mem {
            continue;
        }
        let Op::RegionArg {
            region: mr,
            index: mem_in_idx,
        } = func.nodes[br1_mem].op
        else {
            continue;
        };
        let Op::RegionArg {
            region: lr,
            index: len_in_idx,
        } = func.nodes[br1_len].op
        else {
            continue;
        };
        if mr != br1 || lr != br1 {
            continue;
        }
        let mut item_proj = None;
        let mut mem_proj = None;
        for &pn in &func.regions[tb].nodes {
            if let Op::Project { owner, index } = func.nodes[pn].op
                && owner == nid
            {
                if index == 0 {
                    item_proj = Some(pn);
                } else if index == 1 {
                    mem_proj = Some(pn);
                }
            }
        }
        let (Some(tip), Some(tmp)) = (item_proj, mem_proj) else {
            continue;
        };
        return Some(TailLoadMatch {
            tail_gamma: nid,
            tail_item_proj: tip,
            tail_mem_proj: tmp,
            tail_mem_in: inputs[mem_in_idx],
            buf: expected_buf,
            elem_ty: func.nodes[ld_id].ty,
            bc_len_in_body: inputs[len_in_idx],
        });
    }
    None
}

fn min_root_contains(func: &Function, root: NodeId, target: NodeId, depth: usize) -> bool {
    if root == target {
        return true;
    }
    if depth >= 8 {
        return false;
    }
    matches!(
        func.nodes.get(root).map(|n| &n.op),
        Some(Op::Min(a, b))
            if min_root_contains(func, *a, target, depth + 1)
                || min_root_contains(func, *b, target, depth + 1)
    )
}

fn cont_implies_lt_root(
    func: &Function,
    site: &ThetaSite,
    cont: NodeId,
    next_i: NodeId,
    bound_root: NodeId,
) -> bool {
    let mut stack = vec![cont];
    let mut seen = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) || seen.len() > 16 {
            continue;
        }
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        if node.ty == ElemTy::Bool
            && let Op::BitAnd(a, b) = node.op
        {
            stack.push(b);
            stack.push(a);
            continue;
        }
        if let Some((lhs, rhs)) = extract_lt_cmp(func, nid)
            && lhs == next_i
            && let Some(rb) = resolve_to_root(func, site, rhs)
            && min_root_contains(func, rb, bound_root, 0)
        {
            return true;
        }
    }
    false
}

fn insert_unrotated_load(
    func: &mut Function,
    site: &ThetaSite,
    tb: RegionId,
    load_idx: NodeId,
    tail: &TailLoadMatch,
) -> NodeId {
    let tb_first = func.regions[tb].nodes.first().copied();
    let bc_len = resolve_to_root(func, site, tail.bc_len_in_body)
        .filter(|&r| matches!(func.nodes[r].op, Op::SliceLen(b) if b == tail.buf))
        .unwrap_or(tail.bc_len_in_body);
    let mem_slot = (0..site.theta_inputs.len())
        .find(|&s| func.nodes[func.regions[tb].arguments[s]].ty.is_mem_token())
        .unwrap_or(0);
    let tb_mem = func.regions[tb].arguments[mem_slot];
    let bc = insert_node_before(
        func,
        tb,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: load_idx,
            len: bc_len,
        },
        tb_first,
    );
    let ld = insert_node_before(
        func,
        tb,
        tail.elem_ty,
        Op::Load {
            mem: tb_mem,
            buf: tail.buf,
            idx: bc,
        },
        tb_first,
    );
    func.bind_proof_guard(tb, ld, bc);
    ld
}

fn try_unrotate_zero_iv_tail_gamma(
    func: &mut Function,
    site: &ThetaSite,
    protected: &BTreeSet<NodeId>,
    outer_gid: NodeId,
    zero_lt_preds: &[(NodeId, NodeId)],
    mem_slot: usize,
    gamma_mem_slot: usize,
    uses: &[usize],
) -> usize {
    let tb = site.theta_body;
    let breg = &func.regions[tb];
    let cont = breg.results[0];
    let mut found = None;

    for i_slot in 0..site.theta_inputs.len() {
        if i_slot == mem_slot {
            continue;
        }
        let tb_i = breg.arguments[i_slot];
        if func.nodes[tb_i].ty != ElemTy::U64
            || resolve_const_on_theta_entry(func, site, tb_i) != Some(0)
        {
            continue;
        }
        let next_i = breg.results[i_slot + 1];
        if match_step_plus_one(func, next_i, tb_i) != Some((None, next_i)) {
            continue;
        }
        for &gnid in &breg.nodes {
            let Op::Gamma { pred, .. } = func.nodes[gnid].op else {
                continue;
            };
            let Some((lhs, bound_in_body)) = extract_lt_cmp(func, pred) else {
                continue;
            };
            if lhs != next_i {
                continue;
            }
            let Some(bound_root) = resolve_to_root(func, site, bound_in_body) else {
                continue;
            };
            if !cont_implies_lt_root(func, site, cont, next_i, bound_root) {
                continue;
            }
            for &(pre_pred, pred_rhs) in zero_lt_preds {
                if pred_rhs != bound_root {
                    continue;
                }
                for item_slot in 0..site.theta_inputs.len() {
                    if item_slot == i_slot || item_slot == mem_slot {
                        continue;
                    }
                    let Some(gamma_item_slot) = site
                        .gamma_args
                        .iter()
                        .position(|&ga| ga == site.theta_inputs[item_slot])
                    else {
                        continue;
                    };
                    let Some(pre) = match_prefetch_gamma(
                        func,
                        pre_pred,
                        site.gamma_inputs[gamma_item_slot],
                        site.gamma_inputs[gamma_mem_slot],
                        uses,
                    ) else {
                        continue;
                    };
                    let Some(tail) = match_tail_load_gamma(func, tb, pred, next_i, pre.buf) else {
                        continue;
                    };
                    if tail.tail_gamma != gnid {
                        continue;
                    }
                    let tb_item = breg.arguments[item_slot];
                    if breg.results[item_slot + 1] != tail.tail_item_proj
                        || breg.results[mem_slot + 1] != tail.tail_mem_proj
                        || gamma_slot_is_live_outside(func, site, item_slot, uses)
                        || protected.contains(&tail.tail_gamma)
                    {
                        continue;
                    }
                    found = Some((tb_i, item_slot, gamma_item_slot, tb_item, pre, tail));
                    break;
                }
                if found.is_some() {
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }

    let Some((tb_i, item_slot, gamma_item_slot, tb_item, pre, tail)) = found else {
        return 0;
    };
    let dummy_item = insert_node_before(
        func,
        func.root_region,
        tail.elem_ty,
        if tail.elem_ty == ElemTy::F64 {
            Op::ConstF64(0)
        } else if tail.elem_ty == ElemTy::F32 {
            Op::ConstF32(0)
        } else {
            Op::ConstInt(0)
        },
        Some(pre.pre_gamma),
    );
    if let Op::Gamma { inputs, .. } = &mut func.nodes[outer_gid].op {
        inputs[gamma_mem_slot] = pre.orig_mem;
        inputs[gamma_item_slot] = dummy_item;
    }
    let ld = insert_unrotated_load(func, site, tb, tb_i, &tail);
    let mut subst = BTreeMap::new();
    subst.insert(tb_item, ld);
    subst.insert(tail.tail_mem_proj, tail.tail_mem_in);
    let mut edits = apply_subst(func, &subst);
    func.regions[tb].results[item_slot + 1] = tb_item;
    func.regions[tb].nodes.retain(|&n| n != tail.tail_gamma);
    edits += 1;
    edits += prune_dead_theta_slots(func, site.theta_node, tb);
    edits += prune_dead_pure_nodes(func, protected);
    edits
}

pub(super) fn unrotate_slice_iter_theta(
    func: &mut Function,
    site: &ThetaSite,
    protected: &BTreeSet<NodeId>,
) -> usize {
    let Some(outer_gid) = site.outer_gamma else {
        return 0;
    };
    let Some(outer_pred) = site.outer_pred else {
        return 0;
    };
    let tb = site.theta_body;
    if region_has_effects(func, tb, true) {
        return 0;
    }
    let mut outer_conjuncts = Vec::new();
    collect_bool_conjuncts(func, outer_pred, &mut outer_conjuncts);
    let mut zero_lt_preds = Vec::new();
    for c in outer_conjuncts {
        if let Some((pred_lhs, pred_rhs)) = extract_lt_cmp(func, c)
            && const_i64(func, pred_lhs) == Some(0)
        {
            zero_lt_preds.push((c, pred_rhs));
        }
    }
    if zero_lt_preds.is_empty() {
        return 0;
    }

    let uses = count_uses_reachable(func);
    let mem_slot = (0..site.theta_inputs.len())
        .find(|&s| func.nodes[func.regions[tb].arguments[s]].ty.is_mem_token());
    let Some(mem_slot) = mem_slot else {
        return 0;
    };
    let Some(gamma_mem_slot) = site
        .gamma_args
        .iter()
        .position(|&ga| ga == site.theta_inputs[mem_slot])
    else {
        return 0;
    };

    let mut matched = None;
    for pend_slot in 0..site.theta_inputs.len() {
        let breg = &func.regions[tb];
        let cont = breg.results[0];
        let tb_pending = breg.arguments[pend_slot];
        if resolve_const_on_theta_entry(func, site, tb_pending) != Some(1) {
            continue;
        }
        let Some((tail_cmp, bound_in_body)) = find_tail_cmp_in_cont(func, cont, tb_pending) else {
            continue;
        };
        let Some(bound_root) = resolve_to_root(func, site, bound_in_body) else {
            continue;
        };
        let Some((sel_cond_opt, step_add)) =
            match_step_plus_one(func, breg.results[pend_slot + 1], tb_pending)
        else {
            continue;
        };
        let step_res = breg.results[pend_slot + 1];
        if uses[step_res] != 1 || (sel_cond_opt.is_some() && uses[step_add] != 1) {
            continue;
        }
        let step_pend_uses = if sel_cond_opt.is_some() { 2 } else { 1 };
        let Some(gamma_pend_slot) = site
            .gamma_args
            .iter()
            .position(|&ga| ga == site.theta_inputs[pend_slot])
        else {
            continue;
        };
        if gamma_slot_is_live_outside(func, site, pend_slot, &uses) {
            continue;
        }
        let mut cur_slots = Vec::new();
        for s in 0..site.theta_inputs.len() {
            if s == pend_slot || s == mem_slot {
                continue;
            }
            let arg = breg.arguments[s];
            if breg.results[s + 1] == tb_pending
                && resolve_const_on_theta_entry(func, site, arg) == Some(0)
                && !gamma_slot_is_live_outside(func, site, s, &uses)
            {
                cur_slots.push(s);
            }
        }
        for &(pre_pred, pred_rhs) in &zero_lt_preds {
            if pred_rhs != bound_root {
                continue;
            }
            for item_slot in 0..site.theta_inputs.len() {
                if item_slot == pend_slot || item_slot == mem_slot || cur_slots.contains(&item_slot)
                {
                    continue;
                }
                let Some(gamma_item_slot) = site
                    .gamma_args
                    .iter()
                    .position(|&ga| ga == site.theta_inputs[item_slot])
                else {
                    continue;
                };
                let Some(pre) = match_prefetch_gamma(
                    func,
                    pre_pred,
                    site.gamma_inputs[gamma_item_slot],
                    site.gamma_inputs[gamma_mem_slot],
                    &uses,
                ) else {
                    continue;
                };
                let Some(tail) = match_tail_load_gamma(func, tb, tail_cmp, tb_pending, pre.buf)
                else {
                    continue;
                };
                let tail_gamma_uses =
                    if let Op::Gamma { inputs, .. } = &func.nodes[tail.tail_gamma].op {
                        inputs.iter().filter(|&&x| x == tb_pending).count()
                    } else {
                        0
                    };
                if uses[tb_pending] != 1 + step_pend_uses + tail_gamma_uses + cur_slots.len() {
                    continue;
                }
                let tb_item = func.regions[tb].arguments[item_slot];
                if func.regions[tb].results[item_slot + 1] != tail.tail_item_proj
                    || func.regions[tb].results[mem_slot + 1] != tail.tail_mem_proj
                    || gamma_slot_is_live_outside(func, site, item_slot, &uses)
                    || protected.contains(&tail.tail_gamma)
                {
                    continue;
                }
                matched = Some((
                    pend_slot,
                    gamma_pend_slot,
                    tb_pending,
                    tail_cmp,
                    bound_in_body,
                    item_slot,
                    gamma_item_slot,
                    tb_item,
                    cur_slots.clone(),
                    pre,
                    tail,
                ));
                break;
            }
            if matched.is_some() {
                break;
            }
        }
        if matched.is_some() {
            break;
        }
    }
    let Some((
        pend_slot,
        gamma_pend_slot,
        tb_pending,
        tail_cmp,
        bound_in_body,
        item_slot,
        gamma_item_slot,
        tb_item,
        cur_slots,
        pre,
        tail,
    )) = matched
    else {
        return try_unrotate_zero_iv_tail_gamma(
            func,
            site,
            protected,
            outer_gid,
            &zero_lt_preds,
            mem_slot,
            gamma_mem_slot,
            &uses,
        );
    };

    let root = func.root_region;
    let zero_root = insert_node_before(
        func,
        root,
        ElemTy::U64,
        Op::ConstInt(0),
        Some(pre.pre_gamma),
    );
    let dummy_item = insert_node_before(
        func,
        root,
        tail.elem_ty,
        if tail.elem_ty == ElemTy::F64 {
            Op::ConstF64(0)
        } else if tail.elem_ty == ElemTy::F32 {
            Op::ConstF32(0)
        } else {
            Op::ConstInt(0)
        },
        Some(pre.pre_gamma),
    );
    if let Op::Gamma { inputs, .. } = &mut func.nodes[outer_gid].op {
        inputs[gamma_pend_slot] = zero_root;
        inputs[gamma_mem_slot] = pre.orig_mem;
        inputs[gamma_item_slot] = dummy_item;
    }

    let tb_first = func.regions[tb].nodes.first().copied();
    let bc_len = resolve_to_root(func, site, tail.bc_len_in_body)
        .filter(|&r| matches!(func.nodes[r].op, Op::SliceLen(b) if b == tail.buf))
        .unwrap_or(tail.bc_len_in_body);
    let tb_mem = func.regions[tb].arguments[mem_slot];
    let bc = insert_node_before(
        func,
        tb,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: tb_pending,
            len: bc_len,
        },
        tb_first,
    );
    let ld = insert_node_before(
        func,
        tb,
        tail.elem_ty,
        Op::Load {
            mem: tb_mem,
            buf: tail.buf,
            idx: bc,
        },
        tb_first,
    );
    func.bind_proof_guard(tb, ld, bc);

    let one_tb = insert_node_before(func, tb, ElemTy::U64, Op::ConstInt(1), Some(tail_cmp));
    let next_i = insert_node_before(
        func,
        tb,
        ElemTy::U64,
        Op::Add(tb_pending, one_tb),
        Some(tail_cmp),
    );
    let new_tail_cmp = insert_node_before(
        func,
        tb,
        ElemTy::Bool,
        Op::Cmp(CmpKind::Ult, next_i, bound_in_body),
        Some(tail_cmp),
    );

    let mut subst = BTreeMap::new();
    subst.insert(tb_item, ld);
    subst.insert(tail_cmp, new_tail_cmp);
    subst.insert(tail.tail_mem_proj, tail.tail_mem_in);
    for cur_slot in cur_slots {
        let tb_cur = func.regions[tb].arguments[cur_slot];
        subst.insert(tb_cur, tb_pending);
        func.regions[tb].results[cur_slot + 1] = tb_cur;
    }
    let mut edits = apply_subst(func, &subst);

    func.regions[tb].results[pend_slot + 1] = next_i;
    func.regions[tb].results[item_slot + 1] = tb_item;
    func.regions[tb].nodes.retain(|&n| n != tail.tail_gamma);
    edits += 1;
    edits += prune_dead_theta_slots(func, site.theta_node, tb);
    edits += prune_dead_pure_nodes(func, protected);
    edits
}
