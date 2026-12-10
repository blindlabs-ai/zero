//! Pure `f32` / scalar min-max `Op::Gamma` collapse and sound `off == S - 1`
//! inner bounds-check `Op::Gamma` hoisting out of counted `Op::Theta` loops.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind, RewriteTrace};
use crate::opt::aegraph::dce_compact;
use crate::opt::ir_util::remap_op_ids;

pub(super) use super::eval_const_i64;
use super::f32_gamma_hoist_safety::{
    discharge_proven_theta_safety, region_has_side_effect_recursive_env, thread_strided_shadow_iv,
};

pub(super) fn unwrap_cast_bc(func: &Function, nid: NodeId) -> NodeId {
    crate::monoid::unwrap_idx_and_cast(func, nid)
}

fn is_pure_f32_op(op: &Op, ty: ElemTy) -> bool {
    match op {
        Op::ConstF32(_) | Op::ConstInt(_) => true,
        Op::Add(..)
        | Op::Sub(..)
        | Op::Mul(..)
        | Op::Fma(..)
        | Op::Min(..)
        | Op::Max(..)
        | Op::Abs(..)
        | Op::Neg(..)
        | Op::Select { .. } => ty == ElemTy::F32,
        Op::Cmp(..) | Op::Cast { .. } | Op::BitAnd(..) | Op::BitOr(..) | Op::BitXor(..) => true,
        _ => false,
    }
}

fn is_passthrough_slot_pair(
    func: &Function,
    br0: RegionId,
    br1: RegionId,
    slot: usize,
    inputs: &[NodeId],
) -> Option<NodeId> {
    let r0 = *func.regions[br0].results.get(slot)?;
    let r1 = *func.regions[br1].results.get(slot)?;
    let a0 = func.regions[br0].arguments.iter().position(|&a| a == r0)?;
    let a1 = func.regions[br1].arguments.iter().position(|&a| a == r1)?;
    let in0 = *inputs.get(a0)?;
    let in1 = *inputs.get(a1)?;
    (in0 == in1).then_some(in0)
}

fn resolve_branch_val(
    func: &Function,
    br: RegionId,
    inputs: &[NodeId],
    nid: NodeId,
    hoist_consts: &mut Vec<NodeId>,
) -> Option<NodeId> {
    if let Op::RegionArg { region, index } = func.nodes[nid].op
        && region == br
    {
        return inputs.get(index).copied();
    }
    if matches!(func.nodes[nid].op, Op::ConstInt(_)) {
        if func.nodes[nid].region == br {
            hoist_consts.push(nid);
        }
        return Some(nid);
    }
    if let Op::Cast { val, to, .. } = func.nodes[nid].op
        && to.is_int()
    {
        if eval_const_i64(func, nid).is_some() {
            if func.nodes[val].region == br {
                hoist_consts.push(val);
            }
            if func.nodes[nid].region == br {
                hoist_consts.push(nid);
            }
            return Some(nid);
        }
        let inner = resolve_branch_val(func, br, inputs, val, hoist_consts)?;
        if func.nodes[nid].region == br {
            hoist_consts.push(nid);
            return Some(nid);
        }
        return Some(inner);
    }
    None
}

fn match_int_minmax_gamma(
    func: &Function,
    pred: NodeId,
    inputs: &[NodeId],
    br_false: RegionId,
    br_true: RegionId,
    out_ty: ElemTy,
) -> Option<(Op, Vec<NodeId>)> {
    if !out_ty.is_int() || out_ty.is_mem_token() {
        return None;
    }
    if !func.regions[br_false]
        .nodes
        .iter()
        .all(|&n| matches!(func.nodes[n].op, Op::ConstInt(_) | Op::Cast { .. }))
        || !func.regions[br_true]
            .nodes
            .iter()
            .all(|&n| matches!(func.nodes[n].op, Op::ConstInt(_) | Op::Cast { .. }))
    {
        return None;
    }
    let mut non_pass_slot = None;
    for s in 0..func.regions[br_true].results.len() {
        if is_passthrough_slot_pair(func, br_false, br_true, s, inputs).is_some() {
            continue;
        }
        if non_pass_slot.is_some() {
            return None;
        }
        non_pass_slot = Some(s);
    }
    let slot = non_pass_slot?;
    let mut hoist_consts = Vec::new();
    let t_val = resolve_branch_val(
        func,
        br_true,
        inputs,
        func.regions[br_true].results[slot],
        &mut hoist_consts,
    )?;
    let f_val = resolve_branch_val(
        func,
        br_false,
        inputs,
        func.regions[br_false].results[slot],
        &mut hoist_consts,
    )?;
    let Op::Cmp(ck, a, b) = func.nodes[pred].op else {
        return None;
    };
    let unsigned_ok = out_ty.is_unsigned() && matches!(ck, CmpKind::Ult | CmpKind::Ugt);
    let signed_ok = !out_ty.is_unsigned() && matches!(ck, CmpKind::Lt | CmpKind::Gt);
    if !unsigned_ok && !signed_ok {
        return None;
    }
    let op_matches = |cand: NodeId, other: NodeId| {
        cand == other
            || unwrap_cast_bc(func, cand) == unwrap_cast_bc(func, other)
            || (eval_const_i64(func, cand).is_some()
                && eval_const_i64(func, cand) == eval_const_i64(func, other))
    };
    let is_lt = matches!(ck, CmpKind::Lt | CmpKind::Ult);
    let is_gt = matches!(ck, CmpKind::Gt | CmpKind::Ugt);
    let min_max = if (is_lt && op_matches(t_val, a) && op_matches(f_val, b))
        || (is_gt && op_matches(t_val, b) && op_matches(f_val, a))
    {
        Op::Min(a, b)
    } else if (is_lt && op_matches(t_val, b) && op_matches(f_val, a))
        || (is_gt && op_matches(t_val, a) && op_matches(f_val, b))
    {
        Op::Max(a, b)
    } else {
        return None;
    };
    Some((min_max, hoist_consts))
}

fn clone_pure_branch_nodes(
    func: &mut Function,
    dst_region: RegionId,
    br: RegionId,
    inputs: &[NodeId],
    inserted: &mut Vec<NodeId>,
) -> BTreeMap<NodeId, NodeId> {
    let mut map = BTreeMap::new();
    for (idx, &arg_nid) in func.regions[br].arguments.iter().enumerate() {
        if let Some(&inp) = inputs.get(idx) {
            map.insert(arg_nid, inp);
        }
    }
    let nodes = func.regions[br].nodes.clone();
    for bn in nodes {
        let mut op = func.nodes[bn].op.clone();
        let ty = func.nodes[bn].ty;
        remap_op_ids(&mut op, |id| map.get(&id).copied().unwrap_or(id));
        let new_id = func.push_node(dst_region, ty, op);
        map.insert(bn, new_id);
        inserted.push(new_id);
    }
    map
}

fn replace_gamma_with_nodes(
    func: &mut Function,
    rid: RegionId,
    gamma_nid: NodeId,
    inserted: Vec<NodeId>,
    slot_vals: &[NodeId],
) {
    let added = inserted.len();
    if added > 0 {
        let cur_len = func.regions[rid].nodes.len();
        let old_len = cur_len - added;
        if let Some(pos) = func.regions[rid].nodes[..old_len]
            .iter()
            .position(|&id| id == gamma_nid)
        {
            func.regions[rid].nodes[pos..].rotate_right(added);
        }
    }
    let proj_nodes: Vec<(NodeId, usize)> = func.regions[rid]
        .nodes
        .iter()
        .filter_map(|&nid| match func.nodes[nid].op {
            Op::Project { owner, index } if owner == gamma_nid => Some((nid, index)),
            _ => None,
        })
        .collect();
    let mut remove_set: BTreeSet<NodeId> = BTreeSet::from([gamma_nid]);
    let mut repl = BTreeMap::new();
    for (pnid, idx) in proj_nodes {
        if let Some(&val) = slot_vals.get(idx) {
            repl.insert(pnid, val);
            remove_set.insert(pnid);
        }
    }
    for nid in 0..func.nodes.len() {
        if !remove_set.contains(&nid) {
            remap_op_ids(&mut func.nodes[nid].op, |id| {
                repl.get(&id).copied().unwrap_or(id)
            });
        }
    }
    for reg in &mut func.regions {
        for res in &mut reg.results {
            if let Some(&val) = repl.get(res) {
                *res = val;
            }
        }
    }
    func.regions[rid]
        .nodes
        .retain(|id| !remove_set.contains(id));
}

fn has_project_user(func: &Function, rid: RegionId, owner_nid: NodeId, slot: usize) -> bool {
    func.regions[rid].nodes.iter().any(|&nid| {
        matches!(
            func.nodes[nid].op,
            Op::Project { owner, index } if owner == owner_nid && index == slot
        )
    })
}

fn try_collapse_pure_gamma(func: &mut Function, rid: RegionId, gamma_nid: NodeId) -> bool {
    let Op::Gamma {
        pred,
        inputs,
        branches,
        output_tys,
    } = func.nodes[gamma_nid].op.clone()
    else {
        return false;
    };
    if branches.len() != 2 {
        return false;
    }
    let (br_false, br_true) = (branches[0], branches[1]);
    if func.regions[br_false].results.len() != output_tys.len()
        || func.regions[br_true].results.len() != output_tys.len()
    {
        return false;
    }

    let mut pass_vals = Vec::with_capacity(output_tys.len());
    let mut non_pass = Vec::new();
    let dead_fallback = inputs.first().copied().unwrap_or(0);
    for (s, &ty) in output_tys.iter().enumerate() {
        if !has_project_user(func, rid, gamma_nid, s) {
            pass_vals.push(Some(dead_fallback));
        } else if let Some(v) = is_passthrough_slot_pair(func, br_false, br_true, s, &inputs) {
            pass_vals.push(Some(v));
        } else {
            pass_vals.push(None);
            non_pass.push((s, ty));
        }
    }

    if non_pass.is_empty() {
        let pure_pair = [br_false, br_true].into_iter().all(|br| {
            func.regions[br].nodes.iter().all(|&n| {
                let op = &func.nodes[n].op;
                op.is_pure() || matches!(op, Op::Load { .. })
            })
        });
        if pure_pair {
            let slot_vals: Vec<NodeId> = pass_vals.into_iter().map(Option::unwrap).collect();
            replace_gamma_with_nodes(func, rid, gamma_nid, Vec::new(), &slot_vals);
            return true;
        }
        return false;
    }

    if non_pass.len() == 1
        && non_pass[0].1.is_int()
        && let (idx, out_ty) = non_pass[0]
        && let Some((mut minmax_op, hoist_consts)) =
            match_int_minmax_gamma(func, pred, &inputs, br_false, br_true, out_ty)
    {
        let mut inserted = Vec::new();
        let mut hoist_map = BTreeMap::new();
        for br in [br_false, br_true] {
            for (arg_idx, &arg_nid) in func.regions[br].arguments.iter().enumerate() {
                if let Some(&inp) = inputs.get(arg_idx) {
                    hoist_map.insert(arg_nid, inp);
                }
            }
        }
        for hc in hoist_consts {
            if !hoist_map.contains_key(&hc)
                && (func.nodes[hc].region == br_false || func.nodes[hc].region == br_true)
            {
                let mut hc_op = func.nodes[hc].op.clone();
                let hc_ty = func.nodes[hc].ty;
                remap_op_ids(&mut hc_op, |id| hoist_map.get(&id).copied().unwrap_or(id));
                let cloned = func.push_node(rid, hc_ty, hc_op);
                hoist_map.insert(hc, cloned);
                inserted.push(cloned);
            }
        }
        remap_op_ids(&mut minmax_op, |id| {
            hoist_map.get(&id).copied().unwrap_or(id)
        });
        let new_nid = func.push_node(rid, out_ty, minmax_op);
        inserted.push(new_nid);
        let slot_vals: Vec<NodeId> = (0..output_tys.len())
            .map(|s| pass_vals[s].unwrap_or(if s == idx { new_nid } else { 0 }))
            .collect();
        replace_gamma_with_nodes(func, rid, gamma_nid, inserted, &slot_vals);
        return true;
    }

    if non_pass.len() == 1 && non_pass[0].1 == ElemTy::Bool {
        let (b_slot, _) = non_pass[0];
        let bool_pure = |br: RegionId| -> bool {
            func.regions[br].nodes.iter().all(|&bn| {
                let op = &func.nodes[bn].op;
                crate::opt::ir_util::is_pure_scalar_alu_op(op)
                    || matches!(
                        op,
                        Op::ConstF32(_) | Op::Shl(..) | Op::Shr(..) | Op::Ushr(..)
                    )
            })
        };
        if bool_pure(br_false) && bool_pure(br_true) {
            let rf_raw = func.regions[br_false].results[b_slot];
            let rt_raw = func.regions[br_true].results[b_slot];
            if eval_const_i64(func, rf_raw) == Some(0) {
                let mut inserted = Vec::new();
                let map_t = clone_pure_branch_nodes(func, rid, br_true, &inputs, &mut inserted);
                let vt = map_t.get(&rt_raw).copied().unwrap_or(rt_raw);
                let and_nid = func.push_node(rid, ElemTy::Bool, Op::BitAnd(pred, vt));
                inserted.push(and_nid);
                let slot_vals: Vec<NodeId> = (0..output_tys.len())
                    .map(|s| pass_vals[s].unwrap_or(and_nid))
                    .collect();
                replace_gamma_with_nodes(func, rid, gamma_nid, inserted, &slot_vals);
                return true;
            }
        }
    }

    if !non_pass.iter().all(|&(_, t)| t == ElemTy::F32) {
        return false;
    }
    let br_pure = |br: RegionId| -> bool {
        func.regions[br]
            .nodes
            .iter()
            .all(|&bn| is_pure_f32_op(&func.nodes[bn].op, func.nodes[bn].ty))
    };
    if !br_pure(br_false) || !br_pure(br_true) {
        return false;
    }

    let mut inserted = Vec::new();
    let map_f = clone_pure_branch_nodes(func, rid, br_false, &inputs, &mut inserted);
    let map_t = clone_pure_branch_nodes(func, rid, br_true, &inputs, &mut inserted);
    let mut slot_vals = Vec::with_capacity(output_tys.len());
    for (s, &ty) in output_tys.iter().enumerate() {
        if let Some(v) = pass_vals[s] {
            slot_vals.push(v);
        } else {
            let rf_raw = func.regions[br_false].results[s];
            let rt_raw = func.regions[br_true].results[s];
            let vf = map_f.get(&rf_raw).copied().unwrap_or(rf_raw);
            let vt = map_t.get(&rt_raw).copied().unwrap_or(rt_raw);
            if vf == vt {
                slot_vals.push(vt);
            } else {
                let sel = func.push_node(
                    rid,
                    ty,
                    Op::Select {
                        cond: pred,
                        t_val: vt,
                        f_val: vf,
                    },
                );
                inserted.push(sel);
                slot_vals.push(sel);
            }
        }
    }
    replace_gamma_with_nodes(func, rid, gamma_nid, inserted, &slot_vals);
    true
}

fn collapse_pure_gammas_in_region(func: &mut Function, rid: RegionId) -> bool {
    let mut changed = false;
    let nodes = func.regions[rid].nodes.clone();
    for nid in nodes {
        match func.nodes[nid].op.clone() {
            Op::Theta { body, .. } => {
                changed |= collapse_pure_gammas_in_region(func, body);
            }
            Op::Gamma { branches, .. } => {
                for br in branches {
                    changed |= collapse_pure_gammas_in_region(func, br);
                }
                changed |= try_collapse_pure_gamma(func, rid, nid);
            }
            _ => {}
        }
    }
    changed
}

fn is_pure_passthrough_branch(
    func: &Function,
    rid: RegionId,
    gamma_nid: NodeId,
    br: RegionId,
    inputs: &[NodeId],
) -> bool {
    let breg = &func.regions[br];
    if breg.nodes.iter().any(|&n| {
        let op = &func.nodes[n].op;
        !op.is_pure() && !matches!(op, Op::Load { .. })
    }) {
        return false;
    }
    breg.results.iter().enumerate().all(|(s, &res)| {
        !has_project_user(func, rid, gamma_nid, s)
            || matches!(
                func.nodes[res].op,
                Op::RegionArg { region, index } if region == br && index < inputs.len()
            )
    })
}

pub(super) fn resolve_outer_slice_len_buf(
    func: &Function,
    body: RegionId,
    theta_inputs: &[NodeId],
    outer_parent_map: &BTreeMap<NodeId, NodeId>,
    nid: NodeId,
) -> Option<u8> {
    let raw = unwrap_cast_bc(func, nid);
    if let Op::SliceLen(buf) = func.nodes[raw].op {
        return Some(buf);
    }
    let cur = match func.nodes[raw].op {
        Op::RegionArg { region, index } if region == body => *theta_inputs.get(index)?,
        _ if func.nodes[raw].region != body => raw,
        _ => return None,
    };
    let cur_u = unwrap_cast_bc(func, cur);
    let outer = outer_parent_map.get(&cur_u).copied().unwrap_or(cur_u);
    match func.nodes[unwrap_cast_bc(func, outer)].op {
        Op::SliceLen(buf) => Some(buf),
        _ => None,
    }
}

pub(super) fn match_scaled_iv_strict(func: &Function, tb_i: NodeId, nid: NodeId) -> Option<u64> {
    let u = unwrap_cast_bc(func, nid);
    if u == tb_i {
        return Some(1);
    }
    match func.nodes[u].op {
        Op::Mul(a, b) => {
            if unwrap_cast_bc(func, a) == tb_i {
                u64::try_from(eval_const_i64(func, b)?)
                    .ok()
                    .filter(|&s| s >= 2)
            } else if unwrap_cast_bc(func, b) == tb_i {
                u64::try_from(eval_const_i64(func, a)?)
                    .ok()
                    .filter(|&s| s >= 2)
            } else {
                None
            }
        }
        Op::Shl(a, b) if unwrap_cast_bc(func, a) == tb_i => {
            let sh = u32::try_from(eval_const_i64(func, b)?).ok()?;
            (1..=6).contains(&sh).then_some(1u64 << sh)
        }
        _ => None,
    }
}

/// Matches ONLY `i < len(buf)` (`stride = 1`) or `i * S + off < len(buf)` with `off == S - 1`
/// (never unsoundly drops tail elements when `off < S - 1`).
fn collect_hoistable_bounds_conjuncts(
    func: &Function,
    body: RegionId,
    theta_inputs: &[NodeId],
    outer_parent_map: &BTreeMap<NodeId, NodeId>,
    tb_i: NodeId,
    pred: NodeId,
    out: &mut Vec<(u8, u64)>,
) -> bool {
    if let Op::BitAnd(a, b) = func.nodes[pred].op {
        return collect_hoistable_bounds_conjuncts(
            func,
            body,
            theta_inputs,
            outer_parent_map,
            tb_i,
            a,
            out,
        ) && collect_hoistable_bounds_conjuncts(
            func,
            body,
            theta_inputs,
            outer_parent_map,
            tb_i,
            b,
            out,
        );
    }
    let Op::Cmp(ck, lhs, rhs) = func.nodes[pred].op else {
        return false;
    };
    let (idx_expr, len_expr) = match ck {
        CmpKind::Ult | CmpKind::Lt => (lhs, rhs),
        CmpKind::Ugt | CmpKind::Gt => (rhs, lhs),
        _ => return false,
    };
    let Some(buf) =
        resolve_outer_slice_len_buf(func, body, theta_inputs, outer_parent_map, len_expr)
    else {
        return false;
    };
    let u = unwrap_cast_bc(func, idx_expr);
    if u == tb_i {
        out.push((buf, 1));
        return true;
    }
    let (stride, off) = match func.nodes[u].op {
        Op::Add(a, b) => {
            if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, a),
                eval_const_i64(func, b),
            ) {
                (s, c)
            } else if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, b),
                eval_const_i64(func, a),
            ) {
                (s, c)
            } else {
                return false;
            }
        }
        Op::BitOr(a, b) => {
            if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, a),
                eval_const_i64(func, b),
            ) && s.is_power_of_two()
            {
                (s, c)
            } else if let (Some(s), Some(c)) = (
                match_scaled_iv_strict(func, tb_i, b),
                eval_const_i64(func, a),
            ) && s.is_power_of_two()
            {
                (s, c)
            } else {
                return false;
            }
        }
        _ => return false,
    };
    if stride < 2 || u64::try_from(off).ok() != Some(stride - 1) {
        return false;
    }
    out.push((buf, stride));
    true
}

fn resolve_through_parent_gamma(func: &Function, nid: NodeId) -> NodeId {
    let mut cur = nid;
    for _ in 0..4 {
        let Op::RegionArg { region, index } = func.nodes[cur].op else {
            return cur;
        };
        let RegionKind::GammaBranch { gamma_node, .. } = func.regions[region].kind else {
            return cur;
        };
        let Op::Gamma { inputs, .. } = &func.nodes[gamma_node].op else {
            return cur;
        };
        let Some(&outer) = inputs.get(index) else {
            return cur;
        };
        cur = outer;
    }
    cur
}

fn match_zero_start_theta(func: &Function, theta_nid: NodeId) -> Option<(usize, NodeId, NodeId)> {
    let Op::Theta { inputs, body, .. } = &func.nodes[theta_nid].op else {
        return None;
    };
    let breg = &func.regions[*body];
    let Op::Cmp(ck, lhs, rhs) = func.nodes[breg.results[0]].op else {
        return None;
    };
    let (pos_node, raw_lim) = match ck {
        CmpKind::Ult | CmpKind::Lt => (lhs, rhs),
        CmpKind::Ugt | CmpKind::Gt => (rhs, lhs),
        _ => return None,
    };
    let lim_input = match func.nodes[raw_lim].op {
        Op::RegionArg { region, index }
            if region == *body && breg.results.get(index + 1) == Some(&raw_lim) =>
        {
            inputs[index]
        }
        _ if func.nodes[raw_lim].region != *body => raw_lim,
        _ => return None,
    };
    for (slot, &inp) in inputs.iter().enumerate() {
        if eval_const_i64(func, resolve_through_parent_gamma(func, inp)) != Some(0) {
            continue;
        }
        let arg = breg.arguments[slot];
        let next = breg.results[slot + 1];
        let Op::Add(a, b) = func.nodes[next].op else {
            continue;
        };
        let is_unit = (a == arg && eval_const_i64(func, b) == Some(1))
            || (b == arg && eval_const_i64(func, a) == Some(1));
        if is_unit && (pos_node == next || pos_node == arg) {
            let iv_projected = func.nodes.iter().any(|n| {
                matches!(n.op, Op::Project { owner, index } if owner == theta_nid && index == slot)
            });
            if !iv_projected {
                return Some((slot, arg, lim_input));
            }
        }
    }
    None
}

fn check_outer_empty_guard(
    func: &Function,
    parent_rid: RegionId,
    orig_lim_in_parent: NodeId,
) -> Option<(NodeId, RegionId, NodeId, Option<usize>)> {
    let RegionKind::GammaBranch {
        gamma_node: outer_g,
        branch_idx,
    } = func.regions[parent_rid].kind
    else {
        return None;
    };
    let outer_rid = func.nodes[outer_g].region;
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[outer_g].op
    else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let expect_pos_on_true = branch_idx == 1;
    let empty_br = branches[1 - branch_idx];
    if func.regions[empty_br].nodes.iter().any(|&n| {
        let op = &func.nodes[n].op;
        !op.is_pure() && !matches!(op, Op::Load { .. })
    }) {
        return None;
    }
    let (outer_lim, lim_idx) = match func.nodes[orig_lim_in_parent].op {
        Op::RegionArg { region, index } if region == parent_rid => {
            (*inputs.get(index)?, Some(index))
        }
        _ if func.nodes[orig_lim_in_parent].region == outer_rid => (orig_lim_in_parent, None),
        _ => return None,
    };
    let Op::Cmp(ck, a, b) = func.nodes[*pred].op else {
        return None;
    };
    let pred_ok = match (expect_pos_on_true, ck) {
        (true, CmpKind::Ugt | CmpKind::Gt) => a == outer_lim && eval_const_i64(func, b) == Some(0),
        (true, CmpKind::Ult | CmpKind::Lt) => b == outer_lim && eval_const_i64(func, a) == Some(0),
        (true, CmpKind::Ne) => {
            (a == outer_lim && eval_const_i64(func, b) == Some(0))
                || (b == outer_lim && eval_const_i64(func, a) == Some(0))
        }
        (false, CmpKind::Ule | CmpKind::Le) => a == outer_lim && eval_const_i64(func, b) == Some(0),
        (false, CmpKind::Uge | CmpKind::Ge) => b == outer_lim && eval_const_i64(func, a) == Some(0),
        (false, CmpKind::Eq) => {
            (a == outer_lim && eval_const_i64(func, b) == Some(0))
                || (b == outer_lim && eval_const_i64(func, a) == Some(0))
        }
        _ => false,
    };
    pred_ok.then_some((outer_g, outer_rid, outer_lim, lim_idx))
}

fn try_hoist_theta_bounds(func: &mut Function, theta_nid: NodeId) -> bool {
    let mut any_hoisted = false;
    let mut proven_bounds: Vec<(u8, u64)> = Vec::new();
    let mut last_tb_i = None;
    let mut last_body = None;
    let mut last_inputs = Vec::new();
    let mut last_outer_parent = BTreeMap::new();
    let mut last_outer_ctx = None;

    for _ in 0..8 {
        let Some((_, tb_i, lim_input)) = match_zero_start_theta(func, theta_nid) else {
            break;
        };
        let Op::Theta { inputs, body, .. } = func.nodes[theta_nid].op.clone() else {
            break;
        };
        collapse_pure_gammas_in_region(func, body);
        let parent_rid = func.nodes[theta_nid].region;
        let Some((outer_g, outer_rid, outer_lim, outer_lim_idx)) =
            check_outer_empty_guard(func, parent_rid, lim_input)
        else {
            break;
        };
        let outer_parent_map: BTreeMap<NodeId, NodeId> = func.regions[parent_rid]
            .arguments
            .iter()
            .enumerate()
            .filter_map(|(idx, &arg)| {
                if let Op::Gamma { inputs: g_in, .. } = &func.nodes[outer_g].op {
                    g_in.get(idx).map(|&inp| (arg, inp))
                } else {
                    None
                }
            })
            .collect();

        if func.regions[body]
            .nodes
            .iter()
            .any(|&nid| matches!(func.nodes[nid].op, Op::Store { .. } | Op::HostEffect { .. }))
        {
            break;
        }

        let mut picked = None;
        for &cand in &func.regions[body].nodes {
            let Op::Gamma {
                pred: g_pred,
                inputs: g_inputs,
                branches: g_branches,
                output_tys: g_out_tys,
            } = &func.nodes[cand].op
            else {
                continue;
            };
            if g_branches.len() != 2
                || !is_pure_passthrough_branch(func, body, cand, g_branches[0], g_inputs)
            {
                continue;
            }
            let mut bounds = Vec::new();
            if collect_hoistable_bounds_conjuncts(
                func,
                body,
                &inputs,
                &outer_parent_map,
                tb_i,
                *g_pred,
                &mut bounds,
            ) && !bounds.is_empty()
            {
                let other_has_fx = func.regions[body].nodes.iter().any(|&nid| {
                    nid != cand
                        && match &func.nodes[nid].op {
                            Op::Theta { .. } => true,
                            Op::Gamma {
                                inputs: g2_in,
                                branches,
                                ..
                            } => branches.iter().any(|&br| {
                                region_has_side_effect_recursive_env(func, br, Some((br, g2_in)))
                            }),
                            _ => false,
                        }
                });
                if !other_has_fx {
                    picked = Some((
                        cand,
                        g_inputs.clone(),
                        g_branches.clone(),
                        g_out_tys.clone(),
                        bounds,
                    ));
                    break;
                }
            }
        }
        let Some((inner_g, g_inputs, g_branches, g_out_tys, bounds)) = picked else {
            break;
        };

        // Move br_true nodes directly into Theta body and remap arg_map globally across all regions.
        let br_true = g_branches[1];
        let mut arg_map = BTreeMap::new();
        for (idx, &arg_nid) in func.regions[br_true].arguments.iter().enumerate() {
            if let Some(&inp) = g_inputs.get(idx) {
                arg_map.insert(arg_nid, inp);
            }
        }
        let moved_nodes = std::mem::take(&mut func.regions[br_true].nodes);
        for &bn in &moved_nodes {
            func.nodes[bn].region = body;
            func.regions[body].nodes.push(bn);
        }
        for nid in 0..func.nodes.len() {
            remap_op_ids(&mut func.nodes[nid].op, |id| {
                arg_map.get(&id).copied().unwrap_or(id)
            });
        }
        for reg in &mut func.regions {
            for res in &mut reg.results {
                if let Some(&val) = arg_map.get(res) {
                    *res = val;
                }
            }
        }
        let mut slot_vals = Vec::with_capacity(g_out_tys.len());
        for s in 0..g_out_tys.len() {
            let rt = func.regions[br_true].results[s];
            slot_vals.push(arg_map.get(&rt).copied().unwrap_or(rt));
        }
        replace_gamma_with_nodes(func, body, inner_g, moved_nodes, &slot_vals);

        // Emit limit_new = min(outer_lim, buf_len / stride...) in outer_rid before outer_g.
        let lim_ty = func.nodes[outer_lim].ty;
        let mut outer_ins = Vec::new();
        let mut cur_lim = outer_lim;
        for &(buf, stride) in &bounds {
            let slen = func.push_node(outer_rid, lim_ty, Op::SliceLen(buf));
            outer_ins.push(slen);
            let cap = if stride == 1 {
                slen
            } else if stride.is_power_of_two() {
                let sh = func.push_node(
                    outer_rid,
                    lim_ty,
                    Op::ConstInt(i64::from(stride.trailing_zeros())),
                );
                outer_ins.push(sh);
                let shifted = func.push_node(outer_rid, lim_ty, Op::Ushr(slen, sh));
                outer_ins.push(shifted);
                shifted
            } else {
                let div_c = func.push_node(outer_rid, lim_ty, Op::ConstInt(stride as i64));
                outer_ins.push(div_c);
                let q = func.push_node(outer_rid, lim_ty, Op::Div(slen, div_c));
                outer_ins.push(q);
                q
            };
            let nxt = func.push_node(outer_rid, lim_ty, Op::Min(cur_lim, cap));
            outer_ins.push(nxt);
            cur_lim = nxt;
        }
        let Op::Gamma { pred: old_pred, .. } = func.nodes[outer_g].op else {
            break;
        };
        let mut new_pred_op = func.nodes[old_pred].op.clone();
        remap_op_ids(
            &mut new_pred_op,
            |id| if id == outer_lim { cur_lim } else { id },
        );
        let new_pred = func.push_node(outer_rid, func.nodes[old_pred].ty, new_pred_op);
        outer_ins.push(new_pred);

        let added = outer_ins.len();
        let cur_len = func.regions[outer_rid].nodes.len();
        if let Some(pos) = func.regions[outer_rid].nodes[..(cur_len - added)]
            .iter()
            .position(|&id| id == outer_g)
        {
            func.regions[outer_rid].nodes[pos..].rotate_right(added);
        }
        if let Op::Gamma {
            pred, inputs: g_in, ..
        } = &mut func.nodes[outer_g].op
        {
            *pred = new_pred;
            if let Some(slot) = outer_lim_idx
                && let Some(slot_ref) = g_in.get_mut(slot)
            {
                *slot_ref = cur_lim;
            }
        }
        if outer_lim_idx.is_none() {
            remap_op_ids(&mut func.nodes[theta_nid].op, |id| {
                if id == outer_lim { cur_lim } else { id }
            });
            for &nid in &func.regions[parent_rid].nodes {
                remap_op_ids(&mut func.nodes[nid].op, |id| {
                    if id == outer_lim { cur_lim } else { id }
                });
            }
            for &nid in &func.regions[body].nodes {
                remap_op_ids(&mut func.nodes[nid].op, |id| {
                    if id == outer_lim { cur_lim } else { id }
                });
            }
        }
        proven_bounds.extend(bounds);
        last_tb_i = Some(tb_i);
        last_body = Some(body);
        last_inputs = inputs;
        last_outer_parent = outer_parent_map;
        last_outer_ctx = Some((outer_g, outer_rid, parent_rid));
        any_hoisted = true;
    }

    if any_hoisted && let (Some(tb_i), Some(body)) = (last_tb_i, last_body) {
        discharge_proven_theta_safety(
            func,
            body,
            &last_inputs,
            &last_outer_parent,
            tb_i,
            &proven_bounds,
        );
        collapse_pure_gammas_in_region(func, body);
        if let Some((outer_g, outer_rid, parent_rid)) = last_outer_ctx {
            thread_strided_shadow_iv(
                func,
                outer_g,
                outer_rid,
                parent_rid,
                theta_nid,
                body,
                tb_i,
                &proven_bounds,
            );
        }
    }
    any_hoisted
}

/// Collapses pure `f32` / scalar min-max `Op::Gamma` diamonds and hoists
/// monotone `off == S - 1` bounds-check `Op::Gamma` chains out of `Op::Theta`.
pub fn collapse_pure_gammas_and_hoist_bounds(func: &mut Function) -> bool {
    let mut any_changed = super::len_guard_flatten::collapse_two_level_len_guards(func);
    for _ in 0..6 {
        let mut round_changed = collapse_pure_gammas_in_region(func, func.root_region);
        let thetas: Vec<NodeId> = func
            .nodes
            .iter()
            .filter_map(|n| matches!(n.op, Op::Theta { .. }).then_some(n.id))
            .collect();
        for tid in thetas {
            if try_hoist_theta_bounds(func, tid) {
                round_changed = true;
            }
        }
        if !round_changed {
            break;
        }
        any_changed = true;
    }
    if any_changed {
        let _ = dce_compact(func, &mut RewriteTrace::default());
        let _ = func.validate();
    }
    any_changed
}
