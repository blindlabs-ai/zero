//! Proven-safety discharge and compound-`Gamma` normalization for pure
//! read-only `U8`/`I8` byte-scan `Op::Theta` loops (`+0` TCB).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::monoid::{
    ByteClassPred, ByteScanEnv, SymByteVal, build_byte_class_pred_node, classify_byte_hit_mask,
    collect_inductive_lt_bounds, const_i64, direct_iv_only_used_on_hit,
    eval_byte_scan_node_with_bounds, region_uses_val, resolve_theta_input_const,
    scan_regions_pure_gammas, unwrap_cast_only, unwrap_gamma_branch_arg, unwrap_idx_and_cast,
};
use crate::opt::fixpoint::FunctionFixpoint;
use crate::opt::ir_util::remap_op_ids;
use crate::opt::monoid_vec::flatten_scan_theta_inner_gammas;

fn collect_scan_regions_if_readonly_u8(
    func: &Function,
    root_rid: RegionId,
    regs: &mut Vec<RegionId>,
    loads: &mut Vec<(NodeId, u8, NodeId)>,
) -> Option<u8> {
    let mut stack = vec![(root_rid, 0u8)];
    let mut max_depth = 0u8;
    while let Some((rid, depth)) = stack.pop() {
        if depth > 16 {
            return None;
        }
        max_depth = max_depth.max(depth);
        regs.push(rid);
        for &nid in &func.regions[rid].nodes {
            let op = &func.nodes[nid].op;
            if matches!(
                op,
                Op::Store { .. }
                    | Op::Init { .. }
                    | Op::Alloc { .. }
                    | Op::Free { .. }
                    | Op::CheckGen { .. }
                    | Op::HostEffect { .. }
                    | Op::Theta { .. }
            ) {
                return None;
            }
            if let Op::Load { buf, idx, .. } = op {
                let is_byte = func
                    .bufs
                    .get(usize::from(*buf))
                    .is_some_and(|d| matches!(d.elem_ty, ElemTy::U8 | ElemTy::I8));
                if !is_byte {
                    return None;
                }
                loads.push((nid, *buf, *idx));
            } else if let Op::Gamma { branches, .. } = op {
                stack.extend(branches.iter().map(|&br| (br, depth + 1)));
            }
        }
    }
    Some(max_depth)
}

fn discharge_proven_scan_safety(
    func: &mut Function,
    theta_nid: NodeId,
    scan_regs: &[RegionId],
    proven_obs: &BTreeSet<(RegionId, NodeId)>,
    dirty: &mut [bool],
) -> bool {
    let mut repl = BTreeMap::new();
    let mut remove_set = BTreeSet::new();
    for &rid in scan_regs {
        for &nid in &func.regions[rid].nodes {
            if !proven_obs.contains(&(rid, nid)) {
                continue;
            }
            match func.nodes[nid].op {
                Op::SafetyAssert { mem, .. } => {
                    repl.insert(nid, mem);
                    remove_set.insert(nid);
                }
                Op::BoundsCheck { idx, .. } => {
                    repl.insert(nid, idx);
                    remove_set.insert(nid);
                }
                _ => {}
            }
        }
    }
    if remove_set.is_empty() {
        return false;
    }

    if theta_nid < dirty.len() {
        dirty[theta_nid] = true;
    }
    for &rid in scan_regs {
        for &nid in &func.regions[rid].nodes {
            if matches!(func.nodes[nid].op, Op::Gamma { .. }) && nid < dirty.len() {
                dirty[nid] = true;
            }
        }
    }
    for &nid in &remove_set {
        if nid < dirty.len() {
            dirty[nid] = true;
        }
    }
    let resolve = |mut id: NodeId| {
        for _ in 0..32 {
            match repl.get(&id) {
                Some(&next) if next != id => id = next,
                _ => break,
            }
        }
        id
    };
    for &rid in scan_regs {
        let nodes = func.regions[rid].nodes.clone();
        for nid in nodes {
            if !remove_set.contains(&nid) {
                remap_op_ids(&mut func.nodes[nid].op, &resolve);
            }
        }
        for res in &mut func.regions[rid].results {
            *res = resolve(*res);
        }
        func.regions[rid]
            .nodes
            .retain(|id| !remove_set.contains(id));
        func.regions[rid]
            .proof_guards
            .retain(|op, guard| !remove_set.contains(op) && !remove_set.contains(guard));
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RetHitVal {
    Const(i64, ElemTy),
    Iv,
    IvPlus1,
    DirectIv,
    DirectIvPlus1,
}

enum PredBuild {
    ByteClass(ByteClassPred),
    DynamicCmp(CmpKind, NodeId, NodeId),
}

struct DirectCmpPlan {
    bound_signed: bool,
    bound_node: NodeId,
    early_pre_inc: bool,
    pred: PredBuild,
    existing_flag_slot: Option<usize>,
    ret_slots: Vec<(usize, RetHitVal)>,
}

fn is_add_tb_one(func: &Function, g: NodeId, br: RegionId, nid: NodeId, tb_i: NodeId) -> bool {
    let u = unwrap_gamma_branch_arg(func, g, br, nid);
    matches!(
        func.nodes.get(u).map(|n| &n.op),
        Some(Op::Add(a, b))
            if (unwrap_gamma_branch_arg(func, g, br, *a) == tb_i
                && const_i64(func, unwrap_gamma_branch_arg(func, g, br, *b)) == Some(1))
                || (unwrap_gamma_branch_arg(func, g, br, *b) == tb_i
                    && const_i64(func, unwrap_gamma_branch_arg(func, g, br, *a)) == Some(1))
    )
}

fn analyze_single_gamma_dynamic_eq(
    func: &Function,
    theta_nid: NodeId,
    body: RegionId,
    ld_node: NodeId,
    tb_i: NodeId,
    iv_slot: usize,
    mem_slot: Option<usize>,
) -> Option<DirectCmpPlan> {
    let breg = &func.regions[body];
    let gammas: Vec<NodeId> = breg
        .nodes
        .iter()
        .copied()
        .filter(|&nid| matches!(func.nodes[nid].op, Op::Gamma { .. }))
        .collect();
    if gammas.len() != 1 {
        return None;
    }
    let g = gammas[0];
    let Op::Gamma { pred, branches, .. } = &func.nodes[g].op else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }
    let (pred, branches) = (*pred, branches.clone());
    let (flag_proj, bound_cmp) = match func.nodes[breg.results[0]].op {
        Op::BitAnd(a, b) if func.nodes[breg.results[0]].ty == ElemTy::Bool => {
            if matches!(func.nodes[a].op, Op::Project { owner, .. } if owner == g)
                && matches!(func.nodes[b].op, Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, _))
            {
                (a, b)
            } else if matches!(func.nodes[b].op, Op::Project { owner, .. } if owner == g)
                && matches!(func.nodes[a].op, Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, _))
            {
                (b, a)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let Op::Project {
        index: flag_idx, ..
    } = func.nodes[flag_proj].op
    else {
        return None;
    };
    let r0 = unwrap_gamma_branch_arg(
        func,
        g,
        branches[0],
        *func.regions[branches[0]].results.get(flag_idx)?,
    );
    let r1 = unwrap_gamma_branch_arg(
        func,
        g,
        branches[1],
        *func.regions[branches[1]].results.get(flag_idx)?,
    );
    let (cont_br, early_br) = match (const_i64(func, r0), const_i64(func, r1)) {
        (Some(1), Some(0)) => (0usize, 1usize),
        (Some(0), Some(1)) => (1usize, 0usize),
        _ => return None,
    };
    let Op::Cmp(ck, lhs, rhs) = func.nodes[pred].op else {
        return None;
    };
    if !matches!(ck, CmpKind::Eq | CmpKind::Ne) {
        return None;
    }
    let ul = unwrap_cast_only(func, lhs);
    let ur = unwrap_cast_only(func, rhs);
    if ul != ld_node && ur != ld_node {
        return None;
    }
    let exit_on_ne = (ck == CmpKind::Ne && early_br == 1) || (ck == CmpKind::Eq && early_br == 0);
    let cont_ck = if exit_on_ne { CmpKind::Eq } else { CmpKind::Ne };

    let old_next_i = breg.results[iv_slot + 1];
    let Op::Cmp(bck, bl, br) = func.nodes[bound_cmp].op else {
        return None;
    };
    if bl != old_next_i && bl != tb_i {
        return None;
    }
    let bound_signed = bck == CmpKind::Lt;
    let bound_node = br;

    let Op::Project {
        owner: iv_owner,
        index: iv_idx,
    } = func.nodes[old_next_i].op
    else {
        return None;
    };
    if iv_owner != g {
        return None;
    }
    let c_iv = *func.regions[branches[cont_br]].results.get(iv_idx)?;
    let e_iv = *func.regions[branches[early_br]].results.get(iv_idx)?;
    if !is_add_tb_one(func, g, branches[cont_br], c_iv, tb_i) {
        return None;
    }
    let early_pre_inc = if unwrap_gamma_branch_arg(func, g, branches[early_br], e_iv) == tb_i {
        true
    } else if is_add_tb_one(func, g, branches[early_br], e_iv, tb_i) {
        false
    } else {
        return None;
    };

    let mut existing_flag_slot = None;
    let mut ret_slots = Vec::new();
    for s in 0..breg.arguments.len() {
        if s == iv_slot || Some(s) == mem_slot {
            continue;
        }
        let arg = breg.arguments[s];
        let res = breg.results[s + 1];
        if res == arg {
            continue;
        }
        let arg_ty = func.nodes[arg].ty;
        if existing_flag_slot.is_none()
            && arg_ty == ElemTy::Bool
            && res == flag_proj
            && resolve_theta_input_const(func, theta_nid, s) == Some(1)
        {
            existing_flag_slot = Some(s);
            continue;
        }
        let Op::Project { owner, index } = func.nodes[res].op else {
            return None;
        };
        if owner != g {
            return None;
        }
        let c_r = unwrap_gamma_branch_arg(
            func,
            g,
            branches[cont_br],
            *func.regions[branches[cont_br]].results.get(index)?,
        );
        if c_r != arg {
            return None;
        }
        let e_raw = *func.regions[branches[early_br]].results.get(index)?;
        let e_r = unwrap_gamma_branch_arg(func, g, branches[early_br], e_raw);
        let hit_val = if let Some(c) = const_i64(func, e_r) {
            RetHitVal::Const(c, arg_ty)
        } else if e_r == tb_i && arg_ty == func.nodes[tb_i].ty {
            RetHitVal::Iv
        } else if arg_ty == func.nodes[tb_i].ty
            && is_add_tb_one(func, g, branches[early_br], e_raw, tb_i)
        {
            RetHitVal::IvPlus1
        } else {
            return None;
        };
        ret_slots.push((s, hit_val));
    }

    Some(DirectCmpPlan {
        bound_signed,
        bound_node,
        early_pre_inc,
        pred: PredBuild::DynamicCmp(cont_ck, lhs, rhs),
        existing_flag_slot,
        ret_slots,
    })
}

fn remap_region_tree_ids(
    func: &mut Function,
    roots: &[RegionId],
    node_map: &BTreeMap<NodeId, NodeId>,
) {
    let mut stack = roots.to_vec();
    while let Some(rid) = stack.pop() {
        let nodes = func.regions[rid].nodes.clone();
        for nid in nodes {
            remap_op_ids(&mut func.nodes[nid].op, |id| {
                node_map.get(&id).copied().unwrap_or(id)
            });
            if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
                stack.extend(branches.iter().copied());
            }
        }
        for res in &mut func.regions[rid].results {
            *res = node_map.get(res).copied().unwrap_or(*res);
        }
    }
}

fn try_inline_single_proven_bound_gamma(
    func: &mut Function,
    theta_nid: NodeId,
    body: RegionId,
    dirty: &mut [bool],
) -> bool {
    let mut g_load = None;
    for &nid in &func.regions[body].nodes {
        if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
            if branches.len() != 2 {
                return false;
            }
            // Partition top-level Gammas: sibling predicate Gammas must be
            // recursively pure (no loads/stores/effects); exactly one may load.
            if !scan_regions_pure_gammas(func, branches, 1, None) {
                if g_load.is_some() {
                    return false;
                }
                g_load = Some(nid);
            }
        }
    }
    let Some(g) = g_load else {
        return false;
    };
    let Op::Gamma {
        pred,
        inputs,
        branches,
        ..
    } = &func.nodes[g].op
    else {
        return false;
    };
    if branches.len() != 2 {
        return false;
    }
    let (pred, inputs, b1) = (*pred, inputs.clone(), branches[1]);
    let (signed, tb_i, bound) = match func.nodes[pred].op {
        Op::Cmp(CmpKind::Ult, l, r) => (false, l, r),
        Op::Cmp(CmpKind::Lt, l, r) => (true, l, r),
        Op::Cmp(CmpKind::Ugt, l, r) => (false, r, l),
        Op::Cmp(CmpKind::Gt, l, r) => (true, r, l),
        _ => return false,
    };
    let Op::RegionArg {
        region: arg_reg,
        index: iv_slot,
    } = func.nodes[tb_i].op
    else {
        return false;
    };
    if arg_reg != body || !func.nodes[tb_i].ty.is_int() || func.nodes[tb_i].ty == ElemTy::Bool {
        return false;
    }
    if !collect_inductive_lt_bounds(func, theta_nid, body, iv_slot, tb_i).contains(&(signed, bound))
    {
        return false;
    }
    let b1_nodes = &func.regions[b1].nodes;
    let mut has_load = false;
    for &nid in b1_nodes {
        match &func.nodes[nid].op {
            Op::Theta { .. }
            | Op::Store { .. }
            | Op::HostEffect { .. }
            | Op::Init { .. }
            | Op::Alloc { .. }
            | Op::Free { .. }
            | Op::CheckGen { .. }
            | Op::SafetyAssert { .. } => return false,
            Op::Gamma { branches, .. } => {
                if branches.len() != 2 || !scan_regions_pure_gammas(func, branches, 1, None) {
                    return false;
                }
            }
            Op::Load { .. } => has_load = true,
            _ => {}
        }
    }
    if !has_load {
        return false;
    }
    let b1_res = func.regions[b1].results.clone();
    for &nid in &func.regions[body].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == g
            && index >= b1_res.len()
        {
            return false;
        }
    }

    let mut node_map = BTreeMap::new();
    for (idx, &inp) in inputs.iter().enumerate() {
        if let Some(&arg) = func.regions[b1].arguments.get(idx) {
            node_map.insert(arg, inp);
        }
    }
    let pos = func.regions[body]
        .nodes
        .iter()
        .position(|&id| id == g)
        .unwrap_or(func.regions[body].nodes.len());
    let src_nodes = func.regions[b1].nodes.clone();
    let mut inlined = Vec::with_capacity(src_nodes.len());
    for nid in src_nodes {
        let mut op = func.nodes[nid].op.clone();
        let ty = func.nodes[nid].ty;
        remap_op_ids(&mut op, |id| node_map.get(&id).copied().unwrap_or(id));
        if let Op::Gamma { branches, .. } = &op {
            let branches = branches.clone();
            let new_g = func.push_node(body, ty, op);
            func.regions[body].nodes.pop();
            for &sub_br in &branches {
                if let RegionKind::GammaBranch { gamma_node, .. } = &mut func.regions[sub_br].kind {
                    *gamma_node = new_g;
                }
            }
            remap_region_tree_ids(func, &branches, &node_map);
            node_map.insert(nid, new_g);
            inlined.push(new_g);
        } else {
            let new_id = func.push_node(body, ty, op);
            func.regions[body].nodes.pop();
            node_map.insert(nid, new_id);
            inlined.push(new_id);
        }
    }

    let mut proj_map = BTreeMap::new();
    for &nid in &func.regions[body].nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == g
            && let Some(&res_id) = b1_res.get(index)
        {
            proj_map.insert(nid, node_map.get(&res_id).copied().unwrap_or(res_id));
        }
    }
    let body_nodes = &mut func.regions[body].nodes;
    body_nodes.retain(|&id| id != g && !proj_map.contains_key(&id));
    let ins_pos = pos.min(body_nodes.len());
    body_nodes.splice(ins_pos..ins_pos, inlined);

    let all_body_nodes = func.regions[body].nodes.clone();
    for nid in all_body_nodes {
        remap_op_ids(&mut func.nodes[nid].op, |id| {
            proj_map.get(&id).copied().unwrap_or(id)
        });
        if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
            let branches = branches.clone();
            remap_region_tree_ids(func, &branches, &proj_map);
        }
    }
    for res in &mut func.regions[body].results {
        *res = proj_map.get(res).copied().unwrap_or(*res);
    }
    if theta_nid < dirty.len() {
        dirty[theta_nid] = true;
    }
    if g < dirty.len() {
        dirty[g] = true;
    }
    true
}

fn analyze_1buf_byte_class_plan(
    func: &Function,
    theta_nid: NodeId,
    body: RegionId,
    tb_i: NodeId,
    iv_slot: usize,
    mem_slot: Option<usize>,
    buf: u8,
) -> Option<DirectCmpPlan> {
    let breg = &func.regions[body];
    let proven_lt_bounds = collect_inductive_lt_bounds(func, theta_nid, body, iv_slot, tb_i);
    let env = ByteScanEnv {
        theta_body: body,
        iv_slot,
        tb_i,
        mem_slot,
        buf,
    };

    let n_slots = breg.arguments.len();
    let results_snapshot = &breg.results;
    let mut hit_mask = [0u64; 4];
    let mut bound_info: Option<(bool, NodeId)> = None;
    let mut iv_hit_mode: Option<bool> = None;
    let mut slot_cont: Vec<Option<SymByteVal>> = vec![None; n_slots];
    let mut slot_hit: Vec<Option<SymByteVal>> = vec![None; n_slots];
    let mut slot_cont_all_one_or_self = vec![true; n_slots];
    let mut slot_cont_all_zero_or_self = vec![true; n_slots];
    let mut memo = BTreeMap::new();

    for b in 0u8..=255u8 {
        memo.clear();
        let cond_val = eval_byte_scan_node_with_bounds(
            func,
            &env,
            body,
            results_snapshot[0],
            b,
            &proven_lt_bounds,
            &mut memo,
        );
        let is_cont = match cond_val {
            SymByteVal::Int(0, ElemTy::Bool) => {
                hit_mask[usize::from(b >> 6)] |= 1u64 << (b & 63);
                false
            }
            SymByteVal::BoundLt { signed, bound } => {
                if let Some(prev) = bound_info
                    && prev != (signed, bound)
                {
                    return None;
                }
                bound_info = Some((signed, bound));
                true
            }
            _ => return None,
        };
        let iv_val = eval_byte_scan_node_with_bounds(
            func,
            &env,
            body,
            results_snapshot[iv_slot + 1],
            b,
            &proven_lt_bounds,
            &mut memo,
        );
        if is_cont {
            if iv_val != SymByteVal::IvPlus1 {
                return None;
            }
        } else {
            let pre_inc = match iv_val {
                SymByteVal::Iv => true,
                SymByteVal::IvPlus1 => false,
                _ => return None,
            };
            if let Some(prev) = iv_hit_mode
                && prev != pre_inc
            {
                return None;
            }
            iv_hit_mode = Some(pre_inc);
        }
        if let Some(ms) = mem_slot {
            let mv = eval_byte_scan_node_with_bounds(
                func,
                &env,
                body,
                results_snapshot[ms + 1],
                b,
                &proven_lt_bounds,
                &mut memo,
            );
            if mv != SymByteVal::Mem {
                return None;
            }
        }
        for s in 0..n_slots {
            if s == iv_slot || Some(s) == mem_slot {
                continue;
            }
            let sv = eval_byte_scan_node_with_bounds(
                func,
                &env,
                body,
                results_snapshot[s + 1],
                b,
                &proven_lt_bounds,
                &mut memo,
            );
            if is_cont {
                if !matches!(sv, SymByteVal::Int(1, ElemTy::Bool)) && sv != SymByteVal::SlotArg(s) {
                    slot_cont_all_one_or_self[s] = false;
                }
                if !matches!(sv, SymByteVal::Int(0, ElemTy::Bool)) && sv != SymByteVal::SlotArg(s) {
                    slot_cont_all_zero_or_self[s] = false;
                }
                if slot_cont[s].is_none() {
                    slot_cont[s] = Some(sv);
                }
                let cont_ok = sv == SymByteVal::SlotArg(s)
                    || matches!(
                        sv,
                        SymByteVal::Int(0 | 1, ElemTy::Bool) | SymByteVal::Iv | SymByteVal::IvPlus1
                    );
                if !cont_ok {
                    return None;
                }
                if slot_cont[s] != Some(sv)
                    && !slot_cont_all_one_or_self[s]
                    && !slot_cont_all_zero_or_self[s]
                {
                    return None;
                }
            } else {
                if let Some(prev) = slot_hit[s]
                    && prev != sv
                {
                    return None;
                }
                slot_hit[s] = Some(sv);
            }
        }
    }

    let (bound_signed, bound_node) = bound_info?;
    let early_pre_inc = iv_hit_mode?;
    let pred_spec = classify_byte_hit_mask(hit_mask)?;

    let mut existing_flag_slot: Option<usize> = None;
    let mut ret_slots: Vec<(usize, RetHitVal)> = Vec::new();
    for s in 0..n_slots {
        if s == iv_slot || Some(s) == mem_slot {
            continue;
        }
        let arg = breg.arguments[s];
        let res = results_snapshot[s + 1];
        if res == arg {
            continue;
        }
        let arg_ty = func.nodes[arg].ty;
        if existing_flag_slot.is_none()
            && arg_ty == ElemTy::Bool
            && slot_cont_all_one_or_self[s]
            && slot_hit[s] == Some(SymByteVal::Int(0, ElemTy::Bool))
            && resolve_theta_input_const(func, theta_nid, s) == Some(1)
        {
            existing_flag_slot = Some(s);
            continue;
        }
        if arg_ty == ElemTy::Bool
            && slot_cont_all_zero_or_self[s]
            && slot_hit[s] == Some(SymByteVal::Int(1, ElemTy::Bool))
            && resolve_theta_input_const(func, theta_nid, s) == Some(0)
        {
            ret_slots.push((s, RetHitVal::Const(1, ElemTy::Bool)));
            continue;
        }
        if arg_ty == func.nodes[tb_i].ty
            && slot_cont[s] == Some(SymByteVal::Iv)
            && slot_hit[s] == Some(SymByteVal::Iv)
            && !region_uses_val(func, body, arg)
        {
            ret_slots.push((s, RetHitVal::DirectIv));
            continue;
        }
        if arg_ty == func.nodes[tb_i].ty
            && slot_cont[s] == Some(SymByteVal::IvPlus1)
            && slot_hit[s] == Some(SymByteVal::IvPlus1)
            && !region_uses_val(func, body, arg)
        {
            ret_slots.push((s, RetHitVal::DirectIvPlus1));
            continue;
        }
        if slot_cont[s] != Some(SymByteVal::SlotArg(s)) {
            return None;
        }
        let hit_val = match slot_hit[s] {
            Some(SymByteVal::Int(c, ty)) if ty == arg_ty => RetHitVal::Const(c, ty),
            Some(SymByteVal::Iv) if arg_ty == func.nodes[tb_i].ty => RetHitVal::Iv,
            Some(SymByteVal::IvPlus1) if arg_ty == func.nodes[tb_i].ty => RetHitVal::IvPlus1,
            _ => return None,
        };
        ret_slots.push((s, hit_val));
    }

    Some(DirectCmpPlan {
        bound_signed,
        bound_node,
        early_pre_inc,
        pred: PredBuild::ByteClass(pred_spec),
        existing_flag_slot,
        ret_slots,
    })
}

fn normalize_1buf_early_to_direct_cmp(
    func: &mut Function,
    theta_nid: NodeId,
    body: RegionId,
    dirty: &mut [bool],
) -> bool {
    if !scan_regions_pure_gammas(func, &[body], 0, Some(body)) {
        return false;
    }
    let parent_rid = func.nodes[theta_nid].region;
    let breg = &func.regions[body];
    if breg.results.len() != breg.arguments.len() + 1 {
        return false;
    }

    let mut loads = Vec::new();
    for &nid in &breg.nodes {
        if let Op::Load { buf, idx, .. } = func.nodes[nid].op {
            loads.push((nid, buf, unwrap_idx_and_cast(func, idx)));
        }
    }
    let Some(&(ld_node, buf, tb_i)) = loads.first() else {
        return false;
    };
    if !loads.iter().all(|&(_, b, idx)| b == buf && idx == tb_i) {
        return false;
    }
    let Some(iv_slot) = breg.arguments.iter().position(|&a| a == tb_i) else {
        return false;
    };
    if !func.nodes[tb_i].ty.is_int() || func.nodes[tb_i].ty == ElemTy::Bool {
        return false;
    }
    // Only normalize loops whose induction seed resolves to a non-negative constant;
    // monoid_avx2 requires const_eval_i64(init) >= 0 and scalar loops with runtime
    // `pos` seeds need no synthesized post-loop flag_slot/Select rewrite.
    if !resolve_theta_input_const(func, theta_nid, iv_slot).is_some_and(|c| c >= 0) {
        return false;
    }
    let mem_slot = breg
        .arguments
        .iter()
        .position(|&a| func.nodes[a].ty.is_mem_token());

    let Some(plan) = analyze_1buf_byte_class_plan(
        func, theta_nid, body, tb_i, iv_slot, mem_slot, buf,
    )
    .or_else(|| {
        analyze_single_gamma_dynamic_eq(func, theta_nid, body, ld_node, tb_i, iv_slot, mem_slot)
    }) else {
        return false;
    };
    let DirectCmpPlan {
        bound_signed,
        bound_node,
        early_pre_inc,
        pred,
        existing_flag_slot,
        ret_slots,
    } = plan;

    let gammas: Vec<NodeId> = func.regions[body]
        .nodes
        .iter()
        .copied()
        .filter(|&nid| matches!(func.nodes[nid].op, Op::Gamma { .. }))
        .collect();
    if gammas.is_empty()
        && let Some(fs) = existing_flag_slot
        && !early_pre_inc
        && matches!(func.regions[body].results.get(iv_slot + 1).copied(), Some(r) if matches!(func.nodes[r].op, Op::Add(a, b) if (a == tb_i && const_i64(func, b) == Some(1)) || (b == tb_i && const_i64(func, a) == Some(1))))
    {
        let flag_res = func.regions[body].results[fs + 1];
        let is_add_one = |nid: NodeId| {
            matches!(
                func.nodes[nid].op,
                Op::Add(a, b)
                    if (a == tb_i && const_i64(func, b) == Some(1))
                        || (b == tb_i && const_i64(func, a) == Some(1))
            )
        };
        let already_ret_selects = ret_slots.iter().all(|&(s, hit_kind)| {
            let r = func.regions[body].results[s + 1];
            r == flag_res
                || (hit_kind == RetHitVal::DirectIv && r == tb_i)
                || (hit_kind == RetHitVal::DirectIvPlus1 && is_add_one(r))
                || matches!(
                    func.nodes[r].op,
                    Op::Select { cond, t_val, f_val }
                        if cond == flag_res
                            && (t_val == func.regions[body].arguments[s]
                                || (func.nodes[r].ty == ElemTy::Bool
                                    && const_i64(func, t_val) == Some(0)
                                    && const_i64(func, f_val) == Some(1)))
                )
        });
        let already_cont = matches!(
            func.nodes[func.regions[body].results[0]].op,
            Op::BitAnd(a, b)
                if (a == flag_res && matches!(func.nodes[b].op, Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, _)))
                    || (b == flag_res && matches!(func.nodes[a].op, Op::Cmp(CmpKind::Ult | CmpKind::Lt, _, _)))
        );
        if already_ret_selects && already_cont {
            return false;
        }
    }

    let pred_node = match pred {
        PredBuild::ByteClass(pred_spec) => {
            let Some(p) = build_byte_class_pred_node(func, body, ld_node, pred_spec) else {
                return false;
            };
            p
        }
        PredBuild::DynamicCmp(cont_ck, lhs, rhs) => {
            let is_same = matches!(
                func.nodes
                    .iter()
                    .find(|n| n.region == body && n.op == Op::Cmp(cont_ck, lhs, rhs)),
                Some(_)
            );
            if is_same {
                func.nodes
                    .iter()
                    .find(|n| n.region == body && n.op == Op::Cmp(cont_ck, lhs, rhs))
                    .map(|n| n.id)
                    .unwrap()
            } else {
                func.push_node(body, ElemTy::Bool, Op::Cmp(cont_ck, lhs, rhs))
            }
        }
    };
    let iv_ty = func.nodes[tb_i].ty;
    let one = func.push_node(body, iv_ty, Op::ConstInt(1));
    let next_i = func.push_node(body, iv_ty, Op::Add(tb_i, one));
    let bck = if bound_signed {
        CmpKind::Lt
    } else {
        CmpKind::Ult
    };
    let new_bound_cmp = func.push_node(body, ElemTy::Bool, Op::Cmp(bck, next_i, bound_node));
    let new_cont = func.push_node(body, ElemTy::Bool, Op::BitAnd(pred_node, new_bound_cmp));
    func.regions[body].results[0] = new_cont;
    func.regions[body].results[iv_slot + 1] = next_i;

    let flag_slot = if let Some(fs) = existing_flag_slot {
        func.regions[body].results[fs + 1] = pred_node;
        fs
    } else {
        let init_true = func.push_node(parent_rid, ElemTy::Bool, Op::ConstInt(1));
        if let Some(pos) = func.regions[parent_rid]
            .nodes
            .iter()
            .position(|&id| id == theta_nid)
        {
            let popped = func.regions[parent_rid].nodes.pop();
            if let Some(nid) = popped {
                func.regions[parent_rid].nodes.insert(pos, nid);
            }
        }
        let fs = func.regions[body].arguments.len();
        let arg = func.push_node(
            body,
            ElemTy::Bool,
            Op::RegionArg {
                region: body,
                index: fs,
            },
        );
        func.regions[body].nodes.pop();
        func.regions[body].arguments.push(arg);
        func.regions[body].results.push(pred_node);
        if let Op::Theta {
            inputs, output_tys, ..
        } = &mut func.nodes[theta_nid].op
        {
            inputs.push(init_true);
            output_tys.push(ElemTy::Bool);
        }
        fs
    };

    if let Some(ms) = mem_slot {
        let m_arg = func.regions[body].arguments[ms];
        func.regions[body].results[ms + 1] = m_arg;
    }
    let mut hit_flag_info: Option<(usize, bool)> = existing_flag_slot.map(|fs| (fs, false));
    for &(rs, ref hk) in &ret_slots {
        if hit_flag_info.is_none()
            && let RetHitVal::Const(c, ElemTy::Bool) = hk
        {
            hit_flag_info = Some((rs, *c != 0));
        }
    }
    for (ret_slot, hit_kind) in ret_slots {
        let r_arg = func.regions[body].arguments[ret_slot];
        let mut emitted = None;
        if matches!(hit_kind, RetHitVal::DirectIv)
            && !(resolve_theta_input_const(func, theta_nid, ret_slot) == Some(0)
                && direct_iv_only_used_on_hit(func, theta_nid, ret_slot, hit_flag_info))
        {
            emitted = Some(tb_i);
        } else if matches!(hit_kind, RetHitVal::DirectIvPlus1) {
            emitted = Some(next_i);
        } else if func.nodes[r_arg].ty == ElemTy::Bool
            && let Some(init_c) = resolve_theta_input_const(func, theta_nid, ret_slot)
            && let RetHitVal::Const(hit_c, ElemTy::Bool) = hit_kind
        {
            let init_b = init_c != 0;
            let hit_b = hit_c != 0;
            if init_b && !hit_b {
                emitted = Some(pred_node);
            }
        }
        let res_node = emitted.unwrap_or_else(|| {
            let f_val = match hit_kind {
                RetHitVal::Const(c, ty) => func.push_node(body, ty, Op::ConstInt(c)),
                RetHitVal::Iv | RetHitVal::DirectIv => tb_i,
                RetHitVal::IvPlus1 | RetHitVal::DirectIvPlus1 => next_i,
            };
            func.push_node(
                body,
                func.nodes[r_arg].ty,
                Op::Select {
                    cond: pred_node,
                    t_val: r_arg,
                    f_val,
                },
            )
        });
        func.regions[body].results[ret_slot + 1] = res_node;
    }

    let gamma_set: BTreeSet<NodeId> = gammas.iter().copied().collect();
    func.regions[body].nodes.retain(|&id| {
        !gamma_set.contains(&id)
            && !matches!(func.nodes[id].op, Op::Project { owner, .. } if gamma_set.contains(&owner))
    });
    if theta_nid < dirty.len() {
        dirty[theta_nid] = true;
    }
    for g in gammas {
        if g < dirty.len() {
            dirty[g] = true;
        }
    }

    if early_pre_inc {
        let iv_projs: Vec<NodeId> = func.regions[parent_rid]
            .nodes
            .iter()
            .copied()
            .filter(|&id| {
                matches!(
                    func.nodes[id].op,
                    Op::Project { owner, index } if owner == theta_nid && index == iv_slot
                )
            })
            .collect();
        if !iv_projs.is_empty() {
            let place_after = |nodes: &mut Vec<NodeId>, anchor: NodeId, new_id: NodeId| {
                if let Some(pos) = nodes[..nodes.len().saturating_sub(1)]
                    .iter()
                    .position(|&id| id == anchor)
                    && nodes.last() == Some(&new_id)
                {
                    nodes.pop();
                    nodes.insert(pos + 1, new_id);
                }
            };
            let flag_proj_out = func.push_node(
                parent_rid,
                ElemTy::Bool,
                Op::Project {
                    owner: theta_nid,
                    index: flag_slot,
                },
            );
            place_after(
                &mut func.regions[parent_rid].nodes,
                theta_nid,
                flag_proj_out,
            );
            let one_out = func.push_node(parent_rid, iv_ty, Op::ConstInt(1));
            place_after(&mut func.regions[parent_rid].nodes, flag_proj_out, one_out);
            let mut created = BTreeSet::from([flag_proj_out, one_out]);
            for proj_id in iv_projs {
                let dec = func.push_node(parent_rid, iv_ty, Op::Sub(proj_id, one_out));
                place_after(&mut func.regions[parent_rid].nodes, proj_id, dec);
                let sel = func.push_node(
                    parent_rid,
                    iv_ty,
                    Op::Select {
                        cond: flag_proj_out,
                        t_val: proj_id,
                        f_val: dec,
                    },
                );
                place_after(&mut func.regions[parent_rid].nodes, dec, sel);
                created.insert(dec);
                created.insert(sel);
                let p_nodes = func.regions[parent_rid].nodes.clone();
                for nid in p_nodes {
                    if !created.contains(&nid) {
                        remap_op_ids(&mut func.nodes[nid].op, |id| {
                            if id == proj_id { sel } else { id }
                        });
                    }
                }
                for res in &mut func.regions[parent_rid].results {
                    if *res == proj_id {
                        *res = sel;
                    }
                }
            }
        }
    }

    true
}

/// Runs proven-safety discharge and compound-`Gamma` normalization on pure
/// read-only `U8`/`I8` scan `Op::Theta` loops for `struct_soa::apply_pipeline`.
pub(crate) fn normalize_byte_scans_for_pipeline(
    func: &Function,
    fix: &FunctionFixpoint,
) -> Result<Option<(Function, FunctionFixpoint, BTreeMap<NodeId, NodeId>)>, DangerSignal> {
    let proven_obs: BTreeSet<(RegionId, NodeId)> = fix
        .witness
        .obligations
        .iter()
        .map(|ob| (ob.region, ob.node))
        .collect();

    super::run_pipeline_transform(func, |out, dirty| {
        let mut changed = false;
        let thetas: Vec<(NodeId, RegionId)> = out
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                Op::Theta { body, .. } => Some((n.id, body)),
                _ => None,
            })
            .collect();
        if thetas.len() != 1 {
            return false;
        }

        for (theta_nid, body) in thetas {
            let mut scan_regs = Vec::new();
            let mut loads = Vec::new();
            let Some(max_depth) =
                collect_scan_regions_if_readonly_u8(out, body, &mut scan_regs, &mut loads)
            else {
                continue;
            };
            if loads.is_empty() {
                continue;
            }
            let iter_snap = (max_depth > 4).then(|| (out.clone(), dirty.to_vec(), changed));
            if discharge_proven_scan_safety(out, theta_nid, &scan_regs, &proven_obs, dirty) {
                changed = true;
            }
            let t_inputs = match &out.nodes[theta_nid].op {
                Op::Theta { inputs, .. } => inputs.clone(),
                _ => continue,
            };
            if flatten_scan_theta_inner_gammas(out, &t_inputs, body, Some(dirty)) {
                if theta_nid < dirty.len() {
                    dirty[theta_nid] = true;
                }
                changed = true;
            }
            let inline_snap = (max_depth <= 4).then(|| (out.clone(), dirty.to_vec(), changed));
            let inlined = try_inline_single_proven_bound_gamma(out, theta_nid, body, dirty);
            if inlined {
                changed = true;
            }
            let buf_count = loads
                .iter()
                .map(|&(_, b, _)| b)
                .collect::<BTreeSet<_>>()
                .len();
            if buf_count == 1 && normalize_1buf_early_to_direct_cmp(out, theta_nid, body, dirty) {
                changed = true;
            } else if let Some((s_out, s_dirty, s_changed)) = iter_snap {
                *out = s_out;
                dirty.copy_from_slice(&s_dirty);
                changed = s_changed;
            } else if inlined && let Some((s_out, s_dirty, s_changed)) = inline_snap {
                *out = s_out;
                dirty.copy_from_slice(&s_dirty);
                changed = s_changed;
            }
        }
        changed
    })
}
