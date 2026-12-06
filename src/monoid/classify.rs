//! Linear-time (`O(V)`) RVSDG `Theta` structural locator, body scanner,
//! induction-variable extractor, and carried-slot analyzer.

use std::collections::BTreeSet;

use crate::ir::{BufAccess, CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::const_eval::{
    const_eval_i64, const_i64, is_cold_fail_branch, is_post_exit_cold_gamma, is_safe_gamma,
    resolve_to_root, unwrap_cast_only, unwrap_gamma_branch_arg,
};
use super::consts::{MAX_BOUND_CONJUNCTS, MAX_OUTER_GAMMA_DEPTH, MAX_SLICE_ARGS};
use super::helpers::contains_nested_theta;
use super::types::{BodyInventory, EarlyFlagSpec, IvSpec, ThetaLoc};

/// Locates the unique counted `Op::Theta` inside `func` by descending through
/// at most `MAX_OUTER_GAMMA_DEPTH` outer guard `Op::Gamma`s.
pub fn locate_theta_site(func: &Function) -> Option<ThetaLoc> {
    let mut chain = Vec::new();
    let mut post_gammas = Vec::new();
    descend_guard_gammas(func, func.root_region, 0, &mut chain, &mut post_gammas)
}

fn descend_guard_gammas(
    func: &Function,
    region_id: RegionId,
    depth: usize,
    chain: &mut Vec<(NodeId, usize)>,
    post_gammas: &mut Vec<NodeId>,
) -> Option<ThetaLoc> {
    let reg = &func.regions[region_id];
    let mut thetas = Vec::new();
    let mut gammas = Vec::new();
    let mut host_positions = Vec::new();
    for (pos, &nid) in reg.nodes.iter().enumerate() {
        match func.nodes[nid].op {
            Op::Theta { .. } => thetas.push((pos, nid)),
            Op::Gamma { .. } => gammas.push((pos, nid)),
            Op::HostEffect { .. } if depth > 0 => host_positions.push(pos),
            Op::Store { .. } | Op::Alloc { .. } | Op::Free { .. } if depth > 0 => return None,
            _ => {}
        }
    }

    if thetas.len() == 1 {
        let (theta_pos, theta_node) = thetas[0];
        if host_positions.iter().any(|&hp| hp < theta_pos) {
            return None;
        }
        if !gammas
            .iter()
            .all(|&(g_pos, g_id)| g_pos > theta_pos && is_post_exit_cold_gamma(func, g_id))
        {
            return None;
        }
        let Op::Theta { inputs, body, .. } = &func.nodes[theta_node].op else {
            return None;
        };
        let mut all_posts: Vec<NodeId> = gammas.iter().map(|&(_, g)| g).collect();
        all_posts.extend(post_gammas.iter().copied());
        return Some(ThetaLoc {
            theta_node,
            theta_body: *body,
            theta_inputs: inputs.clone(),
            outer_gamma: chain.first().map(|&(g, _)| g),
            outer_gamma_chain: chain.clone(),
            post_exit_gammas: all_posts,
        });
    }

    if !thetas.is_empty() || depth >= MAX_OUTER_GAMMA_DEPTH {
        return None;
    }

    for &(g_pos, gamma_node) in &gammas {
        if host_positions.iter().any(|&hp| hp < g_pos) {
            continue;
        }
        let siblings_ok = gammas
            .iter()
            .filter(|&&(op, _)| op != g_pos)
            .all(|&(op, gid)| is_safe_gamma(func, gid, op > g_pos));
        if !siblings_ok {
            continue;
        }
        let Op::Gamma { branches, .. } = &func.nodes[gamma_node].op else {
            continue;
        };
        if branches.len() != 2 {
            continue;
        }
        let br0_has_theta = contains_nested_theta(func, branches[0], 0);
        let br1_has_theta = contains_nested_theta(func, branches[1], 0);
        let cont_br = match (br0_has_theta, br1_has_theta) {
            (true, false) if is_cold_fail_branch(func, branches[1], 0) => 0,
            (false, true) if is_cold_fail_branch(func, branches[0], 0) => 1,
            _ => continue,
        };

        let saved_chain = chain.len();
        let saved_posts = post_gammas.len();
        chain.push((gamma_node, cont_br));
        post_gammas.extend(
            gammas
                .iter()
                .filter(|&&(op, _)| op > g_pos)
                .map(|&(_, gid)| gid),
        );
        if let Some(loc) =
            descend_guard_gammas(func, branches[cont_br], depth + 1, chain, post_gammas)
        {
            return Some(loc);
        }
        chain.truncate(saved_chain);
        post_gammas.truncate(saved_posts);
    }

    None
}

/// Scans `body` for safe memory accesses, shallow inner `Gamma`s, and mutated slots.
pub fn scan_theta_body(
    func: &Function,
    body: RegionId,
    theta_inputs: &[NodeId],
) -> Option<BodyInventory> {
    let breg = &func.regions[body];
    if breg.arguments.len() != theta_inputs.len() || breg.results.len() != theta_inputs.len() + 1 {
        return None;
    }

    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut inner_gammas = Vec::new();

    for &nid in &breg.nodes {
        if !collect_safe_mem_node(func, nid, &mut loads, &mut stores, &mut inner_gammas, 0) {
            return None;
        }
    }
    if loads.is_empty() && stores.is_empty() {
        return None;
    }

    // Fail closed on read/write aliasing or same-group mutable hazards.
    let mut read_bufs = BTreeSet::new();
    let mut read_groups = BTreeSet::new();
    for &(b, _) in &loads {
        let decl = func.bufs.get(usize::from(b))?;
        read_bufs.insert(b);
        read_groups.insert(decl.alias_group);
    }
    for &(b, _, _) in &stores {
        let decl = func.bufs.get(usize::from(b))?;
        if matches!(decl.access, BufAccess::ReadOnly | BufAccess::LookupTable(_))
            || read_bufs.contains(&b)
            || read_groups.contains(&decl.alias_group)
        {
            return None;
        }
    }
    if read_bufs.len() + stores.len() > MAX_SLICE_ARGS * 8 {
        return None;
    }

    let mut mut_slots = Vec::new();
    for slot in 0..theta_inputs.len() {
        let arg = breg.arguments[slot];
        let res = breg.results[slot + 1];
        if !func.nodes[arg].ty.is_mem_token() && res != arg {
            mut_slots.push(slot);
        }
    }

    Some(BodyInventory {
        loads,
        stores,
        inner_gammas,
        mut_slots,
    })
}

fn collect_safe_mem_node(
    func: &Function,
    nid: NodeId,
    loads: &mut Vec<(u8, NodeId)>,
    stores: &mut Vec<(u8, NodeId, NodeId)>,
    inner_gammas: &mut Vec<NodeId>,
    depth: u8,
) -> bool {
    match &func.nodes[nid].op {
        Op::HostEffect { .. }
        | Op::Theta { .. }
        | Op::Alloc { .. }
        | Op::Free { .. }
        | Op::CheckGen { .. }
        | Op::SafetyAssert { .. }
        | Op::Div(..)
        | Op::Rem(..) => return false,
        Op::Load { buf, idx, .. } => loads.push((*buf, *idx)),
        Op::Store { buf, idx, val, .. } => stores.push((*buf, *idx, *val)),
        Op::Gamma { branches, .. } => {
            if depth >= 1 || branches.len() != 2 {
                return false;
            }
            inner_gammas.push(nid);
            for &br in branches {
                for &bn in &func.regions[br].nodes {
                    if !collect_safe_mem_node(func, bn, loads, stores, inner_gammas, depth + 1) {
                        return false;
                    }
                }
            }
        }
        _ => {}
    }
    true
}

fn is_cont_flag_result(
    func: &Function,
    loc: &ThetaLoc,
    body: RegionId,
    gamma_node: NodeId,
    br_reg: RegionId,
    res_node: NodeId,
    flag_proj: NodeId,
) -> bool {
    let unwrapped = unwrap_gamma_branch_arg(func, gamma_node, br_reg, res_node);
    if const_i64(func, unwrapped) == Some(1) {
        return true;
    }
    if let Op::RegionArg { region, index } = func.nodes[unwrapped].op
        && region == body
        && func.regions[body].results.get(index + 1).copied() == Some(flag_proj)
    {
        return resolve_to_root(func, loc, loc.theta_inputs[index])
            .and_then(|r| const_i64(func, r))
            == Some(1);
    }
    false
}

fn match_early_flag_project(
    func: &Function,
    loc: &ThetaLoc,
    body: RegionId,
    flag_proj: NodeId,
) -> Option<EarlyFlagSpec> {
    if func.nodes[flag_proj].ty != ElemTy::Bool {
        return None;
    }
    let Op::Project { owner, index } = func.nodes[flag_proj].op else {
        return None;
    };
    if func.nodes[owner].region != body {
        return None;
    }
    let Op::Gamma { branches, .. } = &func.nodes[owner].op else {
        return None;
    };
    if branches.len() != 2 {
        return None;
    }

    let r0 = *func.regions[branches[0]].results.get(index)?;
    let r1 = *func.regions[branches[1]].results.get(index)?;
    let r0_u = unwrap_gamma_branch_arg(func, owner, branches[0], r0);
    let r1_u = unwrap_gamma_branch_arg(func, owner, branches[1], r1);
    let (cont_br, early_br) = if const_i64(func, r0_u) == Some(0)
        && is_cont_flag_result(func, loc, body, owner, branches[1], r1, flag_proj)
    {
        (1, 0)
    } else if const_i64(func, r1_u) == Some(0)
        && is_cont_flag_result(func, loc, body, owner, branches[0], r0, flag_proj)
    {
        (0, 1)
    } else {
        return None;
    };

    let breg = &func.regions[body];
    let flag_slot = breg.results.iter().skip(1).position(|&r| r == flag_proj);
    if let Some(fs) = flag_slot
        && resolve_to_root(func, loc, loc.theta_inputs[fs]).and_then(|r| const_eval_i64(func, r))
            != Some(1)
    {
        return None;
    }
    Some(EarlyFlagSpec {
        gamma_node: owner,
        cont_br,
        early_br,
        flag_slot,
        direct_cmp: None,
    })
}

fn match_direct_early_flag(
    func: &Function,
    loc: &ThetaLoc,
    body: RegionId,
    cmp_node: NodeId,
) -> Option<EarlyFlagSpec> {
    if func.nodes[cmp_node].ty != ElemTy::Bool {
        return None;
    }
    let breg = &func.regions[body];
    let flag_slot = breg.results.iter().skip(1).position(|&r| r == cmp_node)?;
    if func.nodes[breg.arguments[flag_slot]].ty != ElemTy::Bool {
        return None;
    }
    let init_ok = resolve_to_root(func, loc, loc.theta_inputs[flag_slot])
        .and_then(|r| const_eval_i64(func, r))
        == Some(1);
    init_ok.then_some(EarlyFlagSpec {
        gamma_node: cmp_node,
        cont_br: 1,
        early_br: 0,
        flag_slot: Some(flag_slot),
        direct_cmp: Some(cmp_node),
    })
}

fn collect_conjunctive_cmps(
    func: &Function,
    loc: &ThetaLoc,
    body: RegionId,
    root: NodeId,
    out: &mut Vec<(CmpKind, NodeId, NodeId)>,
    early_flag: &mut Option<EarlyFlagSpec>,
) -> bool {
    let mut stack = vec![root];
    let mut visited = BTreeSet::new();
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) || visited.len() > MAX_BOUND_CONJUNCTS * 2 {
            return false;
        }
        if func.nodes[nid].region != body {
            return false;
        }
        match func.nodes[nid].op {
            Op::BitAnd(a, b) if func.nodes[nid].ty == ElemTy::Bool => {
                stack.push(b);
                stack.push(a);
            }
            Op::Cmp(CmpKind::Eq | CmpKind::Ne, _, _) if early_flag.is_none() => {
                let Some(ef) = match_direct_early_flag(func, loc, body, nid) else {
                    return false;
                };
                *early_flag = Some(ef);
            }
            Op::Cmp(ck, l, r) => {
                let norm = match ck {
                    CmpKind::Ult | CmpKind::Lt => (ck, l, r),
                    CmpKind::Ugt => (CmpKind::Ult, r, l),
                    CmpKind::Gt => (CmpKind::Lt, r, l),
                    _ => return false,
                };
                out.push(norm);
                if out.len() > MAX_BOUND_CONJUNCTS {
                    return false;
                }
            }
            Op::Project { .. } if early_flag.is_none() => {
                let Some(ef) = match_early_flag_project(func, loc, body, nid) else {
                    return false;
                };
                *early_flag = Some(ef);
            }
            _ => return false,
        }
    }
    !out.is_empty()
}

fn match_iv_step(
    func: &Function,
    next_i_node: NodeId,
    tb_i: NodeId,
    early_flag: Option<EarlyFlagSpec>,
) -> Option<u8> {
    if let Op::Add(ia, ib) = func.nodes[next_i_node].op {
        let step_c = if ia == tb_i {
            const_i64(func, ib)?
        } else if ib == tb_i {
            const_i64(func, ia)?
        } else {
            return None;
        };
        return u8::try_from(step_c).ok().filter(|&s| s >= 1);
    }
    if let Op::Select { cond, t_val, f_val } = func.nodes[next_i_node].op {
        if unwrap_cast_only(func, f_val) != tb_i {
            return None;
        }
        let Op::Cmp(ck, l, r) = func.nodes[cond].op else {
            return None;
        };
        let cond_ok = match ck {
            CmpKind::Ult | CmpKind::Lt => unwrap_cast_only(func, l) == tb_i,
            CmpKind::Ugt | CmpKind::Gt => unwrap_cast_only(func, r) == tb_i,
            _ => false,
        };
        if !cond_ok {
            return None;
        }
        let Op::Add(ia, ib) = func.nodes[t_val].op else {
            return None;
        };
        let step_c = if ia == tb_i {
            const_i64(func, ib)?
        } else if ib == tb_i {
            const_i64(func, ia)?
        } else {
            return None;
        };
        return (step_c == 1).then_some(1);
    }

    let ef = early_flag?;
    if ef.direct_cmp.is_some() {
        return None;
    }
    let Op::Project { owner, index } = func.nodes[next_i_node].op else {
        return None;
    };
    if owner != ef.gamma_node {
        return None;
    }
    let Op::Gamma { branches, .. } = &func.nodes[owner].op else {
        return None;
    };
    let cont_reg = *branches.get(ef.cont_br)?;
    let early_reg = *branches.get(ef.early_br)?;
    let cont_iv = *func.regions[cont_reg].results.get(index)?;
    let Op::Add(ia, ib) = func.nodes[cont_iv].op else {
        return None;
    };
    let ia_u = unwrap_gamma_branch_arg(func, owner, cont_reg, ia);
    let ib_u = unwrap_gamma_branch_arg(func, owner, cont_reg, ib);
    let step_c = if ia_u == tb_i {
        const_i64(func, ib_u)?
    } else if ib_u == tb_i {
        const_i64(func, ia_u)?
    } else {
        return None;
    };
    if step_c != 1 {
        return None;
    }
    let early_iv = *func.regions[early_reg].results.get(index)?;
    let early_u = unwrap_gamma_branch_arg(func, owner, early_reg, early_iv);
    let early_ok = if early_u == tb_i {
        true
    } else if let Op::Add(ea, eb) = func.nodes[early_u].op {
        let ea_u = unwrap_gamma_branch_arg(func, owner, early_reg, ea);
        let eb_u = unwrap_gamma_branch_arg(func, owner, early_reg, eb);
        (ea_u == tb_i && const_i64(func, eb_u) == Some(1))
            || (eb_u == tb_i && const_i64(func, ea_u) == Some(1))
    } else {
        false
    };
    early_ok.then_some(1)
}

#[derive(Clone, Copy)]
struct IvCandidate {
    slot: usize,
    tb_i: NodeId,
    stride: u8,
    init_val: i64,
    is_batch_check_pos: bool,
}

fn match_iv_candidate_for_lhs(
    func: &Function,
    loc: &ThetaLoc,
    lhs: NodeId,
    early_flag: Option<EarlyFlagSpec>,
    has_unguarded_load: bool,
) -> Option<IvCandidate> {
    let breg = &func.regions[loc.theta_body];
    let (next_i_target, is_batch_check_pos, is_pre_step_tb) =
        if breg.results.iter().skip(1).any(|&r| r == lhs) {
            (lhs, false, false)
        } else if let Op::Add(a, b) = func.nodes[lhs].op {
            if breg.results.iter().skip(1).any(|&r| r == a) && const_i64(func, b).is_some() {
                (a, true, false)
            } else if breg.results.iter().skip(1).any(|&r| r == b) && const_i64(func, a).is_some() {
                (b, true, false)
            } else {
                return None;
            }
        } else if !has_unguarded_load && breg.arguments.contains(&lhs) {
            (lhs, false, true)
        } else {
            return None;
        };

    breg.results
        .iter()
        .skip(1)
        .enumerate()
        .find_map(|(slot, &r)| {
            let tb_i = breg.arguments[slot];
            if is_pre_step_tb {
                if tb_i != next_i_target || !matches!(func.nodes[r].op, Op::Select { .. }) {
                    return None;
                }
            } else if r != next_i_target {
                return None;
            }
            let init_root = resolve_to_root(func, loc, loc.theta_inputs[slot])?;
            let init_val = const_eval_i64(func, init_root)?;
            if init_val < 0 {
                return None;
            }
            let stride = match_iv_step(func, r, tb_i, early_flag)?;
            if stride != 1 && !(is_batch_check_pos && stride == 8) {
                return None;
            }
            Some(IvCandidate {
                slot,
                tb_i,
                stride,
                init_val,
                is_batch_check_pos,
            })
        })
}

fn resolve_bound_node(
    func: &Function,
    loc: &ThetaLoc,
    rhs: NodeId,
    iv_slots: &[usize],
) -> Option<NodeId> {
    let breg = &func.regions[loc.theta_body];
    if const_i64(func, rhs).is_some() || matches!(func.nodes[rhs].op, Op::SliceLen(_)) {
        return Some(rhs);
    }
    if let Op::RegionArg { region, index } = func.nodes[rhs].op
        && region == loc.theta_body
    {
        if iv_slots.contains(&index) || breg.results[index + 1] != rhs {
            return None;
        }
    } else if func.nodes[rhs].region == loc.theta_body {
        return None;
    }
    resolve_to_root(func, loc, rhs)
}

/// Extracts the primary (and optional lockstep secondary) induction variable,
/// conjunctive upper bounds, signedness, and early-exit continuation flag.
pub fn extract_iv_and_bounds(func: &Function, loc: &ThetaLoc) -> Option<IvSpec> {
    let breg = &func.regions[loc.theta_body];
    let cont_node = *breg.results.first()?;
    let mut cmps = Vec::new();
    let mut early_flag = None;
    if !collect_conjunctive_cmps(
        func,
        loc,
        loc.theta_body,
        cont_node,
        &mut cmps,
        &mut early_flag,
    ) {
        return None;
    }

    let signed_cmp = cmps.iter().any(|c| c.0 == CmpKind::Lt);
    let has_unguarded_load = breg
        .nodes
        .iter()
        .any(|&nid| matches!(func.nodes[nid].op, Op::Load { .. }));

    let mut cands: Vec<IvCandidate> = Vec::new();
    let mut cmp_slots: Vec<usize> = Vec::with_capacity(cmps.len());
    for &(_, lhs, _) in &cmps {
        let cand = match_iv_candidate_for_lhs(func, loc, lhs, early_flag, has_unguarded_load)?;
        if !cands.iter().any(|c| c.slot == cand.slot) {
            cands.push(cand);
        }
        cmp_slots.push(cand.slot);
    }
    if cands.is_empty() || cands.len() > 2 {
        return None;
    }
    let primary = cands[0];
    if cands.len() == 2 {
        let sec = cands[1];
        if primary.stride != 1
            || sec.stride != 1
            || primary.is_batch_check_pos
            || sec.is_batch_check_pos
            || sec.init_val != primary.init_val
        {
            return None;
        }
    }

    let all_iv_slots: Vec<usize> = cands.iter().map(|c| c.slot).collect();
    let mut bound_nodes = Vec::with_capacity(cmps.len());
    let mut bounds_by_slot: [Vec<NodeId>; 2] = [Vec::new(), Vec::new()];
    for (idx, &(_, _, rhs)) in cmps.iter().enumerate() {
        let root_bound = resolve_bound_node(func, loc, rhs, &all_iv_slots)?;
        if primary.init_val > 0
            && let Some(b) = const_eval_i64(func, root_bound)
            && b <= primary.init_val
        {
            return None;
        }
        let pos = usize::from(cands.len() == 2 && cmp_slots[idx] == cands[1].slot);
        if !bounds_by_slot[pos].contains(&root_bound) {
            bounds_by_slot[pos].push(root_bound);
        }
        if !bound_nodes.contains(&root_bound) {
            bound_nodes.push(root_bound);
        }
    }
    if cands.len() == 2 && bounds_by_slot[0] != bounds_by_slot[1] {
        return None;
    }

    let extra_iv_slots = if cands.len() == 2 {
        vec![(cands[1].slot, cands[1].tb_i)]
    } else {
        Vec::new()
    };

    Some(IvSpec {
        iv_slot: primary.slot,
        tb_i: primary.tb_i,
        iv_stride: primary.stride,
        init_val: primary.init_val,
        extra_iv_slots,
        signed_cmp,
        bound_nodes,
        early_flag,
    })
}

fn is_non_carried_slot(
    func: &Function,
    body: RegionId,
    gamma_node: NodeId,
    cont_br: usize,
    slot: usize,
) -> bool {
    let breg = &func.regions[body];
    let tb_arg = breg.arguments[slot];
    let next_val = breg.results[slot + 1];
    let mut ops = Vec::new();
    if breg.results.first() == Some(&tb_arg) {
        return false;
    }

    let proj_idx = match func.nodes[next_val].op {
        Op::Project { owner, index } if owner == gamma_node => Some(index),
        _ => None,
    };
    let mut forwarded_to_proj = false;

    for &nid in &breg.nodes {
        if nid == gamma_node {
            let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes[gamma_node].op
            else {
                return false;
            };
            if *pred == tb_arg {
                return false;
            }
            let Some(&cont_reg) = branches.get(cont_br) else {
                return false;
            };
            let cont_breg = &func.regions[cont_reg];
            for (inp_idx, &inp) in inputs.iter().enumerate() {
                if inp != tb_arg {
                    continue;
                }
                let br_arg = cont_breg.arguments[inp_idx];
                for &bn in &cont_breg.nodes {
                    ops.clear();
                    func.nodes[bn].op.operands(&mut ops);
                    if ops.contains(&br_arg) {
                        return false;
                    }
                }
                for (ri, &res) in cont_breg.results.iter().enumerate() {
                    if res == br_arg {
                        if proj_idx != Some(ri) {
                            return false;
                        }
                        forwarded_to_proj = true;
                    }
                }
            }
            continue;
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        if ops.contains(&tb_arg) {
            return false;
        }
        if let Op::Gamma { branches, .. } = &func.nodes[nid].op {
            for &br in branches {
                for &bn in &func.regions[br].nodes {
                    ops.clear();
                    func.nodes[bn].op.operands(&mut ops);
                    if ops.contains(&tb_arg) {
                        return false;
                    }
                }
            }
        }
    }

    if forwarded_to_proj {
        for &nid in &breg.nodes {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            if ops.contains(&next_val) {
                return false;
            }
        }
        if breg.results.first() == Some(&next_val) {
            return false;
        }
    }
    true
}

/// Returns the non-IV, carried-state mutated slots in `loc.theta_body`.
pub fn active_non_iv_mut_slots(
    func: &Function,
    loc: &ThetaLoc,
    inv: &BodyInventory,
    iv: &IvSpec,
) -> Vec<usize> {
    inv.mut_slots
        .iter()
        .copied()
        .filter(|&s| {
            if s == iv.iv_slot || iv.extra_iv_slots.iter().any(|&(es, _)| es == s) {
                return false;
            }
            let Some(ef) = iv.early_flag else {
                return true;
            };
            if ef.flag_slot == Some(s) {
                return false;
            }
            if ef.direct_cmp.is_some() {
                return true;
            }
            !is_non_carried_slot(func, loc.theta_body, ef.gamma_node, ef.cont_br, s)
        })
        .collect()
}
