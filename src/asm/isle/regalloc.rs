//! Fallback `RegMap` allocation and packed-SIMD base register assignment.

use std::collections::BTreeMap;

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    RegionId, RegionKind,
};

use super::sequentialize_parallel_moves;

fn spill_err(profile: ArchProfile, peak_gprs: usize, peak_vecs: usize) -> DangerSignal {
    let b = profile.budget();
    DangerSignal::RegisterSpill {
        profile,
        peak_gprs,
        max_gprs: b.max_gprs,
        peak_vecs,
        max_vecs: b.max_vecs,
    }
}

fn push_cs(profile: ArchProfile, out: &mut Vec<PhysReg>, r: PhysReg) {
    if profile.is_callee_saved(r) && !out.contains(&r) {
        out.push(r);
    }
}

fn pop_caller_saved_gpr(profile: ArchProfile, free: &mut Vec<u8>) -> Option<u8> {
    if let Some(pos) = free
        .iter()
        .rposition(|&r| !profile.is_callee_saved(PhysReg::gpr(r)))
    {
        Some(free.remove(pos))
    } else {
        free.pop()
    }
}

pub(super) fn pack_caller_saved_gprs(state: &mut super::lower::zerod_state::ZeroDState<'_>) {
    let reg_has_host = state.reg_has_host_effects();

    let mut cs_nodes: Vec<(u8, NodeId)> = state
        .work_map
        .assignments
        .iter()
        .filter_map(|(&nid, &r)| {
            (r.class == RegClass::Gpr
                && state.profile.is_callee_saved(r)
                && !super::lower::spc_verify::is_root_arg(state.func, nid)
                && !state.work_map.stack_slots.contains_key(&nid)
                && !state.aliases.contains_key(&nid)
                && !state.node_crosses_host_effect(&reg_has_host, nid)
                && !matches!(
                    state.func.nodes[nid].op,
                    Op::Project { owner, .. } if state.conflict_owners.contains(&owner)
                ))
            .then_some((r.index, nid))
        })
        .collect();
    cs_nodes.sort_unstable();
    let mut changed = false;
    for (_, nid) in cs_nodes {
        let rid = state.func.nodes[nid].region;
        let cur_idx = state.work_map.assignments.get(&nid).map(|r| r.index);
        let freed = cur_idx.filter(|&i| state.global_gpr_counts[usize::from(i)] <= 1);
        for g in 0..state.max_gprs {
            let target = PhysReg::gpr(g as u8);
            if state.profile.is_callee_saved(target) || !state.can_assign_gpr_in_reg(g) {
                continue;
            }
            if !(state.has_free_scratches_after(freed, Some(g as u8))
                || state.global_gpr_counts[g] > 0)
            {
                continue;
            }
            if state.node_can_take_gpr(nid, target, &[])
                && state.collect_theta_back_conflicts(rid, nid, target)
            {
                state.set_node_assignment(nid, target);
                changed = true;
                break;
            }
        }
    }
    if changed {
        let post = state.liveness.region_post_order.clone();
        for rid in post {
            state.recompute_region_written_mask(rid);
        }
        state.refresh_enclosing_masks();
    }
}

fn alloc_seq_gpr(
    profile: ArchProfile,
    next_gpr: &mut usize,
    limit: usize,
    reserve_rbp: bool,
    peak: &mut usize,
) -> Result<PhysReg, DangerSignal> {
    if reserve_rbp && *next_gpr == 9 {
        *next_gpr += 1;
    }
    if *next_gpr >= limit {
        return Err(spill_err(profile, *next_gpr + 1, 0));
    }
    let r = PhysReg::gpr(*next_gpr as u8);
    *next_gpr += 1;
    *peak = (*peak).max(*next_gpr);
    Ok(r)
}

/// Builds a conflict-free `RegMap` when the caller has not supplied one from `zero-opt`.
pub fn default_reg_map(func: &Function, profile: ArchProfile) -> Result<RegMap, DangerSignal> {
    let budget = profile.budget();
    let max_gpr = budget.max_gprs.max(6);
    let max_vec = budget.max_vecs.max(4);
    let is_x86 = matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512);
    let has_host = is_x86
        && func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }));
    let gpr_limit = max_gpr.saturating_sub(if has_host { 2 } else { 1 });
    let mut map = RegMap {
        profile,
        scratch_gpr: Some(PhysReg::gpr(gpr_limit as u8)),
        scratch_vec: Some(PhysReg::vec((max_vec - 1) as u8)),
        ..RegMap::default()
    };

    let root = &func.regions[func.root_region];
    let buf_abi: usize = func
        .bufs
        .iter()
        .map(|b| 1 + usize::from(b.known_len().is_none() && b.lanes == 0))
        .sum();
    let sc_abi = root
        .arguments
        .iter()
        .enumerate()
        .filter(|&(i, &a)| {
            !func.nodes[a].ty.is_mem_token() && func.params.get(i).and_then(|p| p.buf).is_none()
        })
        .count();
    let reserve_rbp = is_x86 && (buf_abi + sc_abi) > 6;

    let mut next_gpr = 0usize;
    for b in &func.bufs {
        let r = alloc_seq_gpr(
            profile,
            &mut next_gpr,
            gpr_limit,
            reserve_rbp,
            &mut map.peak_gprs,
        )?;
        map.buf_regs.insert(b.id, r);
    }
    for (idx, &arg_id) in root.arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        if node.ty.is_mem_token() || func.params.get(idx).and_then(|p| p.buf).is_some() {
            continue;
        }
        let r = if node.ty.is_float() {
            PhysReg::vec(0)
        } else {
            alloc_seq_gpr(
                profile,
                &mut next_gpr,
                gpr_limit,
                reserve_rbp,
                &mut map.peak_gprs,
            )?
        };
        map.assignments.insert(arg_id, r);
    }

    let (outer_uses, _, _) = super::lower::spc_verify::compute_outer_and_in_theta(func);
    allocate_region_regs(
        func,
        func.root_region,
        &mut map,
        &outer_uses,
        next_gpr,
        gpr_limit,
        max_vec.saturating_sub(1),
        0,
    )?;

    let mut cs = Vec::new();
    for &r in map.assignments.values().chain(map.buf_regs.values()) {
        push_cs(profile, &mut cs, r);
    }
    for &(_, _, r) in &map.hoisted_consts {
        push_cs(profile, &mut cs, r);
    }
    for r in [map.scratch_gpr, map.scratch_vec].into_iter().flatten() {
        push_cs(profile, &mut cs, r);
    }
    map.callee_saved = cs;
    Ok(map)
}

fn record_owner_use(
    func: &Function,
    op_id: NodeId,
    owner_region: RegionId,
    step: usize,
    last_use: &mut BTreeMap<NodeId, usize>,
) {
    if func
        .nodes
        .get(op_id)
        .is_some_and(|n| n.region == owner_region)
    {
        let cur = last_use.get(&op_id).copied().unwrap_or(0);
        last_use.insert(op_id, cur.max(step + 1));
    }
}

/// Walks every operand and result in `region_id` (and nested subregions), invoking `on_use`.
pub(super) fn visit_region_uses(
    func: &Function,
    region_id: RegionId,
    theta_only: bool,
    in_theta: bool,
    on_use: &mut impl FnMut(Option<&Op>, NodeId),
) {
    let mut ops = Vec::new();
    let mut stack = vec![(region_id, in_theta)];
    while let Some((rid, inside_theta)) = stack.pop() {
        let region = &func.regions[rid];
        for &nid in &region.nodes {
            let node = &func.nodes[nid];
            if !theta_only || inside_theta {
                ops.clear();
                node.op.operands(&mut ops);
                for &op_id in &ops {
                    on_use(Some(&node.op), op_id);
                }
            }
            match &node.op {
                Op::Gamma { branches, .. } => {
                    for &br in branches.iter().rev() {
                        stack.push((br, inside_theta));
                    }
                }
                Op::Theta { body, .. } => {
                    stack.push((*body, true));
                }
                _ => {}
            }
        }
        if !theta_only || inside_theta {
            for &res_id in &region.results {
                on_use(None, res_id);
            }
        }
    }
}

fn allocate_region_regs(
    func: &Function,
    region_id: RegionId,
    map: &mut RegMap,
    outer_uses: &[Vec<NodeId>],
    gpr_start: usize,
    gpr_limit: usize,
    vec_limit: usize,
    enclosing_live_gprs: u64,
) -> Result<(), DangerSignal> {
    let region = &func.regions[region_id];
    let mut active_vec = 0usize;
    let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut ops = Vec::new();
    for (step, &nid) in region.nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            let cur = last_use.get(&op_id).copied().unwrap_or(0);
            last_use.insert(op_id, cur.max(step));
        }
        match &node.op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    for &u in &outer_uses[br] {
                        record_owner_use(func, u, region_id, step, &mut last_use);
                    }
                }
            }
            Op::Theta { body, .. } => {
                for &u in &outer_uses[*body] {
                    record_owner_use(func, u, region_id, step, &mut last_use);
                }
            }
            _ => {}
        }
    }
    for &rid in &region.results {
        last_use.insert(rid, region.nodes.len());
    }

    let mut free_gprs: Vec<u8> = (gpr_start as u8..gpr_limit as u8)
        .rev()
        .filter(|&r| r >= 64 || (enclosing_live_gprs & (1u64 << r)) == 0)
        .collect();

    if !matches!(region.kind, RegionKind::Root) {
        for &arg_id in &region.arguments {
            let ty = func.nodes[arg_id].ty;
            if ty.is_mem_token() || map.assignments.contains_key(&arg_id) {
                continue;
            }
            let reg = if ty.is_float() {
                if active_vec >= vec_limit {
                    return Err(spill_err(map.profile, map.peak_gprs, active_vec + 1));
                }
                let r = PhysReg::vec(active_vec as u8);
                active_vec += 1;
                map.peak_vecs = map.peak_vecs.max(active_vec);
                r
            } else {
                let r_idx = pop_caller_saved_gpr(map.profile, &mut free_gprs)
                    .ok_or_else(|| spill_err(map.profile, gpr_limit + 1, map.peak_vecs))?;
                map.peak_gprs = map.peak_gprs.max(usize::from(r_idx) + 1);
                PhysReg::gpr(r_idx)
            };
            map.assignments.insert(arg_id, reg);
        }
    }

    let mut live_gprs: Vec<(NodeId, u8)> = Vec::new();
    for &arg_id in &region.arguments {
        if let Some(&r) = map.assignments.get(&arg_id)
            && r.class == RegClass::Gpr
            && r.index >= gpr_start as u8
        {
            free_gprs.retain(|&f| f != r.index);
            if last_use.contains_key(&arg_id) {
                live_gprs.push((arg_id, r.index));
            } else if r.index >= 64 || (enclosing_live_gprs & (1u64 << r.index)) == 0 {
                free_gprs.push(r.index);
            }
        }
    }

    for (step, &nid) in region.nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        live_gprs.retain(|&(id, reg)| {
            let keep = last_use.get(&id).copied().unwrap_or(0) > step;
            if !keep && !free_gprs.contains(&reg) {
                free_gprs.push(reg);
            }
            keep
        });
        let child_live = live_gprs.iter().fold(enclosing_live_gprs, |m, &(_, r)| {
            if r < 64 { m | (1u64 << r) } else { m }
        });

        match &node.op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    allocate_region_regs(
                        func, br, map, outer_uses, gpr_start, gpr_limit, vec_limit, child_live,
                    )?;
                }
            }
            Op::Theta { inputs, body, .. } => {
                let body_reg = &func.regions[*body];
                let mut body_free = free_gprs.clone();
                for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                    if !func.nodes[barg].ty.is_mem_token() {
                        let reused = (body_reg.results.get(slot + 1).copied() == Some(barg))
                            .then(|| {
                                inputs
                                    .get(slot)
                                    .and_then(|in_id| map.assignments.get(in_id))
                                    .filter(|&&r| {
                                        r.class == RegClass::Gpr
                                            && !body_reg
                                                .arguments
                                                .iter()
                                                .any(|&o| map.assignments.get(&o) == Some(&r))
                                    })
                                    .copied()
                            })
                            .flatten();
                        if let Some(r) = reused {
                            body_free.retain(|&f| f != r.index);
                            map.assignments.insert(barg, r);
                        } else {
                            let idx = pop_caller_saved_gpr(map.profile, &mut body_free)
                                .ok_or_else(|| {
                                    spill_err(map.profile, gpr_limit + 1, map.peak_vecs)
                                })?;
                            map.assignments.insert(barg, PhysReg::gpr(idx));
                        }
                    }
                }
                allocate_region_regs(
                    func, *body, map, outer_uses, gpr_start, gpr_limit, vec_limit, child_live,
                )?;
                let mut moves = Vec::new();
                for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                    if !func.nodes[barg].ty.is_mem_token()
                        && let Some(&dst) = map.assignments.get(&barg)
                        && let Some(&next_node) = body_reg.results.get(slot + 1)
                        && let Some(&src) = map.assignments.get(&next_node)
                        && dst != src
                    {
                        moves.push(ParallelMove { dst, src });
                    }
                }
                let scratch = map.scratch_gpr.unwrap_or(PhysReg::gpr(gpr_limit as u8));
                map.loop_back_edges
                    .insert(*body, sequentialize_parallel_moves(&moves, scratch));
            }
            _ => {}
        }

        if node.ty.is_mem_token()
            || matches!(
                node.op,
                Op::ConstInt(_)
                    | Op::ConstF32(_)
                    | Op::MemInit
                    | Op::Store { .. }
                    | Op::SafetyAssert { .. }
                    | Op::Gamma { .. }
                    | Op::Theta { .. }
            )
            || map.assignments.contains_key(&nid)
        {
            continue;
        }
        if node.ty.is_float() {
            let r = PhysReg::vec((active_vec % vec_limit.max(1)) as u8);
            active_vec += 1;
            map.peak_vecs = map.peak_vecs.max(active_vec.min(vec_limit));
            map.assignments.insert(nid, r);
        } else {
            let r_idx = pop_caller_saved_gpr(map.profile, &mut free_gprs)
                .ok_or_else(|| spill_err(map.profile, gpr_limit + 1, map.peak_vecs))?;
            map.assignments.insert(nid, PhysReg::gpr(r_idx));
            map.peak_gprs = map.peak_gprs.max(gpr_limit.saturating_sub(free_gprs.len()));
            if last_use.get(&nid).copied().unwrap_or(0) > step {
                live_gprs.push((nid, r_idx));
            } else {
                free_gprs.push(r_idx);
            }
        }
    }
    Ok(())
}

/// Builds the base register map (buffers and scalar args only) used by packed/SIMD selectors.
pub fn packed_base_reg_map(func: &Function, profile: ArchProfile) -> Result<RegMap, DangerSignal> {
    let budget = profile.budget();
    let max_gpr = budget.max_gprs.max(6);
    let max_vec = budget.max_vecs.max(4);
    let limit = max_gpr.saturating_sub(1);
    let mut map = RegMap {
        profile,
        scratch_gpr: Some(PhysReg::gpr(limit as u8)),
        scratch_vec: Some(PhysReg::vec((max_vec - 1) as u8)),
        ..RegMap::default()
    };
    let mut next_gpr = 0usize;
    for b in &func.bufs {
        let r = alloc_seq_gpr(profile, &mut next_gpr, limit, false, &mut map.peak_gprs)?;
        map.buf_regs.insert(b.id, r);
        push_cs(profile, &mut map.callee_saved, r);
    }
    let root = &func.regions[func.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        if func.params.get(i).and_then(|p| p.buf).is_some() || func.nodes[arg_id].ty.is_mem_token()
        {
            continue;
        }
        let r = alloc_seq_gpr(profile, &mut next_gpr, limit, false, &mut map.peak_gprs)?;
        map.assignments.insert(arg_id, r);
        push_cs(profile, &mut map.callee_saved, r);
    }
    Ok(map)
}
