//! Fallback `RegMap` allocation and packed-SIMD base register assignment.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    RegionId, RegionKind,
};

use super::gpr_plan::{
    alloc_caller_first_from_mask, build_free_gpr_stack, count_usable_gprs, is_x86_profile,
    pick_scratch_gpr,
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

fn alloc_planned_gpr(
    profile: ArchProfile,
    max_gpr: usize,
    reserve_rbp: bool,
    forbidden_mask: u32,
    used_mask: &mut u32,
    usable_total: usize,
    peak: &mut usize,
) -> Result<PhysReg, DangerSignal> {
    if (used_mask.count_ones() as usize) + 1 >= usable_total {
        return Err(spill_err(profile, (*peak).max(max_gpr), 0));
    }
    alloc_caller_first_from_mask(
        profile,
        max_gpr,
        reserve_rbp,
        forbidden_mask,
        used_mask,
        peak,
    )
    .ok_or_else(|| spill_err(profile, max_gpr, 0))
}

fn has_slice_len_ref(func: &Function, buf_id: u8) -> bool {
    func.nodes
        .iter()
        .any(|n| matches!(n.op, Op::SliceLen(id) if id == buf_id))
}

fn is_dynamic_slice_len(func: &Function, op: &Op) -> bool {
    matches!(
        op,
        Op::SliceLen(buf)
            if func
                .bufs
                .get(usize::from(*buf))
                .is_some_and(|b| b.known_len().is_none() && b.lanes == 0)
    )
}

fn alloc_buf_and_len_regs(
    func: &Function,
    profile: ArchProfile,
    max_gpr: usize,
    reserve_rbp: bool,
    forbidden_mask: u32,
    usable_total: usize,
    used_mask: &mut u32,
    map: &mut RegMap,
    record_cs: bool,
) -> Result<(u32, BTreeSet<u8>), DangerSignal> {
    let (immortal_bufs, root_only_bufs) = crate::opt::chordal_ra::classify_buf_len_liveness(func);
    for b in &func.bufs {
        let r = alloc_planned_gpr(
            profile,
            max_gpr,
            reserve_rbp,
            forbidden_mask,
            used_mask,
            usable_total,
            &mut map.peak_gprs,
        )?;
        map.buf_regs.insert(b.id, r);
        if record_cs {
            push_cs(profile, &mut map.callee_saved, r);
        }
        if b.known_len().is_none()
            && b.lanes == 0
            && immortal_bufs.contains(&b.id)
            && has_slice_len_ref(func, b.id)
        {
            let lr = alloc_planned_gpr(
                profile,
                max_gpr,
                reserve_rbp,
                forbidden_mask,
                used_mask,
                usable_total,
                &mut map.peak_gprs,
            )?;
            map.buf_len_regs.insert(b.id, lr);
            if record_cs {
                push_cs(profile, &mut map.callee_saved, lr);
            }
        }
    }
    let perm_mask = *used_mask;
    for b in &func.bufs {
        if b.known_len().is_none() && b.lanes == 0 && root_only_bufs.contains(&b.id) {
            let lr = alloc_planned_gpr(
                profile,
                max_gpr,
                reserve_rbp,
                forbidden_mask,
                used_mask,
                usable_total,
                &mut map.peak_gprs,
            )?;
            map.buf_len_regs.insert(b.id, lr);
            if record_cs {
                push_cs(profile, &mut map.callee_saved, lr);
            }
        }
    }
    Ok((perm_mask, root_only_bufs))
}

/// Returns `true` when SysV x86-64 ABI slots exceed 6 registers so `RBP` (`gpr(9)`)
/// must stay reserved as the frame pointer for `StackArgLoad`.
pub(crate) fn needs_frame_rbp(func: &Function, profile: ArchProfile) -> bool {
    if !matches!(profile, ArchProfile::X86_64Avx2 | ArchProfile::X86_64Avx512) {
        return false;
    }
    let buf_abi: usize = func
        .bufs
        .iter()
        .map(|b| 1 + usize::from(b.known_len().is_none() && b.lanes == 0))
        .sum();
    let sc_abi = func.regions[func.root_region]
        .arguments
        .iter()
        .enumerate()
        .filter(|&(i, &a)| {
            !func.nodes[a].ty.is_mem_token()
                && !func.nodes[a].ty.is_float()
                && func.params.get(i).and_then(|p| p.buf).is_none()
        })
        .count();
    (buf_abi + sc_abi) > 6
}

/// Builds a conflict-free `RegMap` when the caller has not supplied one from `zero-opt`.
pub fn default_reg_map(func: &Function, profile: ArchProfile) -> Result<RegMap, DangerSignal> {
    let budget = profile.budget();
    let max_gpr = budget.max_gprs.max(6);
    let max_vec = budget.max_vecs.max(4);
    let is_x86 = is_x86_profile(profile);
    let has_host = is_x86
        && func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }));
    let forbidden_mask = if has_host { 1u32 << 13 } else { 0u32 };
    let reserve_rbp = needs_frame_rbp(func, profile);
    let usable_total = count_usable_gprs(profile, max_gpr, reserve_rbp, forbidden_mask);
    let mut map = RegMap {
        profile,
        scratch_vec: Some(PhysReg::vec((max_vec - 1) as u8)),
        ..RegMap::default()
    };

    let root = &func.regions[func.root_region];
    let mut used_mask = 0u32;
    let lin = (|| -> Result<(), DangerSignal> {
        let (perm_mask, root_only_bufs) = alloc_buf_and_len_regs(
            func,
            profile,
            max_gpr,
            reserve_rbp,
            forbidden_mask,
            usable_total,
            &mut used_mask,
            &mut map,
            false,
        )?;
        for (idx, &arg_id) in root.arguments.iter().enumerate() {
            let node = &func.nodes[arg_id];
            if node.ty.is_mem_token() || func.params.get(idx).and_then(|p| p.buf).is_some() {
                continue;
            }
            let r = if node.ty.is_float() {
                PhysReg::vec(0)
            } else {
                alloc_planned_gpr(
                    profile,
                    max_gpr,
                    reserve_rbp,
                    forbidden_mask,
                    &mut used_mask,
                    usable_total,
                    &mut map.peak_gprs,
                )?
            };
            map.assignments.insert(arg_id, r);
        }

        let scratch = pick_scratch_gpr(profile, max_gpr, reserve_rbp, used_mask, forbidden_mask)
            .ok_or_else(|| spill_err(profile, max_gpr + 1, map.peak_vecs))?;
        map.scratch_gpr = Some(scratch);
        let region_forbidden = forbidden_mask | perm_mask | (1u32 << scratch.index);

        let (outer_uses, _, _) = super::lower::spc_verify::compute_outer_and_in_theta(func);
        allocate_region_regs(
            func,
            func.root_region,
            &mut map,
            &outer_uses,
            &root_only_bufs,
            max_gpr,
            reserve_rbp,
            region_forbidden,
            max_vec.saturating_sub(1),
            0,
        )
    })();
    match lin {
        Ok(()) => {}
        Err(DangerSignal::RegisterSpill { .. }) => {
            return crate::opt::allocate_registers(func, profile);
        }
        Err(e) => return Err(e),
    }

    let mut cs = Vec::new();
    for r in map.assignments.values().copied().chain(map.all_buf_regs()) {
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
    root_only_bufs: &BTreeSet<u8>,
    max_gpr: usize,
    reserve_rbp: bool,
    region_forbidden: u32,
    vec_limit: usize,
    enclosing_live_gprs: u64,
) -> Result<(), DangerSignal> {
    let region = &func.regions[region_id];
    let mut active_vec = 0usize;
    let vec_cap = vec_limit.max(1);
    let mut vec_slot = 0usize;
    let mut last_use: BTreeMap<NodeId, usize> = BTreeMap::new();
    let mut root_len_last_use: BTreeMap<u8, usize> = BTreeMap::new();
    let is_root = matches!(region.kind, RegionKind::Root);
    let mut ops = Vec::new();
    for (step, &nid) in region.nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            let cur = last_use.get(&op_id).copied().unwrap_or(0);
            last_use.insert(op_id, cur.max(step));
            if is_root
                && let Op::SliceLen(b) = func.nodes[op_id].op
                && root_only_bufs.contains(&b)
            {
                let prev = root_len_last_use.get(&b).copied().unwrap_or(0);
                root_len_last_use.insert(b, prev.max(step));
            }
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

    let mut free_gprs = build_free_gpr_stack(
        map.profile,
        max_gpr,
        reserve_rbp,
        region_forbidden,
        enclosing_live_gprs,
    );

    if !is_root {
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
                vec_slot = if active_vec < vec_cap { active_vec } else { 0 };
                map.peak_vecs = map.peak_vecs.max(active_vec);
                r
            } else {
                let r_idx = pop_caller_saved_gpr(map.profile, &mut free_gprs)
                    .ok_or_else(|| spill_err(map.profile, max_gpr + 1, map.peak_vecs))?;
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
            && (r.index >= 32 || (region_forbidden & (1u32 << r.index)) == 0)
        {
            free_gprs.retain(|&f| f != r.index);
            if last_use.contains_key(&arg_id) {
                live_gprs.push((arg_id, r.index));
            } else if r.index >= 64 || (enclosing_live_gprs & (1u64 << r.index)) == 0 {
                free_gprs.insert(0, r.index);
            }
        }
    }
    let mut live_root_lens: Vec<(u8, usize)> = Vec::new();
    if is_root {
        for (&b, &lu) in &root_len_last_use {
            if let Some(&lr) = map.buf_len_regs.get(&b)
                && lr.class == RegClass::Gpr
                && (lr.index >= 32 || (region_forbidden & (1u32 << lr.index)) == 0)
            {
                free_gprs.retain(|&f| f != lr.index);
                live_root_lens.push((lr.index, lu));
            }
        }
    }

    for (step, &nid) in region.nodes.iter().enumerate() {
        let node = &func.nodes[nid];
        live_gprs.retain(|&(id, reg)| {
            let keep = last_use.get(&id).copied().unwrap_or(0) > step;
            if !keep && !free_gprs.contains(&reg) {
                if is_root && region.arguments.contains(&id) {
                    free_gprs.insert(0, reg);
                } else {
                    free_gprs.push(reg);
                }
            }
            keep
        });
        let is_child_region = matches!(node.op, Op::Gamma { .. } | Op::Theta { .. });
        live_root_lens.retain(|&(reg, lu)| {
            let keep = if is_child_region {
                lu > step
            } else {
                lu >= step
            };
            if !keep && !free_gprs.contains(&reg) {
                free_gprs.push(reg);
            }
            keep
        });
        let child_live = live_gprs
            .iter()
            .map(|&(_, r)| r)
            .chain(
                live_root_lens
                    .iter()
                    .filter(|&&(_, lu)| lu > step)
                    .map(|&(r, _)| r),
            )
            .fold(enclosing_live_gprs, |m, r| {
                if r < 64 { m | (1u64 << r) } else { m }
            });

        match &node.op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    allocate_region_regs(
                        func,
                        br,
                        map,
                        outer_uses,
                        root_only_bufs,
                        max_gpr,
                        reserve_rbp,
                        region_forbidden,
                        vec_limit,
                        child_live,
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
                                    .and_then(|&in_id| match func.nodes[in_id].op {
                                        Op::SliceLen(b) => map
                                            .buf_len_regs
                                            .get(&b)
                                            .filter(|&&r| {
                                                root_only_bufs.contains(&b)
                                                    && (r.index >= 32
                                                        || (region_forbidden & (1u32 << r.index))
                                                            == 0)
                                                    && (r.index >= 64
                                                        || (child_live & (1u64 << r.index)) == 0)
                                            })
                                            .or_else(|| map.assignments.get(&in_id)),
                                        _ => map.assignments.get(&in_id),
                                    })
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
                                    spill_err(map.profile, max_gpr + 1, map.peak_vecs)
                                })?;
                            map.assignments.insert(barg, PhysReg::gpr(idx));
                        }
                    }
                }
                allocate_region_regs(
                    func,
                    *body,
                    map,
                    outer_uses,
                    root_only_bufs,
                    max_gpr,
                    reserve_rbp,
                    region_forbidden,
                    vec_limit,
                    child_live,
                )?;
                let mut moves = Vec::new();
                for (slot, &barg) in body_reg.arguments.iter().enumerate() {
                    if !func.nodes[barg].ty.is_mem_token()
                        && let Some(&dst) = map.assignments.get(&barg)
                        && let Some(&next_node) = body_reg.results.get(slot + 1)
                    {
                        let src_opt = match func.nodes[next_node].op {
                            Op::BufPtr(buf) => map.buf_regs.get(&buf).copied(),
                            Op::SliceLen(buf) => map
                                .buf_len_regs
                                .get(&buf)
                                .or_else(|| map.assignments.get(&next_node))
                                .copied(),
                            _ => map.assignments.get(&next_node).copied(),
                        };
                        if let Some(src) = src_opt
                            && dst != src
                        {
                            moves.push(ParallelMove { dst, src });
                        }
                    }
                }
                let scratch = map
                    .scratch_gpr
                    .unwrap_or(PhysReg::gpr(max_gpr.saturating_sub(1) as u8));
                map.loop_back_edges
                    .insert(*body, sequentialize_parallel_moves(&moves, scratch));
            }
            _ => {}
        }

        if !(node.ty.is_mem_token()
            || matches!(
                node.op,
                Op::ConstInt(_)
                    | Op::ConstF32(_)
                    | Op::ConstF64(_)
                    | Op::MemInit
                    | Op::BufPtr(_)
                    | Op::Store { .. }
                    | Op::SafetyAssert { .. }
                    | Op::Gamma { .. }
                    | Op::Theta { .. }
            )
            || is_dynamic_slice_len(func, &node.op)
            || map.assignments.contains_key(&nid))
        {
            if node.ty.is_float() {
                let r = PhysReg::vec(vec_slot as u8);
                vec_slot += 1;
                if vec_slot == vec_cap {
                    vec_slot = 0;
                }
                active_vec += 1;
                map.peak_vecs = map.peak_vecs.max(active_vec.min(vec_limit));
                map.assignments.insert(nid, r);
            } else {
                let r_idx = pop_caller_saved_gpr(map.profile, &mut free_gprs)
                    .ok_or_else(|| spill_err(map.profile, max_gpr + 1, map.peak_vecs))?;
                map.assignments.insert(nid, PhysReg::gpr(r_idx));
                map.peak_gprs = map.peak_gprs.max(usize::from(r_idx) + 1);
                if last_use.get(&nid).copied().unwrap_or(0) > step {
                    live_gprs.push((nid, r_idx));
                } else {
                    free_gprs.push(r_idx);
                }
            }
        }
        live_root_lens.retain(|&(reg, lu)| {
            let keep = lu > step;
            if !keep && !free_gprs.contains(&reg) {
                free_gprs.push(reg);
            }
            keep
        });
    }
    Ok(())
}

/// Builds the base register map (buffers and scalar args only) used by packed/SIMD selectors.
pub fn packed_base_reg_map(func: &Function, profile: ArchProfile) -> Result<RegMap, DangerSignal> {
    let budget = profile.budget();
    let max_gpr = budget.max_gprs.max(6);
    let max_vec = budget.max_vecs.max(4);
    let has_host = is_x86_profile(profile)
        && func
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::HostEffect { .. }));
    let forbidden_mask = if has_host { 1u32 << 13 } else { 0u32 };
    let reserve_rbp = needs_frame_rbp(func, profile);
    let usable_total = count_usable_gprs(profile, max_gpr, reserve_rbp, forbidden_mask);
    let mut map = RegMap {
        profile,
        scratch_vec: Some(PhysReg::vec((max_vec - 1) as u8)),
        ..RegMap::default()
    };
    let mut used_mask = 0u32;
    let _ = alloc_buf_and_len_regs(
        func,
        profile,
        max_gpr,
        reserve_rbp,
        forbidden_mask,
        usable_total,
        &mut used_mask,
        &mut map,
        true,
    )?;
    let mut next_vec = 0usize;
    let vec_limit = max_vec.saturating_sub(1).min(8);
    let root = &func.regions[func.root_region];
    for (i, &arg_id) in root.arguments.iter().enumerate() {
        let node = &func.nodes[arg_id];
        if func.params.get(i).and_then(|p| p.buf).is_some() || node.ty.is_mem_token() {
            continue;
        }
        let r = if node.ty.is_float() {
            if next_vec >= vec_limit {
                return Err(spill_err(profile, map.peak_gprs, next_vec + 1));
            }
            let v = PhysReg::vec(next_vec as u8);
            next_vec += 1;
            map.peak_vecs = map.peak_vecs.max(next_vec);
            v
        } else {
            alloc_planned_gpr(
                profile,
                max_gpr,
                reserve_rbp,
                forbidden_mask,
                &mut used_mask,
                usable_total,
                &mut map.peak_gprs,
            )?
        };
        map.assignments.insert(arg_id, r);
        push_cs(profile, &mut map.callee_saved, r);
    }
    map.scratch_gpr = pick_scratch_gpr(profile, max_gpr, reserve_rbp, used_mask, forbidden_mask);
    Ok(map)
}
