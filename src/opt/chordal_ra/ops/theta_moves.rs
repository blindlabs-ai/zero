//! Theta back-edge parallel-move sequentialization and final RegMap summaries.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::util::sequentialize_move_pairs;
use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    Region, RegionId, RegionKind,
};
use crate::opt::ir_util::collect_region_outer_used_sparse;

use super::abi::classify_buf_len_liveness;

/// Tier selected by Fallin's 3-tier parallel-move cycle breaker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleBreakTier {
    FreeGpr,
    StackScratch,
    Victim,
}

/// Atomic move step produced by the 3-tier parallel-move cycle breaker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleMoveStep {
    Reg(ParallelMove),
    SaveToScratch { src: PhysReg, slot: u16 },
    RestoreFromScratch { dst: PhysReg, slot: u16 },
    VictimSwap { a: PhysReg, b: PhysReg },
}

/// Resolved cycle-breaking sequence for one `ThetaBody` back-edge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CycleBreakPlan {
    pub region: RegionId,
    pub tier: CycleBreakTier,
    pub scratch_gpr: Option<PhysReg>,
    pub scratch_slot: Option<u16>,
    pub victim_reg: Option<PhysReg>,
    pub steps: Vec<CycleMoveStep>,
}

fn live_root_len_gprs_in_theta(
    func: &Function,
    theta_rid: RegionId,
    reg_map: &RegMap,
    immortal_bufs: &BTreeSet<u8>,
    root_only_bufs: &BTreeSet<u8>,
) -> BTreeSet<PhysReg> {
    let mut blocked = BTreeSet::new();
    for (&b, &r) in &reg_map.buf_len_regs {
        if immortal_bufs.contains(&b) {
            blocked.insert(r);
        }
    }
    if root_only_bufs.is_empty() {
        return blocked;
    }
    let mut cur = theta_rid;
    let mut top_child = None;
    while let Some(parent) = func.regions[cur].parent {
        if parent == func.root_region {
            top_child = Some(cur);
            break;
        }
        cur = parent;
    }
    let Some(target_child) = top_child else {
        return blocked;
    };
    let root = &func.regions[func.root_region];
    let Some(child_pos) = root
        .nodes
        .iter()
        .position(|&nid| match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => branches.contains(&target_child),
            Op::Theta { body, .. } => *body == target_child,
            _ => false,
        })
    else {
        return blocked;
    };
    let mut ops = Vec::new();
    for &nid in &root.nodes[child_pos + 1..] {
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op in &ops {
            if let Op::SliceLen(b) = func.nodes[op].op
                && root_only_bufs.contains(&b)
                && let Some(&r) = reg_map.buf_len_regs.get(&b)
                && reg_map.assignments.get(&op).is_none_or(|&a| a == r)
            {
                blocked.insert(r);
            }
        }
    }
    blocked
}

/// Selects a `gpr_pool` register unused across all `assignments`, `buf_regs`,
/// and `hoisted_consts` when the dedicated `scratch_gpr` was reclaimed.
pub(crate) fn pick_reclaimed_scratch_gpr(
    _func: &Function,
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    reg_map: &RegMap,
) -> Option<PhysReg> {
    let mut used_gprs = BTreeSet::new();
    for reg in reg_map
        .assignments
        .values()
        .copied()
        .chain(reg_map.all_buf_regs())
        .chain(reg_map.hoisted_consts.iter().map(|&(_, _, r)| r))
    {
        if reg.class == RegClass::Gpr {
            used_gprs.insert(reg);
        }
    }
    gpr_pool
        .iter()
        .copied()
        .rev()
        .find(|r| !used_gprs.contains(r) && !profile.is_callee_saved(*r))
        .or_else(|| {
            gpr_pool
                .iter()
                .copied()
                .rev()
                .find(|r| !used_gprs.contains(r))
        })
}

fn has_gpr_move_cycle(pairs: &[(PhysReg, PhysReg)]) -> bool {
    let active: Vec<(PhysReg, PhysReg)> = pairs.iter().copied().filter(|&(d, s)| d != s).collect();
    let mut visited = BTreeSet::new();
    for &(start_dst, _) in &active {
        let mut stack = vec![start_dst];
        let mut on_path = BTreeSet::new();
        while let Some(node) = stack.pop() {
            if !on_path.insert(node) {
                return true;
            }
            if !visited.insert(node) {
                continue;
            }
            for &(d, s) in &active {
                if d == node {
                    stack.push(s);
                }
            }
        }
    }
    false
}

fn pick_theta_scratch_with_filter(
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    region: &Region,
    gpr_pairs: &[(PhysReg, PhysReg)],
    reg_map: &RegMap,
    live_lens: &BTreeSet<PhysReg>,
    mut extra_forbidden_nodes: impl Iterator<Item = NodeId>,
) -> Option<PhysReg> {
    let mut forbidden = BTreeSet::new();
    for reg in reg_map
        .buf_regs
        .values()
        .copied()
        .chain(live_lens.iter().copied())
        .chain(reg_map.hoisted_consts.iter().map(|&(_, _, r)| r))
    {
        if reg.class == RegClass::Gpr {
            forbidden.insert(reg);
        }
    }
    for nid in extra_forbidden_nodes.by_ref() {
        if let Some(&reg) = reg_map.assignments.get(&nid)
            && reg.class == RegClass::Gpr
        {
            forbidden.insert(reg);
        }
    }
    for &nid in region.arguments.iter().chain(region.results.iter()) {
        if let Some(&reg) = reg_map.assignments.get(&nid)
            && reg.class == RegClass::Gpr
        {
            forbidden.insert(reg);
        }
    }
    for &(dst, src) in gpr_pairs {
        forbidden.insert(dst);
        forbidden.insert(src);
    }
    gpr_pool
        .iter()
        .copied()
        .rev()
        .find(|r| !forbidden.contains(r) && !profile.is_callee_saved(*r))
        .or_else(|| {
            gpr_pool
                .iter()
                .copied()
                .rev()
                .find(|r| !forbidden.contains(r))
        })
}

/// Picks a `gpr_pool` register valid as a local per-`ThetaBody` back-edge scratch,
/// excluding all registers live outside `region.nodes`, in `region` arguments/results,
/// in `buf_regs`/`hoisted_consts`, or participating in `gpr_pairs`.
fn pick_local_theta_scratch_gpr(
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    region: &Region,
    gpr_pairs: &[(PhysReg, PhysReg)],
    reg_map: &RegMap,
    live_lens: &BTreeSet<PhysReg>,
) -> Option<PhysReg> {
    let region_nodes: BTreeSet<NodeId> = region.nodes.iter().copied().collect();
    pick_theta_scratch_with_filter(
        profile,
        gpr_pool,
        region,
        gpr_pairs,
        reg_map,
        live_lens,
        reg_map
            .assignments
            .keys()
            .copied()
            .filter(|nid| !region_nodes.contains(nid)),
    )
}

fn peel_acyclic_moves(pending: &mut Vec<(PhysReg, PhysReg)>, steps: &mut Vec<CycleMoveStep>) {
    while let Some(pos) = pending
        .iter()
        .position(|&(dst, _)| pending.iter().all(|&(_, src)| src != dst))
    {
        let (dst, src) = pending.remove(pos);
        steps.push(CycleMoveStep::Reg(ParallelMove { dst, src }));
    }
}

/// Deterministically resolves parallel `(dst, src)` move pairs using Fallin's
/// 3-tier cycle breaker (`FreeGpr -> StackScratch -> Victim`), preserving
/// bit-exact parallel permutation semantics.
pub fn break_parallel_moves_3tier(
    region: RegionId,
    pairs: &[(PhysReg, PhysReg)],
    free_gpr: Option<PhysReg>,
    stack_scratch_slot: Option<u16>,
    victim_pool: &[PhysReg],
) -> Result<CycleBreakPlan, DangerSignal> {
    let mut active: Vec<(PhysReg, PhysReg)> = Vec::with_capacity(pairs.len());
    let mut seen_dst: BTreeMap<PhysReg, PhysReg> = BTreeMap::new();
    for &(dst, src) in pairs {
        if let Some(&prev) = seen_dst.get(&dst) {
            if prev == src {
                continue;
            }
            return Err(DangerSignal::MalformedBinary {
                detail: format!(
                    "conflicting parallel move destination {dst:?}: {prev:?} vs {src:?}"
                ),
            });
        }
        seen_dst.insert(dst, src);
        if dst != src {
            active.push((dst, src));
        }
    }

    if active.is_empty() || !has_gpr_move_cycle(&active) {
        let mut steps = Vec::with_capacity(active.len());
        peel_acyclic_moves(&mut active, &mut steps);
        return Ok(CycleBreakPlan {
            region,
            tier: CycleBreakTier::FreeGpr,
            scratch_gpr: None,
            scratch_slot: None,
            victim_reg: None,
            steps,
        });
    }

    if let Some(sg) = free_gpr
        && !active.iter().any(|&(d, s)| d == sg || s == sg)
    {
        let steps = sequentialize_move_pairs(&active, sg)
            .into_iter()
            .map(CycleMoveStep::Reg)
            .collect();
        return Ok(CycleBreakPlan {
            region,
            tier: CycleBreakTier::FreeGpr,
            scratch_gpr: Some(sg),
            scratch_slot: None,
            victim_reg: None,
            steps,
        });
    }

    let mut steps = Vec::with_capacity(active.len() + 4);
    peel_acyclic_moves(&mut active, &mut steps);

    if let Some(slot) = stack_scratch_slot {
        while let Some(&(saved, _)) = active.first() {
            steps.push(CycleMoveStep::SaveToScratch { src: saved, slot });
            let mut cur = saved;
            while let Some(pos) = active.iter().position(|&(d, _)| d == cur) {
                let (_, next) = active.remove(pos);
                if next == saved {
                    steps.push(CycleMoveStep::RestoreFromScratch { dst: cur, slot });
                    break;
                }
                steps.push(CycleMoveStep::Reg(ParallelMove {
                    dst: cur,
                    src: next,
                }));
                cur = next;
            }
        }
        return Ok(CycleBreakPlan {
            region,
            tier: CycleBreakTier::StackScratch,
            scratch_gpr: None,
            scratch_slot: Some(slot),
            victim_reg: None,
            steps,
        });
    }

    let mut chosen_victim = victim_pool
        .iter()
        .copied()
        .find(|v| !active.iter().any(|&(d, s)| d == *v || s == *v));
    while let Some(&(head, _)) = active.first() {
        if chosen_victim.is_none() {
            chosen_victim = Some(head);
        }
        let mut cur = head;
        while let Some(pos) = active.iter().position(|&(d, _)| d == cur) {
            let (_, next) = active.remove(pos);
            if next == head {
                break;
            }
            steps.push(CycleMoveStep::VictimSwap { a: cur, b: next });
            cur = next;
        }
    }
    Ok(CycleBreakPlan {
        region,
        tier: CycleBreakTier::Victim,
        scratch_gpr: None,
        scratch_slot: None,
        victim_reg: chosen_victim,
        steps,
    })
}

fn walk_enclosing_live_thetas(
    func: &Function,
    outer_memo: &[Vec<NodeId>],
    rid: RegionId,
    enclosing: &BTreeSet<NodeId>,
    out: &mut [BTreeSet<NodeId>],
) {
    let reg = &func.regions[rid];
    let mut live = enclosing.clone();
    for &r in &reg.results {
        live.insert(r);
    }
    if matches!(reg.kind, RegionKind::ThetaBody { .. }) {
        for &u in &outer_memo[rid] {
            live.insert(u);
        }
    }
    let mut ops = Vec::new();
    for &nid in reg.nodes.iter().rev() {
        live.remove(&nid);
        match &func.nodes[nid].op {
            Op::Theta { body, .. } => {
                for &u in &outer_memo[*body] {
                    live.insert(u);
                }
                out[*body] = live.clone();
                walk_enclosing_live_thetas(func, outer_memo, *body, &live, out);
            }
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    walk_enclosing_live_thetas(func, outer_memo, br, &live, out);
                }
                for &br in branches {
                    for &u in &outer_memo[br] {
                        live.insert(u);
                    }
                }
            }
            _ => {}
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        for &op_id in &ops {
            live.insert(op_id);
        }
    }
}

fn collect_enclosing_live_across_thetas(func: &Function) -> Vec<BTreeSet<NodeId>> {
    let outer_memo = collect_region_outer_used_sparse(func, false, None);
    let mut live_across = vec![BTreeSet::new(); func.regions.len()];
    let empty = BTreeSet::new();
    walk_enclosing_live_thetas(
        func,
        &outer_memo,
        func.root_region,
        &empty,
        &mut live_across,
    );
    live_across
}

fn pick_relaxed_theta_scratch_gpr(
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    region: &Region,
    gpr_pairs: &[(PhysReg, PhysReg)],
    reg_map: &RegMap,
    live_lens: &BTreeSet<PhysReg>,
    enclosing_live: &BTreeSet<NodeId>,
) -> Option<PhysReg> {
    pick_theta_scratch_with_filter(
        profile,
        gpr_pool,
        region,
        gpr_pairs,
        reg_map,
        live_lens,
        enclosing_live.iter().copied(),
    )
}

/// Sequentializes Theta back-edge parallel moves using Fallin's 3-tier cycle breaker.
pub(crate) fn schedule_theta_back_edges(
    func: &Function,
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    scratch_gpr: Option<PhysReg>,
    scratch_vec: Option<PhysReg>,
    _gpr_peak: usize,
    _vec_peak: usize,
    reg_map: &mut RegMap,
) -> Result<Vec<CycleBreakPlan>, DangerSignal> {
    let (immortal_bufs, root_only_bufs) = classify_buf_len_liveness(func);
    let live_across_thetas = collect_enclosing_live_across_thetas(func);
    let mut plans = Vec::new();
    let mut next_scratch_slot = u16::try_from(reg_map.frame_bytes / 8).unwrap_or(0);

    for region in &func.regions {
        if !matches!(region.kind, RegionKind::ThetaBody { .. }) {
            continue;
        }
        let mut gpr_pairs: Vec<(PhysReg, PhysReg)> = Vec::new();
        let mut vec_pairs: Vec<(PhysReg, PhysReg)> = Vec::new();
        for (slot, &arg_id) in region.arguments.iter().enumerate() {
            if func.nodes[arg_id].ty.is_mem_token() {
                continue;
            }
            let Some(&res_id) = region.results.get(slot + 1) else {
                continue;
            };
            let src_reg = match func.nodes[res_id].op {
                Op::BufPtr(buf) => reg_map.buf_regs.get(&buf).copied(),
                Op::SliceLen(buf) => reg_map
                    .buf_len_regs
                    .get(&buf)
                    .or_else(|| reg_map.assignments.get(&res_id))
                    .copied(),
                _ => reg_map.assignments.get(&res_id).copied(),
            };
            let (Some(&dst), Some(src)) = (reg_map.assignments.get(&arg_id), src_reg) else {
                continue;
            };
            if dst == src {
                continue;
            }
            match dst.class {
                RegClass::Gpr => gpr_pairs.push((dst, src)),
                RegClass::Vec => vec_pairs.push((dst, src)),
            }
        }
        let mut moves: Vec<ParallelMove> = Vec::new();
        let mut gpr_resolved_pure_reg = true;
        if !gpr_pairs.is_empty() {
            let live_lens = live_root_len_gprs_in_theta(
                func,
                region.id,
                reg_map,
                &immortal_bufs,
                &root_only_bufs,
            );
            let free_gpr = scratch_gpr
                .filter(|&r| !gpr_pairs.iter().any(|&(dst, src)| dst == r || src == r))
                .or_else(|| {
                    pick_local_theta_scratch_gpr(
                        profile, gpr_pool, region, &gpr_pairs, reg_map, &live_lens,
                    )
                })
                .or_else(|| {
                    pick_relaxed_theta_scratch_gpr(
                        profile,
                        gpr_pool,
                        region,
                        &gpr_pairs,
                        reg_map,
                        &live_lens,
                        &live_across_thetas[region.id],
                    )
                });
            let plan = break_parallel_moves_3tier(
                region.id,
                &gpr_pairs,
                free_gpr,
                Some(next_scratch_slot),
                gpr_pool,
            )?;
            if plan.tier == CycleBreakTier::FreeGpr {
                for step in &plan.steps {
                    if let CycleMoveStep::Reg(mv) = step {
                        moves.push(*mv);
                    }
                }
            } else {
                gpr_resolved_pure_reg = false;
                if let Some(slot) = plan.scratch_slot {
                    next_scratch_slot = next_scratch_slot.saturating_add(1);
                    let needed = (((u32::from(slot) + 1) * 8 + 15) / 16) * 16;
                    reg_map.frame_bytes = reg_map.frame_bytes.max(needed);
                }
            }
            plans.push(plan);
        }
        if !vec_pairs.is_empty() {
            let free_vec =
                scratch_vec.filter(|&r| !vec_pairs.iter().any(|&(dst, src)| dst == r || src == r));
            let vplan = break_parallel_moves_3tier(
                region.id,
                &vec_pairs,
                free_vec,
                Some(next_scratch_slot),
                &[],
            )?;
            if vplan.tier == CycleBreakTier::FreeGpr {
                for step in &vplan.steps {
                    if let CycleMoveStep::Reg(mv) = step {
                        moves.push(*mv);
                    }
                }
            } else {
                gpr_resolved_pure_reg = false;
                if let Some(slot) = vplan.scratch_slot {
                    next_scratch_slot = next_scratch_slot.saturating_add(1);
                    let needed = (((u32::from(slot) + 1) * 8 + 15) / 16) * 16;
                    reg_map.frame_bytes = reg_map.frame_bytes.max(needed);
                }
            }
            plans.push(vplan);
        }
        if gpr_resolved_pure_reg {
            reg_map.loop_back_edges.insert(region.id, moves);
        }
    }
    Ok(plans)
}

fn scratch_used_in_back_edges(
    reg_map: &RegMap,
    profile: ArchProfile,
    scratch: Option<PhysReg>,
    callee_saved: &mut BTreeSet<PhysReg>,
) {
    if let Some(reg) = scratch
        && profile.is_callee_saved(reg)
        && reg_map
            .loop_back_edges
            .values()
            .any(|ms| ms.iter().any(|m| m.dst == reg || m.src == reg))
    {
        callee_saved.insert(reg);
    }
}

/// Computes distinct peak register counts and all written/assigned callee-saved registers.
pub(crate) fn record_peaks_and_callee_saved(profile: ArchProfile, reg_map: &mut RegMap) {
    let budget = profile.budget();
    let distinct_gprs: BTreeSet<PhysReg> = reg_map
        .assignments
        .values()
        .copied()
        .chain(reg_map.all_buf_regs())
        .filter(|r| r.class == RegClass::Gpr)
        .collect();
    let distinct_vecs: BTreeSet<PhysReg> = reg_map
        .assignments
        .values()
        .copied()
        .filter(|r| r.class == RegClass::Vec)
        .collect();

    reg_map.peak_gprs = distinct_gprs.len().min(budget.max_gprs);
    reg_map.peak_vecs = distinct_vecs.len().min(budget.max_vecs);

    // Record all written/assigned callee-saved physical registers per target ABI.
    let mut callee_saved = BTreeSet::new();
    scratch_used_in_back_edges(reg_map, profile, reg_map.scratch_gpr, &mut callee_saved);
    scratch_used_in_back_edges(reg_map, profile, reg_map.scratch_vec, &mut callee_saved);
    for reg in reg_map
        .assignments
        .values()
        .copied()
        .chain(reg_map.all_buf_regs())
        .chain(reg_map.hoisted_consts.iter().map(|&(_, _, r)| r))
        .chain(
            reg_map
                .loop_back_edges
                .values()
                .flat_map(|ms| ms.iter().map(|m| m.dst)),
        )
    {
        if profile.is_callee_saved(reg) {
            callee_saved.insert(reg);
        }
    }
    reg_map.callee_saved = callee_saved.into_iter().collect();
}
