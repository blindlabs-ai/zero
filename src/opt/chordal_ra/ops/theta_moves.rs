//! Theta back-edge parallel-move sequentialization and final RegMap summaries.

use std::collections::BTreeSet;

use crate::ir::util::sequentialize_move_pairs;
use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, ParallelMove, PhysReg, RegClass, RegMap,
    Region, RegionKind,
};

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
        .chain(reg_map.buf_regs.values().copied())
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

/// Picks a `gpr_pool` register valid as a local per-`ThetaBody` back-edge scratch,
/// excluding all registers live outside `region.nodes`, in `region` arguments/results,
/// in `buf_regs`/`hoisted_consts`, or participating in `gpr_pairs`.
fn pick_local_theta_scratch_gpr(
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    region: &Region,
    gpr_pairs: &[(PhysReg, PhysReg)],
    reg_map: &RegMap,
) -> Option<PhysReg> {
    let region_nodes: BTreeSet<NodeId> = region.nodes.iter().copied().collect();
    let mut forbidden = BTreeSet::new();
    for reg in reg_map
        .buf_regs
        .values()
        .copied()
        .chain(reg_map.hoisted_consts.iter().map(|&(_, _, r)| r))
    {
        if reg.class == RegClass::Gpr {
            forbidden.insert(reg);
        }
    }
    for (&nid, &reg) in &reg_map.assignments {
        if reg.class == RegClass::Gpr && !region_nodes.contains(&nid) {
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

/// Sequentializes Theta back-edge parallel moves using the reserved scratch registers.
pub(crate) fn schedule_theta_back_edges(
    func: &Function,
    profile: ArchProfile,
    gpr_pool: &[PhysReg],
    scratch_gpr: Option<PhysReg>,
    scratch_vec: Option<PhysReg>,
    gpr_peak: usize,
    vec_peak: usize,
    reg_map: &mut RegMap,
) -> Result<(), DangerSignal> {
    let budget = profile.budget();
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
        if !gpr_pairs.is_empty() {
            if !has_gpr_move_cycle(&gpr_pairs) {
                let dummy = gpr_pool.first().copied().unwrap_or(PhysReg::gpr(0));
                moves.extend(sequentialize_move_pairs(&gpr_pairs, dummy));
            } else {
                let sg = scratch_gpr
                    .filter(|&r| !gpr_pairs.iter().any(|&(dst, src)| dst == r || src == r))
                    .or_else(|| {
                        pick_local_theta_scratch_gpr(profile, gpr_pool, region, &gpr_pairs, reg_map)
                    })
                    .ok_or(DangerSignal::RegisterSpill {
                        profile,
                        peak_gprs: budget.max_gprs + 1,
                        max_gprs: budget.max_gprs,
                        peak_vecs: vec_peak,
                        max_vecs: budget.max_vecs,
                    })?;
                moves.extend(sequentialize_move_pairs(&gpr_pairs, sg));
            }
        }
        if !vec_pairs.is_empty() {
            let sv = scratch_vec
                .filter(|&r| !vec_pairs.iter().any(|&(dst, src)| dst == r || src == r))
                .ok_or(DangerSignal::RegisterSpill {
                    profile,
                    peak_gprs: gpr_peak,
                    max_gprs: budget.max_gprs,
                    peak_vecs: budget.max_vecs + 1,
                    max_vecs: budget.max_vecs,
                })?;
            moves.extend(sequentialize_move_pairs(&vec_pairs, sv));
        }
        reg_map.loop_back_edges.insert(region.id, moves);
    }
    Ok(())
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
        .chain(reg_map.buf_regs.values().copied())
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
        .chain(reg_map.buf_regs.values())
        .chain(reg_map.hoisted_consts.iter().map(|(_, _, r)| r))
        .chain(
            reg_map
                .loop_back_edges
                .values()
                .flat_map(|ms| ms.iter().map(|m| &m.dst)),
        )
    {
        if profile.is_callee_saved(*reg) {
            callee_saved.insert(*reg);
        }
    }
    reg_map.callee_saved = callee_saved.into_iter().collect();
}
