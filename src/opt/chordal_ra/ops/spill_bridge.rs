//! Rematerialization, proven-clique fail-closed checks, and cold-spill bridge.

use crate::ir::{ArchProfile, DangerSignal, NodeId, Op, PhysReg, RegClass, RegMap};

use crate::opt::cold_spill::{
    ClassColorPlan, collect_conflict_clique, fails_with_proven_clique, is_clique,
    pick_cold_spill_candidate, pick_remat_candidate, reg_pool_mask, reserve_two_spill_scratches,
    try_pick_reg_for_node,
};

use super::super::types::{AbiSetup, AllocTables, LivenessGraph, SpillResolutionState};
use super::liveness::{compute_liveness, exclude_node_lazy};

fn compute_unremovable_liveness(
    tables: &AllocTables<'_>,
    liveness: &LivenessGraph,
    excluded: &[bool],
) -> LivenessGraph {
    let n = liveness.num_nodes;
    let mut keep = vec![false; n];
    let mut nodes_by_class = [Vec::new(), Vec::new()];
    for (cls_idx, class_nodes) in liveness.nodes_by_class.iter().enumerate() {
        nodes_by_class[cls_idx].reserve(class_nodes.len());
        for &nid in class_nodes {
            if !excluded[nid] && tables.unspillable[nid] && tables.remat_costs[nid].is_none() {
                keep[nid] = true;
                nodes_by_class[cls_idx].push(nid);
            }
        }
    }
    let mut adj = vec![Vec::new(); n];
    let mut active_deg = vec![0u32; n];
    let (mut peak_gprs, mut peak_vecs) = (0usize, 0usize);
    for (cls_idx, class_nodes) in nodes_by_class.iter().enumerate() {
        for &nid in class_nodes {
            let mut dst = Vec::new();
            for &u in &liveness.adj[nid] {
                if keep[u] {
                    dst.push(u);
                }
            }
            let deg = dst.len();
            active_deg[nid] = deg as u32;
            adj[nid] = dst;
            if cls_idx == 0 {
                peak_gprs = peak_gprs.max(deg + 1);
            } else {
                peak_vecs = peak_vecs.max(deg + 1);
            }
        }
    }
    LivenessGraph {
        num_nodes: n,
        nodes_by_class,
        adj,
        active_deg,
        coalesce_prefs: vec![Vec::new(); n],
        peak_gprs: peak_gprs.min(liveness.peak_gprs),
        peak_vecs: peak_vecs.min(liveness.peak_vecs),
    }
}

fn spill_signal(profile: ArchProfile, peak_gprs: usize, peak_vecs: usize) -> DangerSignal {
    let budget = profile.budget();
    DangerSignal::RegisterSpill {
        profile,
        peak_gprs,
        max_gprs: budget.max_gprs,
        peak_vecs,
        max_vecs: budget.max_vecs,
    }
}

fn try_remat_exclude(
    tables: &AllocTables<'_>,
    state: &mut SpillResolutionState,
    class: RegClass,
    conflict_nodes: &[NodeId],
    allow_global_fallback: bool,
    newly_excluded: &mut Vec<NodeId>,
) -> bool {
    let Some(candidate) = pick_remat_candidate(
        &state.liveness,
        class,
        conflict_nodes,
        &state.excluded,
        tables.remat_costs,
        allow_global_fallback,
    ) else {
        return false;
    };
    exclude_remat_node(tables, state, candidate, newly_excluded);
    let mut cur = candidate;
    for _ in 0..8 {
        let Op::Cast { val, .. } = tables.func.nodes[cur].op else {
            break;
        };
        if matches!(tables.func.nodes[val].op, Op::Cast { .. } | Op::SliceLen(_))
            && tables.static_active[val]
            && !state.excluded[val]
            && tables.remat_costs[val].is_some()
        {
            exclude_remat_node(tables, state, val, newly_excluded);
        }
        cur = val;
    }
    true
}

fn exclude_remat_node(
    tables: &AllocTables<'_>,
    state: &mut SpillResolutionState,
    nid: NodeId,
    newly_excluded: &mut Vec<NodeId>,
) {
    if state.excluded[nid] {
        return;
    }
    state.excluded[nid] = true;
    newly_excluded.push(nid);
    exclude_node_lazy(
        &mut state.liveness,
        nid,
        tables.node_class,
        tables.static_active,
        &state.excluded,
        tables.cmp_lhs_fallbacks,
    );
}

fn apply_cold_spill_node(
    profile: ArchProfile,
    tables: &AllocTables<'_>,
    abi: &mut AbiSetup,
    reg_map: &mut RegMap,
    state: &mut SpillResolutionState,
    spill_cand: NodeId,
    newly_excluded: &mut Vec<NodeId>,
) -> Result<(), DangerSignal> {
    let budget = profile.budget();
    if state.spilled.is_empty() {
        if abi.popped_scratch_gpr && abi.scratch_gpr.is_some() && state.spill_scratch_1.is_some() {
            if abi.gpr_pool.is_empty() {
                return Err(spill_signal(profile, budget.max_gprs + 1, 0));
            }
        } else {
            let (s0, s1) = reserve_two_spill_scratches(
                profile,
                &mut abi.gpr_pool,
                abi.scratch_gpr,
                abi.popped_scratch_gpr,
                budget.max_gprs,
                budget.max_vecs,
            )?;
            abi.scratch_gpr = Some(s0);
            abi.popped_scratch_gpr = true;
            state.spill_scratch_1 = Some(s1);
            reg_map.scratch_gpr = abi.scratch_gpr;
        }
        if let Some(ref ul) = state.unremovable_liveness
            && fails_with_proven_clique(ul, RegClass::Gpr, &abi.gpr_pool)
        {
            return Err(spill_signal(
                profile,
                (ul.peak_gprs + tables.buf_count).max(budget.max_gprs + 1),
                ul.peak_vecs,
            ));
        }
    }
    if !state.excluded[spill_cand] {
        state.excluded[spill_cand] = true;
        state.spilled.insert(spill_cand);
        newly_excluded.push(spill_cand);
        exclude_node_lazy(
            &mut state.liveness,
            spill_cand,
            tables.node_class,
            tables.static_active,
            &state.excluded,
            tables.cmp_lhs_fallbacks,
        );
    }
    Ok(())
}

pub(crate) fn resolve_gpr_conflict(
    profile: ArchProfile,
    tables: &AllocTables<'_>,
    abi: &mut AbiSetup,
    reg_map: &mut RegMap,
    state: &mut SpillResolutionState,
    conflict_nodes: &[NodeId],
) -> Result<Vec<NodeId>, DangerSignal> {
    let budget = profile.budget();
    if state.unremovable_liveness.is_none() {
        let ul = compute_unremovable_liveness(tables, &state.liveness, &state.excluded);
        if fails_with_proven_clique(&ul, RegClass::Gpr, &abi.gpr_pool) {
            if abi.required_host_scratches == 0
                && abi.popped_scratch_gpr
                && let Some(sg) = abi.scratch_gpr
            {
                abi.gpr_pool.push(sg);
                abi.popped_scratch_gpr = false;
                abi.scratch_gpr = None;
                reg_map.scratch_gpr = None;
                if !fails_with_proven_clique(&ul, RegClass::Gpr, &abi.gpr_pool) {
                    state.unremovable_liveness = Some(ul);
                    return Ok(Vec::new());
                }
            }
            return Err(spill_signal(
                profile,
                (ul.peak_gprs + tables.buf_count).max(budget.max_gprs + 1),
                ul.peak_vecs,
            ));
        }
        state.unremovable_liveness = Some(ul);
    }

    let mut active_clique: Vec<NodeId> = Vec::with_capacity(conflict_nodes.len());
    for &n in conflict_nodes {
        if !state.excluded[n] && !active_clique.contains(&n) {
            active_clique.push(n);
        }
    }

    let mut newly_excluded = Vec::new();
    if !try_remat_exclude(
        tables,
        state,
        RegClass::Gpr,
        &active_clique,
        true,
        &mut newly_excluded,
    ) {
        if let Some(spill_cand) = pick_cold_spill_candidate(
            tables.func,
            &state.liveness,
            &active_clique,
            &state.excluded,
            tables.hot_nodes,
            tables.unspillable,
            true,
        ) {
            apply_cold_spill_node(
                profile,
                tables,
                abi,
                reg_map,
                state,
                spill_cand,
                &mut newly_excluded,
            )?;
        } else {
            let exact_liveness = compute_liveness(
                tables.func,
                tables.static_active,
                &state.excluded,
                tables.node_class,
            );
            let gpr_peak = exact_liveness.peak_gprs + tables.buf_count;
            return Err(spill_signal(
                profile,
                gpr_peak.max(budget.max_gprs + 1),
                exact_liveness.peak_vecs,
            ));
        }
    }

    if is_clique(&state.liveness, &active_clique) {
        while active_clique
            .iter()
            .filter(|&&n| !state.excluded[n])
            .count()
            > abi.gpr_pool.len()
        {
            if try_remat_exclude(
                tables,
                state,
                RegClass::Gpr,
                &active_clique,
                false,
                &mut newly_excluded,
            ) {
                continue;
            }
            if let Some(spill_cand) = pick_cold_spill_candidate(
                tables.func,
                &state.liveness,
                &active_clique,
                &state.excluded,
                tables.hot_nodes,
                tables.unspillable,
                false,
            ) {
                apply_cold_spill_node(
                    profile,
                    tables,
                    abi,
                    reg_map,
                    state,
                    spill_cand,
                    &mut newly_excluded,
                )?;
            } else {
                break;
            }
        }
    }

    Ok(newly_excluded)
}

/// Single-pass PEO sweep that batch-resolves all remaining GPR clique conflicts in O(V + E)
/// before `allocate_registers` runs a clean full `color_class_with_plan` verification pass.
pub(crate) fn sweep_gpr_conflicts(
    profile: ArchProfile,
    tables: &AllocTables<'_>,
    abi: &mut AbiSetup,
    reg_map: &mut RegMap,
    state: &mut SpillResolutionState,
    plan: &ClassColorPlan,
) -> Result<(), DangerSignal> {
    let mut colors: Vec<Option<PhysReg>> = vec![None; state.liveness.num_nodes];
    let mut pool_mask = reg_pool_mask(&abi.gpr_pool);
    let mut idx = 0usize;
    while idx < plan.peo.len() {
        let v = plan.peo[idx];
        if state.excluded[v] {
            idx += 1;
            continue;
        }
        if let Some(reg) = try_pick_reg_for_node(
            profile,
            &state.liveness,
            plan,
            &state.excluded,
            &abi.gpr_pool,
            pool_mask,
            &abi.abi_prefs,
            &colors,
            v,
        ) {
            colors[v] = Some(reg);
            idx += 1;
            continue;
        }

        let clique = collect_conflict_clique(&state.liveness, &state.excluded, &colors, v);
        let prev_pool_len = abi.gpr_pool.len();
        let newly_excluded = resolve_gpr_conflict(profile, tables, abi, reg_map, state, &clique)?;
        if abi.gpr_pool.len() != prev_pool_len {
            colors.fill(None);
            pool_mask = reg_pool_mask(&abi.gpr_pool);
            idx = 0;
            continue;
        }
        for nid in newly_excluded {
            colors[nid] = None;
        }
        if state.excluded[v] {
            idx += 1;
        } else if let Some(reg) = try_pick_reg_for_node(
            profile,
            &state.liveness,
            plan,
            &state.excluded,
            &abi.gpr_pool,
            pool_mask,
            &abi.abi_prefs,
            &colors,
            v,
        ) {
            colors[v] = Some(reg);
            idx += 1;
        } else {
            break;
        }
    }
    Ok(())
}

pub(crate) fn resolve_vec_conflict(
    profile: ArchProfile,
    tables: &AllocTables<'_>,
    abi: &AbiSetup,
    state: &mut SpillResolutionState,
    conflict_nodes: &[NodeId],
) -> Result<(), DangerSignal> {
    let budget = profile.budget();
    if !state.vec_clique_checked {
        state.vec_clique_checked = true;
        let ul = state.unremovable_liveness.get_or_insert_with(|| {
            compute_unremovable_liveness(tables, &state.liveness, &state.excluded)
        });
        if fails_with_proven_clique(ul, RegClass::Vec, &abi.vec_pool) {
            return Err(spill_signal(
                profile,
                ul.peak_gprs + tables.buf_count,
                ul.peak_vecs.max(budget.max_vecs + 1),
            ));
        }
    }

    let mut newly_excluded = Vec::new();
    if try_remat_exclude(
        tables,
        state,
        RegClass::Vec,
        conflict_nodes,
        true,
        &mut newly_excluded,
    ) {
        return Ok(());
    }

    let exact_liveness = compute_liveness(
        tables.func,
        tables.static_active,
        &state.excluded,
        tables.node_class,
    );
    let gpr_peak = exact_liveness.peak_gprs + tables.buf_count;
    Err(spill_signal(
        profile,
        gpr_peak,
        exact_liveness.peak_vecs.max(budget.max_vecs + 1),
    ))
}
