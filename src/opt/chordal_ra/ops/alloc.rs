//! Public chordal register allocation drivers.

use std::collections::BTreeSet;

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, PhysReg, RegClass, RegMap, RvsdgModule,
};

use crate::opt::cold_spill::{
    color_class_with_plan, finalize_cold_stack_slots, hot_theta_nodes, precompute_remat_costs,
    precompute_unspillable, prepare_class_color_plan,
};

use super::super::types::{AllocTables, SpillResolutionState};
use super::abi::{compute_static_active, node_reg_class, setup_abi_and_pools};
use super::liveness::{build_cmp_lhs_fallbacks, compute_liveness};
use super::spill_bridge::{resolve_gpr_conflict, resolve_vec_conflict, sweep_gpr_conflicts};
use super::theta_moves::{
    pick_reclaimed_scratch_gpr, record_peaks_and_callee_saved, schedule_theta_back_edges,
};

/// Allocates physical registers for every function in `module`.
pub fn allocate_module_registers(
    module: &RvsdgModule,
    profile: ArchProfile,
) -> Result<Vec<RegMap>, DangerSignal> {
    crate::opt::ir_util::map_module_functions(module, |func| allocate_registers(func, profile))
}

/// Performs exact SSA liveness, O(V + E) MCS PEO chordal coloring, cost-guided
/// rematerialization, and cycle-broken `Theta` back-edge move scheduling.
pub fn allocate_registers(func: &Function, profile: ArchProfile) -> Result<RegMap, DangerSignal> {
    func.validate()?;
    allocate_registers_prevalidated(func, profile)
}

pub(crate) fn allocate_registers_prevalidated(
    func: &Function,
    profile: ArchProfile,
) -> Result<RegMap, DangerSignal> {
    let mut reg_map = RegMap {
        profile,
        ..RegMap::default()
    };
    let mut abi = setup_abi_and_pools(func, profile, &mut reg_map)?;

    let num_nodes = func.nodes.len();
    let static_active = compute_static_active(func);
    let hot_nodes = hot_theta_nodes(func);
    let mut unspillable = precompute_unspillable(func, &hot_nodes, &static_active);
    for &rep in abi.root_only_reps.values() {
        if let Some(slot) = unspillable.get_mut(rep) {
            *slot = true;
        }
    }
    let remat_costs = precompute_remat_costs(func);
    let node_class: Vec<Option<RegClass>> =
        (0..num_nodes).map(|n| node_reg_class(func, n)).collect();
    let cmp_lhs_fallbacks = build_cmp_lhs_fallbacks(func);

    let tables = AllocTables {
        func,
        hot_nodes: &hot_nodes,
        unspillable: &unspillable,
        remat_costs: &remat_costs,
        node_class: &node_class,
        static_active: &static_active,
        cmp_lhs_fallbacks: &cmp_lhs_fallbacks,
        buf_count: abi.used_for_bufs.len(),
    };

    let excluded = vec![false; num_nodes];
    let liveness = compute_liveness(func, &static_active, &excluded, &node_class);
    let mut state = SpillResolutionState {
        liveness,
        excluded,
        spilled: BTreeSet::new(),
        spill_scratch_1: abi.spill_scratch_1,
        unremovable_liveness: None,
        vec_clique_checked: false,
    };

    let gpr_plan = prepare_class_color_plan(func, &state.liveness, RegClass::Gpr, &abi.abi_prefs);
    let vec_plan = prepare_class_color_plan(func, &state.liveness, RegClass::Vec, &abi.abi_prefs);
    let gpr_assignments: Vec<(NodeId, PhysReg)>;
    let vec_assignments: Vec<(NodeId, PhysReg)>;
    loop {
        let gpr_map = match color_class_with_plan(
            profile,
            &state.liveness,
            &gpr_plan,
            &state.excluded,
            &abi.gpr_pool,
            &abi.abi_prefs,
        ) {
            Ok(gmap) => gmap,
            Err(conflict_nodes) => {
                resolve_gpr_conflict(
                    profile,
                    &tables,
                    &mut abi,
                    &mut reg_map,
                    &mut state,
                    &conflict_nodes,
                )?;
                sweep_gpr_conflicts(
                    profile,
                    &tables,
                    &mut abi,
                    &mut reg_map,
                    &mut state,
                    &gpr_plan,
                )?;
                continue;
            }
        };

        match color_class_with_plan(
            profile,
            &state.liveness,
            &vec_plan,
            &state.excluded,
            &abi.vec_pool,
            &abi.abi_prefs,
        ) {
            Ok(vmap) => {
                gpr_assignments = gpr_map;
                vec_assignments = vmap;
                break;
            }
            Err(conflict_nodes) => {
                resolve_vec_conflict(profile, &tables, &abi, &mut state, &conflict_nodes)?;
            }
        }
    }

    let gpr_peak = state.liveness.peak_gprs + tables.buf_count;
    let vec_peak = state.liveness.peak_vecs;

    let mut rep_to_buf = std::collections::BTreeMap::new();
    for (&buf_id, &rep) in &abi.root_only_reps {
        rep_to_buf.insert(rep, buf_id);
    }
    for (nid, reg) in gpr_assignments {
        if let Some(&buf_id) = rep_to_buf.get(&nid) {
            reg_map.buf_len_regs.insert(buf_id, reg);
        } else {
            reg_map.assignments.insert(nid, reg);
        }
    }
    for (nid, reg) in vec_assignments {
        reg_map.assignments.insert(nid, reg);
    }
    reg_map.hoisted_consts = Vec::new();
    if !abi.popped_scratch_gpr {
        reg_map.scratch_gpr = pick_reclaimed_scratch_gpr(func, profile, &abi.gpr_pool, &reg_map);
    }

    schedule_theta_back_edges(
        func,
        profile,
        &abi.gpr_pool,
        reg_map.scratch_gpr,
        abi.scratch_vec,
        gpr_peak,
        vec_peak,
        &mut reg_map,
    )?;
    record_peaks_and_callee_saved(profile, &mut reg_map);
    finalize_cold_stack_slots(&mut reg_map, &state.spilled, state.spill_scratch_1);

    Ok(reg_map)
}
