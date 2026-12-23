//! Public chordal register allocation drivers.

use std::collections::BTreeSet;

use crate::ir::{
    ArchProfile, DangerSignal, Function, NodeId, Op, PhysReg, RegClass, RegMap, RvsdgModule,
};

use crate::opt::cold_spill::{
    color_class_with_plan, finalize_cold_stack_slots, hot_theta_nodes, precompute_remat_costs,
    precompute_unspillable, prepare_class_color_plan,
};

use super::super::types::{AllocTables, SpillResolutionState};
use super::abi::{compute_static_active, node_reg_class, setup_abi_and_pools};
use super::liveness::{build_cmp_lhs_fallbacks, compute_liveness};
use super::spill_bridge::{resolve_gpr_conflict, resolve_vec_conflict, sweep_gpr_conflicts};
use super::spill_sets::{aligned_frame_bytes_for_slots, apply_spill_set_coalescing};
use super::theta_moves::{
    CycleBreakPlan, CycleBreakTier, pick_reclaimed_scratch_gpr, record_peaks_and_callee_saved,
    schedule_theta_back_edges,
};
use super::theta_split::{SplitBoundaryPlan, split_theta_boundary_live_ranges};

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
    let (reg_map, _) = allocate_registers_with_plans(func, profile)?;
    Ok(reg_map)
}

/// Performs chordal register allocation and also returns any non-trivial
/// 3-tier cycle-breaking plans for `Theta` back-edges.
pub fn allocate_registers_with_plans(
    func: &Function,
    profile: ArchProfile,
) -> Result<(RegMap, Vec<CycleBreakPlan>), DangerSignal> {
    func.validate()?;
    allocate_registers_prevalidated_with_plans(func, profile)
}

/// Splits `Theta`-boundary live ranges when register pressure exceeds `profile`
/// capacity, then runs chordal register allocation with `SpillSet` coalescing.
pub fn allocate_registers_with_theta_split(
    func: &Function,
    profile: ArchProfile,
) -> Result<(Function, RegMap, Vec<SplitBoundaryPlan>), DangerSignal> {
    func.validate()?;
    let mut split_func = func.clone();
    let mut plans = split_theta_boundary_live_ranges(&mut split_func, profile);
    let reg_map = allocate_registers_prevalidated(&split_func, profile)?;
    for plan in &mut plans {
        plan.cold_slot = reg_map.stack_slots.get(&plan.orig_node).copied();
    }
    Ok((split_func, reg_map, plans))
}

/// Allocates registers on `func`, rescuing x86-64/AVX2 GPR spills (such as
/// `15/14` GPRs with idle XMM/YMM regs `vecs < 14`) via a closed-loop idle-vector
/// scalar offloading pass (`Broadcast -> Vec -> Cast`) driven by actual RA
/// `peak_gprs - max_gprs` feedback. Leaves `func` unchanged if rescue does not
/// eliminate the spill under strict TCB-compatible symbolic verification.
pub fn allocate_registers_with_idle_vec_rescue(
    func: &mut Function,
    profile: ArchProfile,
) -> Result<(RegMap, Vec<CycleBreakPlan>, usize), DangerSignal> {
    func.validate()?;
    let first = allocate_registers_prevalidated_with_plans(func, profile);
    let mut last_err = match first {
        Ok((rm, plans)) => return Ok((rm, plans, 0)),
        Err(err @ DangerSignal::RegisterSpill {
            peak_gprs,
            max_gprs,
            peak_vecs,
            max_vecs,
            ..
        }) => {
            let idle_vec_headroom = max_vecs.min(super::simd_lane_pack::XMM_SAFE_LIMIT);
            if profile != ArchProfile::X86_64Avx2
                || peak_gprs <= max_gprs
                || peak_vecs >= idle_vec_headroom
            {
                return Err(err);
            }
            err
        }
        Err(other) => return Err(other),
    };

    let mut candidate = func.clone();
    let before_nodes = candidate.nodes.len();
    let mut extra_margin = 0usize;
    for _ in 0..10 {
        let deficit = match last_err {
            DangerSignal::RegisterSpill {
                peak_gprs,
                max_gprs,
                peak_vecs,
                max_vecs,
                ..
            } => {
                let idle_vec_headroom = max_vecs.min(super::simd_lane_pack::XMM_SAFE_LIMIT);
                if peak_gprs <= max_gprs || peak_vecs >= idle_vec_headroom {
                    break;
                }
                peak_gprs - max_gprs
            }
            _ => break,
        };
        let changed = super::simd_lane_pack::offload::offload_high_pressure_scalars_with_budget(
            &mut candidate,
            None,
            None,
            extra_margin,
        );
        if !changed || candidate.validate().is_err() {
            if extra_margin == 0 {
                extra_margin = deficit;
                continue;
            }
            break;
        }
        match allocate_registers_prevalidated_with_plans(&candidate, profile) {
            Ok((rm, plans)) => {
                super::sym_check::verify_reg_map_symbolic_with_plans(&candidate, &rm, &plans)?;
                let offloaded = candidate.nodes.len().saturating_sub(before_nodes).max(1);
                *func = candidate;
                return Ok((rm, plans, offloaded));
            }
            Err(err @ DangerSignal::RegisterSpill { .. }) => {
                last_err = err;
                extra_margin = extra_margin.saturating_add(deficit);
            }
            Err(other) => return Err(other),
        }
    }
    Err(last_err)
}

fn allocate_registers_prevalidated_with_plans(
    func: &Function,
    profile: ArchProfile,
) -> Result<(RegMap, Vec<CycleBreakPlan>), DangerSignal> {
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
    let has_vec_ops = func.nodes.iter().any(|n| {
        n.ty.is_float()
            || matches!(
                n.op,
                Op::Broadcast { .. } | Op::Shuffle { .. } | Op::NarrowPack { .. }
            )
    });
    let node_class: Vec<Option<RegClass>> = if has_vec_ops {
        (0..num_nodes).map(|n| node_reg_class(func, n)).collect()
    } else {
        func.nodes
            .iter()
            .map(|n| (!n.ty.is_mem_token()).then_some(RegClass::Gpr))
            .collect()
    };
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

    let mut plans = schedule_theta_back_edges(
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
    let spill_plan =
        apply_spill_set_coalescing(func, &state.liveness, &state.spilled, &mut reg_map);
    let mut extra_scratch_slots = 0usize;
    let mut base_slot = spill_plan.slots_coalesced;
    for plan in &mut plans {
        if plan.tier == CycleBreakTier::StackScratch {
            let slot = u16::try_from(base_slot).unwrap_or(u16::MAX);
            plan.scratch_slot = Some(slot);
            for step in &mut plan.steps {
                match step {
                    super::theta_moves::CycleMoveStep::SaveToScratch { slot: s, .. }
                    | super::theta_moves::CycleMoveStep::RestoreFromScratch { slot: s, .. } => {
                        *s = slot;
                    }
                    _ => {}
                }
            }
            base_slot += 1;
            extra_scratch_slots += 1;
        }
    }
    if extra_scratch_slots > 0 {
        reg_map.frame_bytes =
            aligned_frame_bytes_for_slots(spill_plan.slots_coalesced + extra_scratch_slots);
    }

    Ok((reg_map, plans))
}
