//! Exact RVSDG SSA liveness, O(V + E) Maximum Cardinality Search (MCS) chordal
//! graph coloring, cost-guided rematerialization, and cycle-broken `Theta`
//! back-edge parallel-move sequentialization.

mod consts;
mod ops;
mod types;

#[cfg(test)]
mod tests;

pub(crate) use ops::abi::{classify_buf_len_liveness, node_reg_class};
pub(crate) use ops::alloc::allocate_registers_prevalidated;
pub use ops::alloc::{
    allocate_module_registers, allocate_registers, allocate_registers_with_idle_vec_rescue,
    allocate_registers_with_plans, allocate_registers_with_theta_split,
};
pub(crate) use ops::ershov::apply_pre_ra_collapse_status;
pub use ops::ershov::{
    apply_pre_ra_collapse, compute_region_ershov_numbers, dedup_outer_to_inner_invariants,
    schedule_region_ershov, sink_pure_offsets_to_uses,
};
pub use ops::spill_sets::{SpillSet, SpillSetPlan, verify_spill_sets_disjoint};
pub use ops::sym_check::{
    SymVal, verify_cycle_break_plan, verify_reg_map_symbolic, verify_reg_map_symbolic_with_plans,
};
pub use ops::theta_moves::{
    CycleBreakPlan, CycleBreakTier, CycleMoveStep, break_parallel_moves_3tier,
};
pub use ops::theta_pack::{pack_theta_u32_invariants, prune_invariant_passthroughs};
pub use ops::theta_split::{
    SplitBoundaryPlan, split_hot_theta_live_ranges, split_theta_boundary_live_ranges,
};
pub(crate) use types::LivenessGraph;
