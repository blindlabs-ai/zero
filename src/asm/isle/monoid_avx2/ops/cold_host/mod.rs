//! Cold `Op::HostEffect` (`HostBarrier`) and post-exit cold `Op::Gamma`
//! lowering for guard-fail arms and post-loop epilogue regions in `monoid_avx2`.

mod env;
mod liveness;
mod lower;
mod schedule;
mod session;

use crate::ir::{BufAccess, Function, NodeId, Op, RegionId};
use crate::monoid::is_pure_passthrough;

use crate::asm::isle::simd_loop::region_any_op;

pub(in crate::asm::isle) use super::cold_chain::{
    BailoutSpec, PreColdResult, emit_mid_loop_cold, emit_post_loop_cold_chain,
    emit_post_loop_cold_ext, emit_pre_loop_cold_chain_reserved, emit_pre_loop_cold_ext,
};
pub(super) use env::{ColdEnv, bind_cold_const_bools, build_stmt_tracker};
pub(super) use schedule::{
    emit_cold_region_range, emit_cold_region_results, emit_cold_results_impl,
};
pub(in crate::asm::isle) use session::ColdHostSession;

/// Returns `true` if `reg_id` or any nested `Op::Gamma` branch contains `Op::HostEffect`.
pub(in crate::asm::isle) fn region_has_host_effect(func: &Function, reg_id: RegionId) -> bool {
    region_any_op(func, reg_id, &|op| matches!(op, Op::HostEffect { .. }))
}

fn is_wire_passthrough(func: &Function, reg_id: RegionId) -> bool {
    let reg = &func.regions[reg_id];
    is_pure_passthrough(func, reg)
        && reg
            .results
            .iter()
            .all(|&r| func.nodes[r].ty.is_mem_token() || reg.arguments.contains(&r))
}

fn is_cold_node(func: &Function, nid: NodeId) -> bool {
    match &func.nodes[nid].op {
        Op::HostEffect { .. } | Op::Store { .. } | Op::Theta { .. } => true,
        Op::Load { buf, .. } => func
            .bufs
            .get(usize::from(*buf))
            .is_some_and(|b| b.access == BufAccess::MutNoAlias),
        Op::Gamma { branches, .. } => !branches.iter().all(|&b| is_wire_passthrough(func, b)),
        _ => false,
    }
}

/// Returns `true` if `nid` is a cold `Op::Gamma` containing `Op::HostEffect` and no `Op::Theta`.
pub(in crate::asm::isle) fn is_cold_gamma(func: &Function, nid: NodeId) -> bool {
    matches!(
        &func.nodes[nid].op,
        Op::Gamma { branches, .. }
            if branches.iter().any(|&b| region_has_host_effect(func, b))
                && !branches
                    .iter()
                    .any(|&b| region_any_op(func, b, &|op| matches!(op, Op::Theta { .. })))
    )
}

/// Returns `true` if `reg_id.nodes[start_pos..end_pos]` contains any `HostEffect` or cold `Gamma`.
pub(in crate::asm::isle) fn has_cold_ops_in_range(
    func: &Function,
    reg_id: RegionId,
    start_pos: usize,
    end_pos: usize,
) -> bool {
    func.regions[reg_id]
        .nodes
        .get(start_pos..end_pos)
        .is_some_and(|nodes| nodes.iter().any(|&nid| is_cold_node(func, nid)))
}

/// Returns `true` if `reg_id.nodes[start_pos..]` contains any `HostEffect` or cold `Gamma`.
pub(in crate::asm::isle) fn has_cold_ops_after(
    func: &Function,
    reg_id: RegionId,
    start_pos: usize,
) -> bool {
    has_cold_ops_in_range(func, reg_id, start_pos, func.regions[reg_id].nodes.len())
}

/// Returns the position immediately after `owner` in `reg_id.nodes`, or `0`.
pub(in crate::asm::isle) fn pos_after_node(
    func: &Function,
    reg_id: RegionId,
    owner: NodeId,
) -> usize {
    func.regions[reg_id]
        .nodes
        .iter()
        .position(|&n| n == owner)
        .map_or(0, |p| p + 1)
}
