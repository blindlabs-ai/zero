use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{NodeId, Op, PhysReg, RegionId};
use crate::monoid::{const_i64, unwrap_idx_and_cast};

use super::super::super::types::LowerCtx;
use super::super::guard_epilogue::EvalEnv;
use super::env::{
    ColdEnv, canon, eval_ev, eval_with_stmt_tracker, release_dead_local_allocs, with_cold_env,
};
use super::liveness::is_mem_only_node;
use super::lower::{emit_cold_load, emit_cold_range_impl, emit_cold_range_with_deferred};

fn collect_deferred_dag(
    ev: &ColdEnv<'_>,
    nid: NodeId,
    deferred_set: &BTreeSet<NodeId>,
    visited: &mut BTreeSet<NodeId>,
    dep: &mut BTreeSet<NodeId>,
    sched: &mut Vec<NodeId>,
) -> bool {
    let cur = canon(ev.func, nid, &ev.aliases);
    if ev.cache.contains_key(&cur) {
        return false;
    }
    if !visited.insert(cur) {
        return dep.contains(&cur);
    }
    if deferred_set.contains(&cur) {
        dep.insert(cur);
        sched.push(cur);
        return true;
    }
    let Some(node) = ev.func.nodes.get(cur) else {
        return false;
    };
    let mut ops = Vec::new();
    node.op.operands(&mut ops);
    let mut any_dep = false;
    for op_id in ops {
        if !is_mem_only_node(ev.func, op_id)
            && collect_deferred_dag(ev, op_id, deferred_set, visited, dep, sched)
        {
            any_dep = true;
        }
    }
    if any_dep && !matches!(node.op, Op::Gamma { .. }) {
        dep.insert(cur);
        sched.push(cur);
    }
    any_dep
}

fn mark_pure_step_uses(
    ev: &ColdEnv<'_>,
    root: NodeId,
    step_pos: usize,
    stop_at: &BTreeSet<NodeId>,
    last_use: &mut BTreeMap<NodeId, usize>,
) {
    let (mut stack, mut ops, mut seen) = (vec![root], Vec::new(), BTreeSet::new());
    while let Some(raw) = stack.pop() {
        let nid = canon(ev.func, raw, &ev.aliases);
        if !seen.insert(nid) {
            continue;
        }
        last_use
            .entry(nid)
            .and_modify(|p| *p = (*p).max(step_pos))
            .or_insert(step_pos);
        if stop_at.contains(&nid) {
            continue;
        }
        let Some(node) = ev.func.nodes.get(nid) else {
            continue;
        };
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            if !is_mem_only_node(ev.func, op_id) {
                stack.push(op_id);
            }
        }
    }
}

fn eval_deferred_schedule(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    deferred_loads: &[NodeId],
    non_mem_results: &[NodeId],
    end_blk: usize,
) -> Option<(usize, BTreeMap<NodeId, usize>)> {
    let func = ev.func;
    let deferred_set: BTreeSet<NodeId> = deferred_loads.iter().copied().collect();
    let (mut visited, mut dep, mut schedule) = (BTreeSet::new(), BTreeSet::new(), Vec::new());
    for &res_id in non_mem_results {
        collect_deferred_dag(
            ev,
            res_id,
            &deferred_set,
            &mut visited,
            &mut dep,
            &mut schedule,
        );
    }
    let pre_existing: BTreeSet<NodeId> = ev.cache.keys().copied().collect();
    let mut stop_at = pre_existing.clone();
    stop_at.extend(dep.iter().copied());
    let mut step_lu: BTreeMap<NodeId, usize> =
        pre_existing.iter().map(|&k| (k, usize::MAX)).collect();
    let mut ops = Vec::new();
    for (pos, &nid) in schedule.iter().enumerate() {
        if let Op::Load { idx, .. } = &func.nodes[nid].op
            && deferred_set.contains(&nid)
        {
            let u = unwrap_idx_and_cast(func, *idx);
            if const_i64(func, u) != Some(0) {
                mark_pure_step_uses(ev, u, pos, &stop_at, &mut step_lu);
            }
        } else {
            ops.clear();
            func.nodes[nid].op.operands(&mut ops);
            for &op_id in &ops {
                if !is_mem_only_node(func, op_id) {
                    mark_pure_step_uses(ev, op_id, pos, &stop_at, &mut step_lu);
                }
            }
        }
    }
    let tail_pos = schedule.len();
    for &res_id in non_mem_results {
        mark_pure_step_uses(ev, res_id, tail_pos, &stop_at, &mut step_lu);
    }
    for &res_id in non_mem_results {
        step_lu.insert(canon(func, res_id, &ev.aliases), usize::MAX);
    }
    let (mut sched_defs, mut sched_set) = (Vec::new(), BTreeSet::new());
    for (pos, &nid) in schedule.iter().enumerate() {
        if let Op::Load { buf, idx, .. } = &func.nodes[nid].op
            && deferred_set.contains(&nid)
        {
            emit_cold_load(ctx, ev, nid, *buf, *idx, pos, end_blk, &step_lu)?;
        } else {
            eval_with_stmt_tracker(ev, &[nid], pos, &step_lu, |ev| {
                eval_ev(ctx, ev, nid, end_blk)
            })?;
        }
        for &k in std::iter::once(&nid).chain(ev.cache.keys()) {
            if !pre_existing.contains(&k) && sched_set.insert(k) {
                sched_defs.push(k);
            }
        }
        release_dead_local_allocs(ctx, ev, &sched_defs, pos, &step_lu);
    }
    Some((tail_pos, step_lu))
}

pub(in crate::asm::isle::monoid_avx2::ops) fn emit_cold_results_impl(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    reg_id: RegionId,
    start_pos: usize,
    cur_blk: usize,
) -> Option<(usize, Vec<Option<PhysReg>>)> {
    let func = ev.func;
    let end_pos = func.regions[reg_id].nodes.len();
    let mut deferred_loads = Vec::new();
    let end_blk = emit_cold_range_with_deferred(
        ctx,
        ev,
        reg_id,
        start_pos,
        end_pos,
        cur_blk,
        Some(&mut deferred_loads),
    )?;
    let results = &func.regions[reg_id].results;
    let non_mem: Vec<NodeId> = results
        .iter()
        .copied()
        .filter(|&r| !func.nodes[r].ty.is_mem_token())
        .collect();
    let (tail_pos, tail_lu) = if deferred_loads.is_empty() {
        let lu = non_mem
            .iter()
            .map(|&r| (canon(func, r, &ev.aliases), usize::MAX))
            .collect();
        (0, lu)
    } else {
        eval_deferred_schedule(ctx, ev, &deferred_loads, &non_mem, end_blk)?
    };
    eval_with_stmt_tracker(ev, &non_mem, tail_pos, &tail_lu, |ev| {
        let mut res_regs = Vec::with_capacity(results.len());
        for &res_id in results {
            let reg = if func.nodes[res_id].ty.is_mem_token() {
                None
            } else {
                Some(eval_ev(ctx, ev, res_id, end_blk)?)
            };
            res_regs.push(reg);
        }
        Some((end_blk, res_regs))
    })
}

/// Lowers `Op::HostEffect` (`HostBarrier`) and cold `Op::Gamma` diamonds in
/// `reg_id.nodes[start_pos..end_pos]`, returning the ending block.
pub(in crate::asm::isle::monoid_avx2::ops) fn emit_cold_region_range(
    ctx: &mut LowerCtx,
    ev: &mut EvalEnv<'_>,
    reg_id: RegionId,
    start_pos: usize,
    end_pos: usize,
    cur_blk: usize,
) -> Option<usize> {
    with_cold_env(ev, |ce| {
        emit_cold_range_impl(ctx, ce, reg_id, start_pos, end_pos, cur_blk)
    })
}

/// Lowers `Op::HostEffect` (`HostBarrier`) and cold `Op::Gamma` diamonds in
/// `reg_id.nodes[start_pos..]`, returning `(end_blk, result_regs)`.
pub(in crate::asm::isle::monoid_avx2::ops) fn emit_cold_region_results(
    ctx: &mut LowerCtx,
    ev: &mut EvalEnv<'_>,
    reg_id: RegionId,
    start_pos: usize,
    cur_blk: usize,
) -> Option<(usize, Vec<Option<PhysReg>>)> {
    with_cold_env(ev, |ce| {
        emit_cold_results_impl(ctx, ce, reg_id, start_pos, cur_blk)
    })
}
