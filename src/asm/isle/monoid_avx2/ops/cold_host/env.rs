use std::collections::BTreeMap;

use crate::ir::{Function, NodeId, Op, PhysReg, RegMap};

use super::super::super::types::LowerCtx;
use super::super::expr::{ExprUseTracker, canon_expr_node, const_bool_val};
use super::super::guard_epilogue::EvalEnv;

pub(in crate::asm::isle::monoid_avx2::ops) struct ColdEnv<'a> {
    pub(in crate::asm::isle::monoid_avx2::ops) func: &'a Function,
    pub(in crate::asm::isle::monoid_avx2::ops) map: &'a RegMap,
    pub(in crate::asm::isle::monoid_avx2::ops) cache: BTreeMap<NodeId, PhysReg>,
    pub(in crate::asm::isle::monoid_avx2::ops) aliases: BTreeMap<NodeId, NodeId>,
    pub(in crate::asm::isle::monoid_avx2::ops) const_bools: BTreeMap<NodeId, bool>,
    pub(in crate::asm::isle::monoid_avx2::ops) allocs: Vec<PhysReg>,
    pub(in crate::asm::isle::monoid_avx2::ops) tracker: Option<ExprUseTracker>,
}

pub(in crate::asm::isle::monoid_avx2::ops) fn build_stmt_tracker(
    func: &Function,
    roots: &[NodeId],
    aliases: &BTreeMap<NodeId, NodeId>,
    pre_cached: &BTreeMap<NodeId, PhysReg>,
    last_use: &BTreeMap<NodeId, usize>,
    pos: usize,
) -> ExprUseTracker {
    let mut uses: BTreeMap<NodeId, usize> = BTreeMap::new();
    let project_map = BTreeMap::new();
    let mut stack: Vec<NodeId> = roots
        .iter()
        .map(|&r| canon_expr_node(func, r, aliases, &project_map))
        .collect();
    let mut visited = std::collections::BTreeSet::new();
    let mut ops = Vec::new();
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) || pre_cached.contains_key(&nid) {
            continue;
        }
        let Some(node) = func.nodes.get(nid) else {
            continue;
        };
        ops.clear();
        node.op.operands(&mut ops);
        for &op_id in &ops {
            let c = canon_expr_node(func, op_id, aliases, &project_map);
            *uses.entry(c).or_default() += 1;
            stack.push(c);
        }
    }
    uses.retain(|k, _| !pre_cached.contains_key(k) && last_use.get(k).copied().unwrap_or(0) <= pos);
    ExprUseTracker { project_map, uses }
}

pub(super) fn release_dead_stmt_roots(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    roots: &[NodeId],
    pos: usize,
    last_use: &BTreeMap<NodeId, usize>,
) {
    for &rn in roots {
        let c = canon_expr_node(ev.func, rn, &ev.aliases, &BTreeMap::new());
        if last_use.get(&c).copied().unwrap_or(0) <= pos
            && let Some(r) = ev
                .cache
                .get(&rn)
                .copied()
                .or_else(|| ev.cache.get(&c).copied())
            && let Some(al_pos) = ev.allocs.iter().position(|&ar| ar == r)
        {
            ev.allocs.remove(al_pos);
            ev.cache.retain(|_, &mut cr| cr != r);
            ctx.free_gpr(r);
        }
    }
}

pub(super) fn eval_with_stmt_tracker<R>(
    ev: &mut ColdEnv<'_>,
    roots: &[NodeId],
    pos: usize,
    last_use: &BTreeMap<NodeId, usize>,
    f: impl FnOnce(&mut ColdEnv<'_>) -> R,
) -> R {
    let pre_cache = ev.cache.clone();
    ev.tracker = Some(build_stmt_tracker(
        ev.func,
        roots,
        &ev.aliases,
        &pre_cache,
        last_use,
        pos,
    ));
    let out = f(ev);
    ev.tracker = None;
    out
}

pub(super) fn eval_ev(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    nid: NodeId,
    blk: usize,
) -> Option<PhysReg> {
    ctx.eval_expr_tracked(
        ev.func,
        nid,
        blk,
        ev.map,
        &mut ev.cache,
        &ev.aliases,
        &ev.const_bools,
        Some(&mut ev.allocs),
        ev.tracker.as_mut(),
    )
}

pub(super) fn release_dead_local_allocs(
    ctx: &mut LowerCtx,
    ev: &mut ColdEnv<'_>,
    local_defs: &[NodeId],
    pos: usize,
    last_use: &BTreeMap<NodeId, usize>,
) {
    for &def_id in local_defs {
        if last_use.get(&def_id).copied().unwrap_or(0) <= pos
            && let Some(r) = ev.cache.remove(&def_id)
            && !ev.cache.values().any(|&cr| cr == r)
            && let Some(al_pos) = ev.allocs.iter().position(|&ar| ar == r)
        {
            ev.allocs.remove(al_pos);
            ctx.free_gpr(r);
        }
    }
}

pub(in crate::asm::isle::monoid_avx2::ops) fn bind_cold_const_bools(
    func: &Function,
    owner_id: NodeId,
    results: &[NodeId],
    ev: &mut ColdEnv<'_>,
) {
    for (nid, node) in func.nodes.iter().enumerate() {
        if let Op::Project { owner, index } = node.op
            && owner == owner_id
            && let Some(&res_id) = results.get(index)
            && let Some(b) = const_bool_val(func, res_id, &ev.const_bools, &ev.aliases)
        {
            ev.const_bools.insert(nid, b);
        }
    }
}

pub(super) fn canon(func: &Function, nid: NodeId, aliases: &BTreeMap<NodeId, NodeId>) -> NodeId {
    canon_expr_node(func, nid, aliases, &BTreeMap::new())
}

pub(super) fn with_cold_env<R>(ev: &mut EvalEnv<'_>, f: impl FnOnce(&mut ColdEnv<'_>) -> R) -> R {
    let mut ce = ColdEnv {
        func: ev.func,
        map: ev.map,
        cache: std::mem::take(&mut ev.cache),
        aliases: std::mem::take(&mut ev.aliases),
        const_bools: std::mem::take(&mut ev.const_bools),
        allocs: std::mem::take(&mut ev.allocs),
        tracker: ev.tracker.take(),
    };
    let out = f(&mut ce);
    ev.cache = ce.cache;
    ev.aliases = ce.aliases;
    ev.const_bools = ce.const_bools;
    ev.allocs = ce.allocs;
    ev.tracker = ce.tracker;
    out
}
