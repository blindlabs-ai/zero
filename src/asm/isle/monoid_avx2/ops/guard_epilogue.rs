//! Multi-Gamma guard lowering, early-exit epilogue projection, and
//! root-result propagation for `monoid_avx2`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AluKind, ArchProfile, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap,
};

use crate::monoid::{
    const_i64, dag_references_node as dag_refs, is_pure_passthrough, unwrap_idx_and_cast,
};

use super::super::types::{EarlyFlagSpec, LowerCtx, ThetaLoc};
use super::cold_host::{
    emit_cold_region_results, has_cold_ops_after, has_cold_ops_in_range, pos_after_node,
    region_has_host_effect,
};
use super::epilogue_const::{
    bind_owner_const_bools, build_fail_use_tracker, propagate_const_bools_in_region,
};
use super::expr::{ExprUseTracker, canon_expr_node, const_bool_val};
use super::prefix_gamma::{emit_prefix_region, eval_guard_pred_tracked};
use crate::asm::isle::{LoweredFunction, SelectedClass};

pub(super) struct GuardFailSite {
    pub(super) gamma_idx: usize,
    pub(super) guard_blk: usize,
    pub(super) branch_instr_idx: usize,
    pub(super) early_br: usize,
    pub(super) aliases_snapshot: BTreeMap<NodeId, NodeId>,
    pub(super) cache_snapshot: BTreeMap<NodeId, PhysReg>,
}

pub(super) struct OuterGuardState {
    pub(super) aliases: BTreeMap<NodeId, NodeId>,
    pub(super) cache: BTreeMap<NodeId, PhysReg>,
    pub(super) entry_allocs: Vec<PhysReg>,
    pub(super) fail_sites: Vec<GuardFailSite>,
    pub(super) fail_cache_gprs: Vec<PhysReg>,
    pub(super) loop_pre_blk: usize,
}

impl OuterGuardState {
    pub(super) fn emit_entry_guards_for_strip(
        ctx: &mut LowerCtx,
        func: &Function,
        plan: &super::super::types::MonoidLoopPlan,
        map: &RegMap,
    ) -> Option<Self> {
        let init_is_zero = plan
            .init_acc
            .is_none_or(|nid| const_i64(func, nid) == Some(0));
        if init_is_zero
            && let Some(gs) = Self::emit_entry_guards_for_skip(
                ctx,
                func,
                &plan.loc,
                &plan.bound_nodes,
                plan.init_iv,
                plan.signed_cmp,
                None,
            )
        {
            return Some(gs);
        }
        Self::emit_entry_guards(ctx, func, &plan.loc, map)
    }

    pub(super) fn emit_entry_guards_for_latch(
        ctx: &mut LowerCtx,
        func: &Function,
        loc: &ThetaLoc,
        bound_nodes: &[NodeId],
        init_iv: i64,
        signed_cmp: bool,
        init_latch: NodeId,
        map: &RegMap,
    ) -> Option<Self> {
        if let Some(gs) = Self::emit_entry_guards_for_skip(
            ctx,
            func,
            loc,
            bound_nodes,
            init_iv,
            signed_cmp,
            Some(init_latch),
        ) {
            return Some(gs);
        }
        Self::emit_entry_guards(ctx, func, loc, map)
    }

    fn emit_entry_guards_for_skip(
        ctx: &mut LowerCtx,
        func: &Function,
        loc: &ThetaLoc,
        bound_nodes: &[NodeId],
        init_iv: i64,
        signed_cmp: bool,
        expected_init: Option<NodeId>,
    ) -> Option<Self> {
        if init_iv == 0
            && bound_nodes.len() == 2
            && loc.outer_gamma_chain.len() == 1
            && let Some((gamma_id, cont_br)) = loc.outer_gamma_chain.first().copied()
            && let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes[gamma_id].op
            && let Some(&early_reg_id) = branches.get(1 - cont_br)
            && let Some(&cont_reg_id) = branches.get(cont_br)
            && !region_has_host_effect(func, early_reg_id)
            && func.regions[early_reg_id]
                .nodes
                .iter()
                .all(|&n| matches!(func.nodes[n].op, Op::ConstInt(_)))
        {
            let prefix_end = func.regions[func.root_region]
                .nodes
                .iter()
                .position(|&n| n == gamma_id)
                .unwrap_or(0);
            let is_zero_lt = |cmp_id: NodeId| -> Option<NodeId> {
                let Op::Cmp(ck, l, r) = func.nodes[cmp_id].op else {
                    return None;
                };
                match ck {
                    CmpKind::Ult if !signed_cmp && const_i64(func, l) == Some(0) => Some(r),
                    CmpKind::Ugt if !signed_cmp && const_i64(func, r) == Some(0) => Some(l),
                    CmpKind::Lt if signed_cmp && const_i64(func, l) == Some(0) => Some(r),
                    CmpKind::Gt if signed_cmp && const_i64(func, r) == Some(0) => Some(l),
                    _ => None,
                }
            };
            let resolve_cont = |bn: NodeId| -> NodeId {
                if let Op::RegionArg { region, index } = func.nodes[bn].op
                    && region == cont_reg_id
                    && let Some(&inp) = inputs.get(index)
                {
                    inp
                } else {
                    bn
                }
            };
            let early_matches_init = func.regions[early_reg_id]
                .results
                .iter()
                .filter(|&&r| !func.nodes[r].ty.is_mem_token())
                .all(|&r| {
                    let resolved = func.regions[early_reg_id]
                        .arguments
                        .iter()
                        .position(|&a| a == r)
                        .and_then(|idx| inputs.get(idx))
                        .copied()
                        .unwrap_or(r);
                    match expected_init {
                        None => const_i64(func, resolved) == Some(0),
                        Some(exp) => {
                            resolved == exp
                                || (const_i64(func, resolved).is_some()
                                    && const_i64(func, resolved) == const_i64(func, exp))
                        }
                    }
                });
            let bn0 = resolve_cont(bound_nodes[0]);
            let bn1 = resolve_cont(bound_nodes[1]);
            if !has_cold_ops_in_range(func, func.root_region, 0, prefix_end)
                && early_matches_init
                && let Op::BitAnd(c0, c1) = func.nodes[*pred].op
                && let (Some(b0), Some(b1)) = (is_zero_lt(c0), is_zero_lt(c1))
                && ((b0 == bn0 && b1 == bn1) || (b0 == bn1 && b1 == bn0))
            {
                let entry_blk = ctx.new_block(func.root_region, false, false);
                let mut aliases = BTreeMap::new();
                let cont_reg = &func.regions[cont_reg_id];
                for (i, &inp) in inputs.iter().enumerate() {
                    if !func.nodes[inp].ty.is_mem_token() {
                        aliases.insert(cont_reg.arguments[i], inp);
                    }
                }
                return Some(Self {
                    aliases,
                    cache: BTreeMap::new(),
                    entry_allocs: Vec::new(),
                    fail_sites: Vec::new(),
                    fail_cache_gprs: Vec::new(),
                    loop_pre_blk: entry_blk,
                });
            }
        }
        None
    }

    pub(super) fn emit_entry_guards(
        ctx: &mut LowerCtx,
        func: &Function,
        loc: &ThetaLoc,
        map: &RegMap,
    ) -> Option<Self> {
        let mut entry_blk = ctx.new_block(func.root_region, false, false);
        let mut pre_ev = EvalEnv {
            func,
            loc,
            map,
            cache: BTreeMap::new(),
            aliases: BTreeMap::new(),
            const_bools: BTreeMap::new(),
            allocs: Vec::new(),
            tracker: None,
        };
        let first_owner = loc
            .outer_gamma_chain
            .first()
            .map_or(loc.theta_node, |&(g, _)| g);
        let prefix_end = func.regions[func.root_region]
            .nodes
            .iter()
            .position(|&n| n == first_owner)
            .unwrap_or(0);
        entry_blk = emit_prefix_region(ctx, &mut pre_ev, func.root_region, prefix_end, entry_blk)?;
        let mut cache = pre_ev.cache;
        let mut entry_allocs = pre_ev.allocs;
        if loc.outer_gamma_chain.is_empty() {
            return Some(Self {
                aliases: BTreeMap::new(),
                cache,
                entry_allocs,
                fail_sites: Vec::new(),
                fail_cache_gprs: Vec::new(),
                loop_pre_blk: entry_blk,
            });
        }

        let mut aliases = BTreeMap::new();
        let mut fail_sites = Vec::with_capacity(loc.outer_gamma_chain.len());
        let mut cur_blk = entry_blk;
        for (gamma_idx, &(gamma_id, cont_br)) in loc.outer_gamma_chain.iter().enumerate() {
            let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes[gamma_id].op
            else {
                return None;
            };
            let pred_was_cached = cache.contains_key(pred);
            let prev_len = entry_allocs.len();
            let mut pred_ev = EvalEnv {
                func,
                loc,
                map,
                cache,
                aliases,
                const_bools: BTreeMap::new(),
                allocs: entry_allocs,
                tracker: None,
            };
            let r_pred = eval_guard_pred_tracked(ctx, &mut pred_ev, gamma_idx, *pred, cur_blk)?;
            cache = pred_ev.cache;
            aliases = pred_ev.aliases;
            entry_allocs = pred_ev.allocs;
            let branch_instr_idx = ctx.branch_if(cur_blk, r_pred, cont_br == 1, usize::MAX);
            if !pred_was_cached {
                cache.remove(pred);
                if !cache.values().any(|&r| r == r_pred)
                    && let Some(pos) = entry_allocs[prev_len..].iter().position(|&r| r == r_pred)
                {
                    entry_allocs.remove(prev_len + pos);
                    ctx.free_gpr(r_pred);
                }
            }
            let early_reg_id = *branches.get(1 - cont_br)?;
            let mut cache_snapshot = BTreeMap::new();
            for (&nid, &r) in &cache {
                if !func.regions[early_reg_id].nodes.is_empty()
                    || func.regions[early_reg_id].results.contains(&nid)
                    || func.regions[func.root_region].results.contains(&nid)
                {
                    cache_snapshot.insert(nid, r);
                }
            }
            fail_sites.push(GuardFailSite {
                gamma_idx,
                guard_blk: cur_blk,
                branch_instr_idx,
                early_br: 1 - cont_br,
                aliases_snapshot: aliases.clone(),
                cache_snapshot,
            });

            let cont_reg_id = *branches.get(cont_br)?;
            let cont_reg = &func.regions[cont_reg_id];
            for (i, &inp) in inputs.iter().enumerate() {
                if !func.nodes[inp].ty.is_mem_token() {
                    aliases.insert(cont_reg.arguments[i], inp);
                }
            }
            cur_blk = ctx.new_block(cont_reg_id, false, false);
            let next_owner = loc
                .outer_gamma_chain
                .get(gamma_idx + 1)
                .map_or(loc.theta_node, |&(g, _)| g);
            let cont_end = cont_reg
                .nodes
                .iter()
                .position(|&n| n == next_owner)
                .unwrap_or(0);
            let mut cont_ev = EvalEnv {
                func,
                loc,
                map,
                cache,
                aliases,
                const_bools: BTreeMap::new(),
                allocs: entry_allocs,
                tracker: None,
            };
            cur_blk = emit_prefix_region(ctx, &mut cont_ev, cont_reg_id, cont_end, cur_blk)?;
            cache = cont_ev.cache;
            aliases = cont_ev.aliases;
            entry_allocs = cont_ev.allocs;
        }

        let mut fail_cache_gprs = Vec::new();
        for site in &fail_sites {
            for &r in site.cache_snapshot.values() {
                if !fail_cache_gprs.contains(&r) {
                    fail_cache_gprs.push(r);
                    ctx.pin_fail_gpr(r);
                }
            }
        }

        Some(Self {
            aliases,
            cache,
            entry_allocs,
            fail_sites,
            fail_cache_gprs,
            loop_pre_blk: cur_blk,
        })
    }

    pub(super) fn release_pre_cache(&mut self, ctx: &mut LowerCtx, keep: &[PhysReg]) {
        for r in self.entry_allocs.drain(..) {
            if !keep.contains(&r) && !self.fail_cache_gprs.contains(&r) {
                ctx.free_gpr(r);
            }
        }
        for r in self.cache.values().copied().collect::<Vec<_>>() {
            if !keep.contains(&r) && !self.fail_cache_gprs.contains(&r) {
                ctx.free_gpr(r);
            }
        }
        self.cache.clear();
    }

    pub(super) fn emit_fail_blocks(
        &self,
        ctx: &mut LowerCtx,
        func: &Function,
        loc: &ThetaLoc,
        map: &RegMap,
    ) -> Option<()> {
        for site in &self.fail_sites {
            let (gamma_id, _) = loc.outer_gamma_chain[site.gamma_idx];
            let Op::Gamma {
                inputs, branches, ..
            } = &func.nodes[gamma_id].op
            else {
                return None;
            };
            let early_reg_id = *branches.get(site.early_br)?;
            let fail_blk = ctx.new_block(early_reg_id, false, false);
            ctx.patch_branch_target(site.guard_blk, site.branch_instr_idx, fail_blk);

            ctx.reset_for_disjoint_block();
            let mut ev_aliases = site.aliases_snapshot.clone();
            let early_reg = &func.regions[early_reg_id];
            for (i, &inp) in inputs.iter().enumerate() {
                if !func.nodes[inp].ty.is_mem_token() {
                    ev_aliases.insert(early_reg.arguments[i], inp);
                }
            }
            let tracker = if region_has_host_effect(func, early_reg_id) {
                None
            } else {
                Some(build_fail_use_tracker(
                    func,
                    loc,
                    site.gamma_idx,
                    gamma_id,
                    early_reg_id,
                    &ev_aliases,
                )?)
            };
            let mut ev = EvalEnv {
                func,
                loc,
                map,
                cache: site.cache_snapshot.clone(),
                aliases: ev_aliases,
                const_bools: BTreeMap::new(),
                allocs: Vec::new(),
                tracker,
            };

            let (post_fail_blk, init_tuple) = if has_cold_ops_after(func, early_reg_id, 0) {
                emit_cold_region_results(ctx, &mut ev, early_reg_id, 0, fail_blk)?
            } else {
                let mut init_tuple = Vec::with_capacity(early_reg.results.len());
                for &res_id in &early_reg.results {
                    if func.nodes[res_id].ty.is_mem_token() {
                        init_tuple.push(None);
                    } else {
                        let r = ctx.eval_expr_tracked(
                            func,
                            res_id,
                            fail_blk,
                            map,
                            &mut ev.cache,
                            &ev.aliases,
                            &ev.const_bools,
                            Some(&mut ev.allocs),
                            ev.tracker.as_mut(),
                        )?;
                        init_tuple.push(Some(r));
                    }
                }
                (fail_blk, init_tuple)
            };

            bind_owner_const_bools(func, gamma_id, &early_reg.results, 0, &mut ev);
            let (end_blk, ret_regs) = propagate_gamma_chain_to_root(
                ctx,
                &mut ev,
                site.gamma_idx,
                gamma_id,
                &init_tuple,
                post_fail_blk,
            )?;
            ctx.ret(end_blk, ret_regs);
            for r in ev.allocs {
                ctx.free_gpr(r);
            }
        }
        Some(())
    }
}

pub(super) fn for_each_owner_project(
    func: &Function,
    owner_id: NodeId,
    mut f: impl FnMut(NodeId, usize),
) {
    let reg = &func.regions[func.nodes[owner_id].region];
    for &nid in &reg.nodes {
        if let Op::Project { owner, index } = func.nodes[nid].op
            && owner == owner_id
        {
            f(nid, index);
        }
    }
}

pub(super) fn visit_fail_uses(
    func: &Function,
    nid: NodeId,
    aliases: &BTreeMap<NodeId, NodeId>,
    project_map: &BTreeMap<NodeId, NodeId>,
    uses: &mut BTreeMap<NodeId, usize>,
) {
    let c = canon_expr_node(func, nid, aliases, project_map);
    let cnt = uses.entry(c).or_insert(0);
    *cnt += 1;
    if *cnt > 1 {
        return;
    }
    let Some(node) = func.nodes.get(c) else {
        return;
    };
    match &node.op {
        Op::Load { idx, .. } => {
            let u = unwrap_idx_and_cast(func, *idx);
            if const_i64(func, u) != Some(0) {
                visit_fail_uses(func, u, aliases, project_map, uses);
            }
        }
        Op::Cast { val, .. } | Op::BitNot(val) => {
            visit_fail_uses(func, *val, aliases, project_map, uses);
        }
        Op::Add(a, b)
        | Op::Sub(a, b)
        | Op::Mul(a, b)
        | Op::Shl(a, b)
        | Op::Shr(a, b)
        | Op::Ushr(a, b)
        | Op::BitAnd(a, b)
        | Op::BitOr(a, b)
        | Op::BitXor(a, b)
        | Op::Min(a, b)
        | Op::Max(a, b) => {
            visit_fail_uses(func, *a, aliases, project_map, uses);
            if !matches!(func.nodes[*b].op, Op::ConstInt(_)) {
                visit_fail_uses(func, *b, aliases, project_map, uses);
            }
        }
        Op::Cmp(_, a, b) => {
            visit_fail_uses(func, *a, aliases, project_map, uses);
            visit_fail_uses(func, *b, aliases, project_map, uses);
        }
        Op::Select { cond, t_val, f_val } => {
            visit_fail_uses(func, *cond, aliases, project_map, uses);
            visit_fail_uses(func, *t_val, aliases, project_map, uses);
            visit_fail_uses(func, *f_val, aliases, project_map, uses);
        }
        Op::Project { owner, index } => {
            if let Op::Gamma {
                pred,
                inputs,
                branches,
                ..
            } = &func.nodes[*owner].op
                && branches.len() == 2
                && is_pure_passthrough(func, &func.regions[branches[0]])
                && is_pure_passthrough(func, &func.regions[branches[1]])
            {
                visit_fail_uses(func, *pred, aliases, project_map, uses);
                for &br in branches {
                    let breg = &func.regions[br];
                    if let Some(&res) = breg.results.get(*index) {
                        let mut br_aliases = aliases.clone();
                        for (i, &inp) in inputs.iter().enumerate() {
                            if !func.nodes[inp].ty.is_mem_token() {
                                br_aliases.insert(breg.arguments[i], inp);
                            }
                        }
                        visit_fail_uses(func, res, &br_aliases, project_map, uses);
                    }
                }
            }
        }
        _ => {}
    }
}

pub(super) fn bind_owner_projects(
    func: &Function,
    owner_id: NodeId,
    tuple: &[Option<PhysReg>],
    cache: &mut BTreeMap<NodeId, PhysReg>,
) {
    for_each_owner_project(func, owner_id, |nid, index| {
        if let Some(Some(r)) = tuple.get(index) {
            cache.insert(nid, *r);
        }
    });
}

pub(super) struct EvalEnv<'a> {
    pub(super) func: &'a Function,
    pub(super) loc: &'a ThetaLoc,
    pub(super) map: &'a RegMap,
    pub(super) cache: BTreeMap<NodeId, PhysReg>,
    pub(super) aliases: BTreeMap<NodeId, NodeId>,
    pub(super) const_bools: BTreeMap<NodeId, bool>,
    pub(super) allocs: Vec<PhysReg>,
    pub(super) tracker: Option<ExprUseTracker>,
}

fn propagate_gamma_chain_to_root(
    ctx: &mut LowerCtx,
    ev: &mut EvalEnv<'_>,
    start_depth: usize,
    initial_owner: NodeId,
    initial_tuple: &[Option<PhysReg>],
    mut cur_blk: usize,
) -> Option<(usize, Vec<PhysReg>)> {
    bind_owner_projects(ev.func, initial_owner, initial_tuple, &mut ev.cache);
    let mut prev_owner = initial_owner;
    for &(gamma_id, cont_br) in ev.loc.outer_gamma_chain[..start_depth].iter().rev() {
        let Op::Gamma { branches, .. } = &ev.func.nodes[gamma_id].op else {
            return None;
        };
        let cont_reg_id = *branches.get(cont_br)?;
        let start_pos = pos_after_node(ev.func, cont_reg_id, prev_owner);
        let cont_reg = &ev.func.regions[cont_reg_id];
        let (next_blk, cur_tuple) = if has_cold_ops_after(ev.func, cont_reg_id, start_pos) {
            emit_cold_region_results(ctx, ev, cont_reg_id, start_pos, cur_blk)?
        } else {
            let mut cur_tuple = Vec::with_capacity(cont_reg.results.len());
            for &res_id in &cont_reg.results {
                if ev.func.nodes[res_id].ty.is_mem_token()
                    || const_bool_val(ev.func, res_id, &ev.const_bools, &ev.aliases).is_some()
                    || (matches!(
                        ev.func.nodes[res_id].op,
                        crate::ir::Op::Project { owner, .. } if owner == prev_owner
                    ) && !ev.cache.contains_key(&res_id))
                {
                    cur_tuple.push(None);
                } else {
                    let r = ctx.eval_expr_tracked(
                        ev.func,
                        res_id,
                        cur_blk,
                        ev.map,
                        &mut ev.cache,
                        &ev.aliases,
                        &ev.const_bools,
                        Some(&mut ev.allocs),
                        ev.tracker.as_mut(),
                    )?;
                    cur_tuple.push(Some(r));
                }
            }
            (cur_blk, cur_tuple)
        };
        cur_blk = next_blk;
        bind_owner_projects(ev.func, gamma_id, &cur_tuple, &mut ev.cache);
        bind_owner_const_bools(ev.func, gamma_id, &cont_reg.results, 0, ev);
        prev_owner = gamma_id;
    }

    let root_id = ev.func.root_region;
    let start_pos = pos_after_node(ev.func, root_id, prev_owner);
    propagate_const_bools_in_region(
        ev.func,
        root_id,
        start_pos,
        &mut ev.const_bools,
        &ev.aliases,
    );
    if has_cold_ops_after(ev.func, root_id, start_pos) {
        let (end_blk, root_tuple) = emit_cold_region_results(ctx, ev, root_id, start_pos, cur_blk)?;
        let ret_regs = root_tuple.into_iter().flatten().collect();
        return Some((end_blk, ret_regs));
    }

    let root = &ev.func.regions[root_id];
    let mut ret_regs = Vec::with_capacity(root.results.len());
    for &res_id in &root.results {
        if ev.func.nodes[res_id].ty.is_mem_token() {
            continue;
        }
        let r = ctx.eval_expr_tracked(
            ev.func,
            res_id,
            cur_blk,
            ev.map,
            &mut ev.cache,
            &ev.aliases,
            &ev.const_bools,
            Some(&mut ev.allocs),
            ev.tracker.as_mut(),
        )?;
        ret_regs.push(r);
    }
    Some((cur_blk, ret_regs))
}

pub(super) fn eval_outer_and_root_results(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    blk: usize,
    map: &RegMap,
    slot_regs: &[(usize, PhysReg)],
    aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<(usize, Vec<PhysReg>)> {
    let mut tuple = vec![None; loc.theta_inputs.len()];
    for &(slot, r) in slot_regs {
        if let Some(entry) = tuple.get_mut(slot) {
            *entry = Some(r);
        }
    }
    let mut ev = EvalEnv {
        func,
        loc,
        map,
        cache: BTreeMap::new(),
        aliases: aliases.clone(),
        const_bools: BTreeMap::new(),
        allocs: Vec::new(),
        tracker: None,
    };
    propagate_gamma_chain_to_root(
        ctx,
        &mut ev,
        loc.outer_gamma_chain.len(),
        loc.theta_node,
        &tuple,
        blk,
    )
}

pub(super) fn collect_used_theta_slots(func: &Function, loc: &ThetaLoc) -> Vec<usize> {
    let mut slots = Vec::new();
    for_each_owner_project(func, loc.theta_node, |nid, index| {
        if !func.nodes[nid].ty.is_mem_token() && !slots.contains(&index) {
            slots.push(index);
        }
    });
    slots
}

fn early_exit_needs_iv_with_slots(
    func: &Function,
    loc: &ThetaLoc,
    iv_slot: usize,
    tb_i: NodeId,
    ef: EarlyFlagSpec,
    used_slots: &[usize],
) -> bool {
    if ef.direct_cmp.is_none() || used_slots.contains(&iv_slot) {
        return true;
    }
    let breg = &func.regions[loc.theta_body];
    let Some(&next_i_node) = breg.results.get(iv_slot + 1) else {
        return true;
    };
    used_slots.iter().any(|&s| {
        Some(s) != ef.flag_slot
            && breg
                .results
                .get(s + 1)
                .is_some_and(|&res| dag_refs(func, res, tb_i) || dag_refs(func, res, next_i_node))
    })
}

/// Returns `true` if either `r_i` or `r_lim` is needed by early/clean exit epilogues.
pub(super) fn early_exit_needs_iv(
    func: &Function,
    loc: &ThetaLoc,
    iv_slot: usize,
    tb_i: NodeId,
    ef: EarlyFlagSpec,
) -> bool {
    let used_slots = collect_used_theta_slots(func, loc);
    early_exit_needs_iv_with_slots(func, loc, iv_slot, tb_i, ef, &used_slots)
}

pub(super) fn eval_early_exit_and_root_results(
    ctx: &mut LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    iv_slot: usize,
    tb_i: NodeId,
    ef: EarlyFlagSpec,
    chosen_br: usize,
    r_i: PhysReg,
    r_lim: PhysReg,
    blk: usize,
    map: &RegMap,
    base_aliases: &BTreeMap<NodeId, NodeId>,
) -> Option<(usize, Vec<PhysReg>)> {
    let mut ev = EvalEnv {
        func,
        loc,
        map,
        cache: BTreeMap::new(),
        aliases: base_aliases.clone(),
        const_bools: BTreeMap::new(),
        allocs: Vec::new(),
        tracker: None,
    };
    let breg = &func.regions[loc.theta_body];
    let used_slots = collect_used_theta_slots(func, loc);
    let need_iv = early_exit_needs_iv_with_slots(func, loc, iv_slot, tb_i, ef, &used_slots);
    let unwrap_theta_res =
        |mut res_id: NodeId, cb: &BTreeMap<NodeId, bool>, al: &BTreeMap<NodeId, NodeId>| {
            while let crate::ir::Op::Select { cond, t_val, f_val } = func.nodes[res_id].op
                && let Some(b) = const_bool_val(func, cond, cb, al)
            {
                res_id = if b { t_val } else { f_val };
            }
            res_id
        };

    for (slot, &arg_id) in breg.arguments.iter().enumerate() {
        if slot != iv_slot && !func.nodes[arg_id].ty.is_mem_token() {
            ev.aliases.insert(arg_id, loc.theta_inputs[slot]);
        }
    }

    let next_i_node = breg.results[iv_slot + 1];
    if let Some(cmp_node) = ef.direct_cmp {
        let cont_bool = chosen_br != ef.early_br;
        ev.const_bools.insert(cmp_node, cont_bool);
        if let Op::Cmp(ck @ (CmpKind::Eq | CmpKind::Ne), la, lb) = func.nodes[cmp_node].op {
            let opp_ck = if ck == CmpKind::Eq {
                CmpKind::Ne
            } else {
                CmpKind::Eq
            };
            for &nid in &breg.nodes {
                if let Op::Cmp(nck, ra, rb) = func.nodes[nid].op
                    && nck == opp_ck
                    && ((ra == la && rb == lb) || (ra == lb && rb == la))
                {
                    ev.const_bools.insert(nid, !cont_bool);
                }
            }
        }
        if need_iv {
            let slot_uses = |target: NodeId| {
                used_slots.iter().any(|&slot| {
                    breg.results.get(slot + 1).is_some_and(|&r| {
                        let u = unwrap_theta_res(r, &ev.const_bools, &ev.aliases);
                        const_bool_val(func, u, &ev.const_bools, &ev.aliases).is_none()
                            && dag_refs(func, u, target)
                    })
                })
            };
            if chosen_br == ef.early_br {
                ev.cache.insert(tb_i, r_i);
                if slot_uses(next_i_node) {
                    let r_next_i = ctx.alloc_gpr()?;
                    ev.allocs.push(r_next_i);
                    ctx.alu(
                        blk,
                        SelectedClass::Scalar64,
                        AluKind::Add,
                        r_next_i,
                        r_i,
                        MachineOperand::Imm(1),
                        ElemTy::U64,
                    );
                    ev.cache.insert(next_i_node, r_next_i);
                }
            } else {
                ev.cache.insert(next_i_node, r_lim);
                if slot_uses(tb_i) {
                    let (r_cond, r_sub, r_last_i) =
                        (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
                    ctx.cmp(
                        blk,
                        SelectedClass::Scalar64,
                        CmpKind::Ugt,
                        r_cond,
                        r_lim,
                        MachineOperand::Imm(0),
                        ElemTy::U64,
                        false,
                    );
                    ctx.alu(
                        blk,
                        SelectedClass::Scalar64,
                        AluKind::Sub,
                        r_sub,
                        r_lim,
                        MachineOperand::Imm(1),
                        ElemTy::U64,
                    );
                    ctx.select(blk, r_last_i, r_cond, r_sub, r_lim, ElemTy::U64);
                    ctx.free_gpr(r_cond);
                    ctx.free_gpr(r_sub);
                    ev.allocs.push(r_last_i);
                    ev.cache.insert(tb_i, r_last_i);
                }
            }
        }
    } else {
        let Op::Gamma {
            inputs: g_in,
            branches: g_brs,
            ..
        } = &func.nodes[ef.gamma_node].op
        else {
            return None;
        };
        let chosen_reg_id = *g_brs.get(chosen_br)?;
        let chosen_reg = &func.regions[chosen_reg_id];
        for (i, &inp) in g_in.iter().enumerate() {
            if !func.nodes[inp].ty.is_mem_token() {
                ev.aliases.insert(chosen_reg.arguments[i], inp);
            }
        }

        bind_owner_const_bools(func, ef.gamma_node, &chosen_reg.results, 0, &mut ev);
        let mut needed_gamma_idx = vec![false; chosen_reg.results.len()];
        let mut need_tb_i = false;
        for &slot in &used_slots {
            let res_id =
                unwrap_theta_res(*breg.results.get(slot + 1)?, &ev.const_bools, &ev.aliases);
            if const_bool_val(func, res_id, &ev.const_bools, &ev.aliases).is_some() {
                continue;
            }
            if dag_refs(func, res_id, tb_i) {
                need_tb_i = true;
            }
            for_each_owner_project(func, ef.gamma_node, |proj_id, idx| {
                if idx < needed_gamma_idx.len() && dag_refs(func, res_id, proj_id) {
                    needed_gamma_idx[idx] = true;
                }
            });
        }
        for (idx, &res_id) in chosen_reg.results.iter().enumerate() {
            if needed_gamma_idx[idx] && dag_refs(func, res_id, tb_i) {
                need_tb_i = true;
            }
        }

        if chosen_br == ef.early_br {
            ev.cache.insert(tb_i, r_i);
        } else {
            if let Op::Project { owner, index } = func.nodes[next_i_node].op
                && owner == ef.gamma_node
                && let Some(&iv_res) = chosen_reg.results.get(index)
            {
                ev.cache.insert(iv_res, r_lim);
            }
            ev.cache.insert(next_i_node, r_lim);
            if need_iv && need_tb_i {
                let (r_cond, r_sub, r_last_i) =
                    (ctx.alloc_gpr()?, ctx.alloc_gpr()?, ctx.alloc_gpr()?);
                ctx.cmp(
                    blk,
                    SelectedClass::Scalar64,
                    CmpKind::Ugt,
                    r_cond,
                    r_lim,
                    MachineOperand::Imm(0),
                    ElemTy::U64,
                    false,
                );
                ctx.alu(
                    blk,
                    SelectedClass::Scalar64,
                    AluKind::Sub,
                    r_sub,
                    r_lim,
                    MachineOperand::Imm(1),
                    ElemTy::U64,
                );
                ctx.select(blk, r_last_i, r_cond, r_sub, r_lim, ElemTy::U64);
                ctx.free_gpr(r_cond);
                ctx.free_gpr(r_sub);
                ev.allocs.push(r_last_i);
                ev.cache.insert(tb_i, r_last_i);
            }
        }

        let mut gamma_tuple = Vec::with_capacity(chosen_reg.results.len());
        for (idx, &res_id) in chosen_reg.results.iter().enumerate() {
            if func.nodes[res_id].ty.is_mem_token() || !needed_gamma_idx[idx] {
                gamma_tuple.push(None);
            } else {
                let r = ctx.eval_expr_tracked(
                    func,
                    res_id,
                    blk,
                    map,
                    &mut ev.cache,
                    &ev.aliases,
                    &ev.const_bools,
                    Some(&mut ev.allocs),
                    None,
                )?;
                gamma_tuple.push(Some(r));
            }
        }
        bind_owner_projects(func, ef.gamma_node, &gamma_tuple, &mut ev.cache);
    }

    let mut theta_tuple = vec![None; loc.theta_inputs.len()];
    for slot in used_slots {
        let res_id = unwrap_theta_res(*breg.results.get(slot + 1)?, &ev.const_bools, &ev.aliases);
        if const_bool_val(func, res_id, &ev.const_bools, &ev.aliases).is_some() {
            continue;
        }
        let r = ctx.eval_expr_tracked(
            func,
            res_id,
            blk,
            map,
            &mut ev.cache,
            &ev.aliases,
            &ev.const_bools,
            Some(&mut ev.allocs),
            None,
        )?;
        if let Some(entry) = theta_tuple.get_mut(slot) {
            *entry = Some(r);
        }
    }
    bind_owner_const_bools(func, loc.theta_node, &breg.results, 1, &mut ev);

    let (end_blk, ret_regs) = propagate_gamma_chain_to_root(
        ctx,
        &mut ev,
        loc.outer_gamma_chain.len(),
        loc.theta_node,
        &theta_tuple,
        blk,
    )?;
    for r in ev.allocs {
        ctx.free_gpr(r);
    }
    Some((end_blk, ret_regs))
}

fn collect_scalar_param_nodes(
    func: &Function,
    loc: &ThetaLoc,
    include_guard_fail: bool,
) -> Vec<NodeId> {
    let is_scalar_root_arg = |nid: NodeId| {
        if let Op::RegionArg { region, index } = func.nodes[nid].op
            && region == func.root_region
        {
            let is_buf = func.params.get(index).and_then(|p| p.buf).is_some()
                || func.nodes[nid].ty.is_mem_token();
            return !is_buf;
        }
        false
    };
    let chain_gammas: BTreeSet<NodeId> = loc.outer_gamma_chain.iter().map(|&(g, _)| g).collect();
    let mut stack = Vec::new();
    let mut seen = BTreeSet::new();
    let mut ops = Vec::new();
    let mut out = Vec::new();
    stack.extend(func.regions[func.root_region].results.iter().copied());
    stack.extend(loc.post_exit_gammas.iter().copied());
    for &(gamma_id, cont_br) in &loc.outer_gamma_chain {
        if let Op::Gamma { branches, .. } = &func.nodes[gamma_id].op {
            if include_guard_fail && let Some(&early_reg) = branches.get(1 - cont_br) {
                stack.extend(func.regions[early_reg].results.iter().copied());
            }
            if let Some(&cont_reg) = branches.get(cont_br) {
                stack.extend(func.regions[cont_reg].results.iter().copied());
            }
        }
    }
    while let Some(nid) = stack.pop() {
        if !seen.insert(nid) {
            continue;
        }
        if is_scalar_root_arg(nid) || matches!(func.nodes[nid].op, Op::SliceLen(_)) {
            out.push(nid);
            if is_scalar_root_arg(nid) {
                continue;
            }
        }
        if let Op::Project { owner, .. } = func.nodes[nid].op {
            if owner != loc.theta_node && !chain_gammas.contains(&owner) {
                stack.push(owner);
            }
            continue;
        }
        if let Op::Gamma { branches, .. } = &func.nodes[nid].op
            && !chain_gammas.contains(&nid)
        {
            for &br in branches {
                stack.extend(func.regions[br].results.iter().copied());
            }
        }
        ops.clear();
        func.nodes[nid].op.operands(&mut ops);
        stack.extend(ops.iter().copied());
        if let Op::RegionArg { region, index } = func.nodes[nid].op
            && let crate::ir::RegionKind::GammaBranch { gamma_node, .. } = func.regions[region].kind
            && let Op::Gamma { inputs, .. } = &func.nodes[gamma_node].op
            && let Some(&inp) = inputs.get(index)
        {
            stack.push(inp);
        }
    }
    out
}

pub(super) fn any_exit_or_guard_fail_uses_scalar_param(func: &Function, loc: &ThetaLoc) -> bool {
    !collect_scalar_param_nodes(func, loc, true).is_empty()
}

fn collect_param_gprs(
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
    include_guard_fail: bool,
) -> Vec<PhysReg> {
    let mut keep = Vec::new();
    for nid in collect_scalar_param_nodes(func, loc, include_guard_fail) {
        let reg_opt = match func.nodes[nid].op {
            Op::SliceLen(b) => map.buf_len_regs.get(&b).copied(),
            _ => map.assignments.get(&nid).copied(),
        };
        if let Some(r) = reg_opt
            && !keep.contains(&r)
        {
            keep.push(r);
        }
    }
    keep
}

/// Returns the deduplicated physical GPRs of scalar root parameters reachable
/// from loop-exit blocks or pre-loop guard-fail blocks.
pub(super) fn live_scalar_param_gprs(
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
) -> Vec<PhysReg> {
    collect_param_gprs(func, loc, map, true)
}

/// Returns the deduplicated physical GPRs of scalar root parameters reachable
/// from loop-exit blocks (`root.results`, `post_exit_gammas`, and `cont_reg`).
pub(super) fn exit_scalar_param_gprs(
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
) -> Vec<PhysReg> {
    collect_param_gprs(func, loc, map, false)
}

pub(super) fn finalize_with_guards_opt(
    mut ctx: LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
    profile: ArchProfile,
    class: SelectedClass,
    exit_blk: usize,
    ret_regs: Vec<PhysReg>,
    guard_state: Option<&OuterGuardState>,
    emit_vzeroupper: bool,
) -> Option<LoweredFunction> {
    if emit_vzeroupper {
        ctx.vzeroupper(exit_blk);
    }
    ctx.ret(exit_blk, ret_regs);
    if let Some(gs) = guard_state {
        gs.emit_fail_blocks(&mut ctx, func, loc, map)?;
    }
    Some(super::tail::build_synced_function_pub(
        ctx, func, map, profile, class, true,
    ))
}

pub(super) fn finalize_with_guards(
    ctx: LowerCtx,
    func: &Function,
    loc: &ThetaLoc,
    map: &RegMap,
    profile: ArchProfile,
    class: SelectedClass,
    exit_blk: usize,
    ret_regs: Vec<PhysReg>,
    guard_state: Option<&OuterGuardState>,
) -> Option<LoweredFunction> {
    finalize_with_guards_opt(
        ctx,
        func,
        loc,
        map,
        profile,
        class,
        exit_blk,
        ret_regs,
        guard_state,
        true,
    )
}
