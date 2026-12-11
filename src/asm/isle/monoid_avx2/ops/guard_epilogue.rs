//! Multi-Gamma guard lowering, fail-block emission, and finalization for
//! `monoid_avx2`.

use std::collections::BTreeMap;

use crate::ir::{ArchProfile, CmpKind, Function, NodeId, Op, PhysReg, RegMap};

use crate::monoid::{const_i64, is_pure_passthrough, unwrap_idx_and_cast};

use super::super::types::{LowerCtx, ThetaLoc};
use super::cold_host::{
    emit_cold_region_results, has_cold_ops_after, has_cold_ops_in_range, region_has_host_effect,
};
use super::epilogue_const::{bind_owner_const_bools, build_fail_use_tracker};
use super::expr::canon_expr_node;
use super::guard_epilogue_aux::propagate_gamma_chain_to_root;
pub(super) use super::guard_epilogue_aux::{
    EvalEnv, any_exit_or_guard_fail_uses_scalar_param, bind_owner_projects,
    collect_used_theta_slots, early_exit_needs_iv, eval_early_exit_and_root_results,
    eval_outer_and_root_results, exit_scalar_param_gprs, for_each_owner_project,
    live_scalar_param_gprs,
};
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
