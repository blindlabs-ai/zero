//! Gamma-chain evaluation, early-exit epilogue projection, and scalar-param
//! GPR liveness helpers for `monoid_avx2` guard epilogues.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{AluKind, CmpKind, ElemTy, Function, MachineOperand, NodeId, Op, PhysReg, RegMap};

use crate::monoid::dag_references_node as dag_refs;

use super::super::types::{EarlyFlagSpec, LowerCtx, ThetaLoc};
use super::cold_host::{emit_cold_region_results, has_cold_ops_after, pos_after_node};
use super::epilogue_const::{bind_owner_const_bools, propagate_const_bools_in_region};
use super::expr::{ExprUseTracker, const_bool_val};
use crate::asm::isle::SelectedClass;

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

pub(super) fn propagate_gamma_chain_to_root(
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
