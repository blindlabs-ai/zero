//! Single-pass cost-guided elaboration over immutable [`UnionDag`] e-classes
//! and lexical dominance-scoped [`ScopedMap`] memoization.

use std::collections::BTreeSet;

use crate::ir::{DangerSignal, ElemTy, Function, NodeId, Op, RegionId, RegionKind};
use crate::opt::ir_util::{p_gamma, p_proj, p_theta, try_clone_op_mapped};

use super::scoped_map::{ScopedKey, ScopedMap};
use super::union::{
    BestPlan, EValId, EValKind, RegionDominance, UnionDag, eager_rewrite_union, eval_to_op_id,
    intern_pure_bounded_with_sharing, op_id_to_eval,
};
use super::{
    ElabConfig, ElabReport, canonicalize_pure_op, collect_guard_nodes, cost_model,
    is_anchored_node, is_cheap_remat_op,
};

fn compute_pressure_and_child_uses(func: &Function) -> (Vec<bool>, Vec<bool>) {
    let mut used_in_child = vec![false; func.nodes.len()];
    let mut high_pressure = vec![false; func.regions.len()];
    let mut op_buf = Vec::new();
    let mut live_ids = BTreeSet::new();

    for (rid, reg) in func.regions.iter().enumerate() {
        live_ids.clear();
        for &res_id in &reg.results {
            if let Some(n) = func.nodes.get(res_id) {
                if n.region != rid {
                    used_in_child[res_id] = true;
                }
                if !matches!(n.ty, ElemTy::MemToken | ElemTy::Ptr) {
                    live_ids.insert(res_id);
                }
            }
        }
        for &nid in reg.nodes.iter().rev() {
            live_ids.remove(&nid);
            op_buf.clear();
            func.nodes[nid].op.operands(&mut op_buf);
            for &oid in &op_buf {
                if let Some(n) = func.nodes.get(oid) {
                    if n.region != rid {
                        used_in_child[oid] = true;
                    }
                    if !matches!(n.ty, ElemTy::MemToken | ElemTy::Ptr) {
                        live_ids.insert(oid);
                    }
                }
            }
            if live_ids.len() > 10 {
                high_pressure[rid] = true;
            }
        }
    }
    (high_pressure, used_in_child)
}

/// Elaborates `func` in one linear `Union` + `ScopedMap` cost-guided pass.
pub fn elaborate_function(func: &Function) -> Result<ElabReport, DangerSignal> {
    elaborate_function_with_config(func, ElabConfig::default())
}

/// Elaborates `func` under explicit [`ElabConfig`] settings.
pub fn elaborate_function_with_config(
    func: &Function,
    cfg: ElabConfig,
) -> Result<ElabReport, DangerSignal> {
    func.validate()?;
    let orig_cost = cost_model(func);
    let dom = RegionDominance::from_function(func)?;
    let guard_nodes = collect_guard_nodes(func)?;
    let (high_pressure, used_in_child) = compute_pressure_and_child_uses(func);

    let mut dag = UnionDag::new();
    let mut lift_map: ScopedMap<EValId> = ScopedMap::new();
    let mut node_to_eval = vec![None; func.nodes.len()];
    let mut anchored_flags = vec![false; func.nodes.len()];
    let mut invariant_args = vec![false; func.nodes.len()];

    {
        let mut lctx = LiftCtx {
            func,
            dom: &dom,
            cfg,
            guard_nodes: &guard_nodes,
            high_pressure: &high_pressure,
            used_in_child: &used_in_child,
            dag: &mut dag,
            lift_map: &mut lift_map,
            node_to_eval: &mut node_to_eval,
            anchored_flags: &mut anchored_flags,
            invariant_args: &mut invariant_args,
        };
        lift_region(&mut lctx, func.root_region)?;
    }

    let plan = dag.extract_best(&dom)?;
    let hoist_before =
        compute_hoist_schedule(func, &dom, &dag, &plan, &node_to_eval, &anchored_flags)?;

    let mut out = Function::new(func.name.clone());
    out.params = func.params.clone();
    out.bufs = func.bufs.clone();
    out.return_tys = func.return_tys.clone();

    let mut elab_map: ScopedMap<NodeId> = ScopedMap::new();
    let mut old_to_out = vec![None; func.nodes.len()];
    let mut eval_to_out = vec![None; dag.len()];
    let mut hoisted_counted = vec![false; dag.len()];

    let mut ectx = EmitCtx {
        old_func: func,
        dom: &dom,
        dag: &dag,
        plan: &plan,
        guard_nodes: &guard_nodes,
        high_pressure: &high_pressure,
        used_in_child: &used_in_child,
        node_to_eval: &node_to_eval,
        anchored_flags: &anchored_flags,
        invariant_args: &invariant_args,
        hoist_before: &hoist_before,
        out: &mut out,
        elab_map: &mut elab_map,
        old_to_out: &mut old_to_out,
        eval_to_out: &mut eval_to_out,
        hoisted_counted: &mut hoisted_counted,
        pending_guards: Vec::new(),
        pure_hoisted_count: 0,
        guarded_hoisted_count: 0,
        cse_hits: 0,
    };

    let root_out = ectx.out.root_region;
    let root_res = emit_region(&mut ectx, func.root_region, root_out)?;
    ectx.out.set_results(root_out, root_res);

    for (new_rid, new_op, new_guard) in std::mem::take(&mut ectx.pending_guards) {
        if !ectx.out.guard_dominates(new_rid, new_guard, new_op) {
            return Err(DangerSignal::HoistedPastGuard {
                node: new_op,
                guard: new_guard,
                region: new_rid,
            });
        }
        ectx.out.bind_proof_guard(new_rid, new_op, new_guard);
    }

    let (pure_hoisted_count, guarded_hoisted_count, cse_hits) = (
        ectx.pure_hoisted_count,
        ectx.guarded_hoisted_count,
        ectx.cse_hits,
    );
    if guarded_hoisted_count != 0 {
        return Err(DangerSignal::HoistedPastGuard {
            node: 0,
            guard: 0,
            region: func.root_region,
        });
    }

    out.validate()?;
    let elab_cost = cost_model(&out);
    let dce_eliminated = func
        .nodes
        .iter()
        .enumerate()
        .filter(|&(nid, n)| {
            !anchored_flags[nid]
                && !matches!(n.op, Op::RegionArg { .. })
                && old_to_out[nid].is_none()
        })
        .count();

    Ok(ElabReport {
        func: out,
        orig_cost,
        elab_cost,
        pure_hoisted_count,
        guarded_hoisted_count,
        cse_hits,
        unions_created: dag.union_count(),
        dce_eliminated,
    })
}

struct LiftCtx<'a> {
    func: &'a Function,
    dom: &'a RegionDominance,
    cfg: ElabConfig,
    guard_nodes: &'a BTreeSet<NodeId>,
    high_pressure: &'a [bool],
    used_in_child: &'a [bool],
    dag: &'a mut UnionDag,
    lift_map: &'a mut ScopedMap<EValId>,
    node_to_eval: &'a mut [Option<EValId>],
    anchored_flags: &'a mut [bool],
    invariant_args: &'a mut [bool],
}

fn lift_region(ctx: &mut LiftCtx<'_>, rid: RegionId) -> Result<(), DangerSignal> {
    let is_root = rid == ctx.func.root_region;
    if !is_root {
        ctx.lift_map.push_scope();
    }

    let reg = &ctx.func.regions[rid];
    for &arg_id in &reg.arguments {
        let node = &ctx.func.nodes[arg_id];
        let mut aliased = None;
        if ctx.cfg.enable_hoisting
            && let RegionKind::ThetaBody { theta_node } = reg.kind
            && let Op::Theta { inputs, .. } = &ctx.func.nodes[theta_node].op
            && let Op::RegionArg { index, .. } = node.op
            && reg.results.get(1 + index) == Some(&arg_id)
            && !matches!(node.ty, ElemTy::MemToken | ElemTy::Ptr)
            && !ctx.guard_nodes.contains(&arg_id)
            && let Some(&in_nid) = inputs.get(index)
            && let Some(in_ev) = ctx.node_to_eval[in_nid]
            && ctx
                .dom
                .dominates(ctx.dag.get(in_ev).map_or(rid, EValKind::avail_region), rid)
        {
            aliased = Some(in_ev);
        }
        if let Some(ev) = aliased {
            ctx.invariant_args[arg_id] = true;
            ctx.node_to_eval[arg_id] = Some(ev);
        } else {
            ctx.anchored_flags[arg_id] = true;
            ctx.node_to_eval[arg_id] = Some(ctx.dag.add_root(arg_id, node.ty, rid));
        }
    }

    let barrier = ctx.dom.gamma_barrier[rid];
    let mut op_buf = Vec::new();
    for &nid in &reg.nodes {
        let node = &ctx.func.nodes[nid];
        match &node.op {
            Op::Gamma { branches, .. } => {
                for &br in branches {
                    lift_region(ctx, br)?;
                }
                ctx.anchored_flags[nid] = true;
                ctx.node_to_eval[nid] = Some(ctx.dag.add_root(nid, node.ty, rid));
            }
            Op::Theta { body, .. } => {
                lift_region(ctx, *body)?;
                ctx.anchored_flags[nid] = true;
                ctx.node_to_eval[nid] = Some(ctx.dag.add_root(nid, node.ty, rid));
            }
            _ => {
                op_buf.clear();
                node.op.operands(&mut op_buf);
                let has_mem_ptr = op_buf
                    .iter()
                    .any(|&oid| matches!(ctx.func.nodes[oid].ty, ElemTy::MemToken | ElemTy::Ptr));
                if is_anchored_node(node, has_mem_ptr, ctx.guard_nodes.contains(&nid)) {
                    ctx.anchored_flags[nid] = true;
                    ctx.node_to_eval[nid] = Some(ctx.dag.add_root(nid, node.ty, rid));
                    continue;
                }

                let mut avail = if ctx.cfg.enable_hoisting {
                    barrier
                } else {
                    rid
                };
                for &oid in &op_buf {
                    let arg_ev =
                        ctx.node_to_eval[oid].ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("aegraph_elab missing operand eval for node {oid}"),
                        })?;
                    let arg_avail = ctx
                        .dag
                        .get(arg_ev)
                        .ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("aegraph_elab invalid eval {arg_ev}"),
                        })?
                        .avail_region();
                    avail = ctx.dom.deepest(avail, arg_avail);
                }

                let is_cheap = matches!(
                    node.op,
                    Op::ConstInt(_) | Op::ConstF32(_) | Op::BufPtr(_) | Op::SliceLen(_)
                );
                let local_only_cheap = is_cheap
                    && !ctx.used_in_child[nid]
                    && ctx.dom.region_weight(avail) == ctx.dom.region_weight(rid)
                    && (matches!(reg.kind, RegionKind::GammaBranch { .. })
                        || ctx.high_pressure[rid]);
                if local_only_cheap {
                    avail = rid;
                }
                let share_in_scoped_map = !(ctx.high_pressure[rid]
                    && is_cheap
                    && !ctx.used_in_child[nid]
                    && avail == rid);

                let mapped_op = try_clone_op_mapped(&node.op, |oid| {
                    ctx.node_to_eval[oid].map(eval_to_op_id).ok_or_else(|| {
                        DangerSignal::MalformedBinary {
                            detail: format!("aegraph_elab missing mapped operand {oid}"),
                        }
                    })
                })?;

                let base_ev = intern_pure_bounded_with_sharing(
                    ctx.dag,
                    ctx.lift_map,
                    ctx.dom,
                    node.ty,
                    mapped_op,
                    avail,
                    barrier,
                    Some(nid),
                    share_in_scoped_map,
                );
                let final_ev = if ctx.cfg.enable_algebraic_unions {
                    eager_rewrite_union(
                        ctx.dag,
                        ctx.lift_map,
                        ctx.dom,
                        base_ev,
                        barrier,
                        ctx.cfg.max_rewrite_depth,
                        0,
                    )?
                } else {
                    base_ev
                };
                ctx.node_to_eval[nid] = Some(final_ev);
            }
        }
    }

    if !is_root {
        ctx.lift_map.pop_scope();
    }
    Ok(())
}

fn register_hoist_use(
    dom: &RegionDominance,
    dag: &UnionDag,
    hoist_before: &mut [Vec<EValId>],
    chosen: EValId,
    use_rid: RegionId,
) -> Result<(), DangerSignal> {
    let Some(EValKind::Pure { avail_region, .. }) = dag.get(chosen) else {
        return Ok(());
    };
    if *avail_region == use_rid {
        return Ok(());
    }
    if !dom.dominates(*avail_region, use_rid) {
        return Err(DangerSignal::HoistedPastGuard {
            node: chosen as NodeId,
            guard: chosen as NodeId,
            region: use_rid,
        });
    }
    if let Some(owner_nid) = dom.child_owner_in(*avail_region, use_rid) {
        hoist_before[owner_nid].push(chosen);
    }
    Ok(())
}

fn compute_hoist_schedule(
    func: &Function,
    dom: &RegionDominance,
    dag: &UnionDag,
    plan: &BestPlan,
    node_to_eval: &[Option<EValId>],
    anchored_flags: &[bool],
) -> Result<Vec<Vec<EValId>>, DangerSignal> {
    let mut needed = vec![false; dag.len()];
    let mut hoist_before = vec![Vec::new(); func.nodes.len()];
    let mut op_buf = Vec::new();

    for (rid, reg) in func.regions.iter().enumerate() {
        for &res_nid in &reg.results {
            if let Some(ev) = node_to_eval[res_nid] {
                let chosen = plan.best_choice[ev as usize];
                needed[chosen as usize] = true;
                register_hoist_use(dom, dag, &mut hoist_before, chosen, rid)?;
            }
        }
        for &nid in &reg.nodes {
            if !anchored_flags[nid] {
                continue;
            }
            op_buf.clear();
            func.nodes[nid].op.operands(&mut op_buf);
            for &oid in &op_buf {
                if let Some(ev) = node_to_eval[oid] {
                    let chosen = plan.best_choice[ev as usize];
                    needed[chosen as usize] = true;
                    register_hoist_use(dom, dag, &mut hoist_before, chosen, rid)?;
                }
            }
        }
    }

    for idx in (0..dag.len()).rev() {
        if !needed[idx] {
            continue;
        }
        let Some(EValKind::Pure {
            op, avail_region, ..
        }) = dag.get(idx as EValId)
        else {
            continue;
        };
        op_buf.clear();
        op.operands(&mut op_buf);
        for &arg_raw in &op_buf {
            let arg_chosen = plan.best_choice[op_id_to_eval(arg_raw) as usize];
            needed[arg_chosen as usize] = true;
            register_hoist_use(dom, dag, &mut hoist_before, arg_chosen, *avail_region)?;
        }
    }

    for list in &mut hoist_before {
        list.sort_unstable();
        list.dedup();
    }
    Ok(hoist_before)
}

struct EmitCtx<'a> {
    old_func: &'a Function,
    dom: &'a RegionDominance,
    dag: &'a UnionDag,
    plan: &'a BestPlan,
    guard_nodes: &'a BTreeSet<NodeId>,
    high_pressure: &'a [bool],
    used_in_child: &'a [bool],
    node_to_eval: &'a [Option<EValId>],
    anchored_flags: &'a [bool],
    invariant_args: &'a [bool],
    hoist_before: &'a [Vec<EValId>],
    out: &'a mut Function,
    elab_map: &'a mut ScopedMap<NodeId>,
    old_to_out: &'a mut [Option<NodeId>],
    eval_to_out: &'a mut [Option<NodeId>],
    hoisted_counted: &'a mut [bool],
    pending_guards: Vec<(RegionId, NodeId, NodeId)>,
    pure_hoisted_count: usize,
    guarded_hoisted_count: usize,
    cse_hits: usize,
}

fn emit_region(
    ctx: &mut EmitCtx<'_>,
    old_rid: RegionId,
    new_rid: RegionId,
) -> Result<Vec<NodeId>, DangerSignal> {
    let is_root = old_rid == ctx.old_func.root_region;
    if !is_root {
        ctx.elab_map.push_scope();
    }

    let old_reg = &ctx.old_func.regions[old_rid];
    for &old_arg in &old_reg.arguments {
        let an = &ctx.old_func.nodes[old_arg];
        let new_arg = ctx.out.add_region_arg(new_rid, an.ty, an.domain_hint);
        ctx.old_to_out[old_arg] = Some(new_arg);
        if !ctx.invariant_args[old_arg]
            && let Some(ev) = ctx.node_to_eval[old_arg]
        {
            ctx.eval_to_out[ev as usize] = Some(new_arg);
        }
    }

    let mut op_buf = Vec::new();
    for &old_nid in &old_reg.nodes {
        let old_node = &ctx.old_func.nodes[old_nid];
        if !ctx.anchored_flags[old_nid] {
            continue;
        }
        if matches!(old_node.op, Op::Gamma { .. } | Op::Theta { .. }) {
            for &hoist_ev in &ctx.hoist_before[old_nid] {
                let _ = emit_eval(ctx, hoist_ev, old_rid, new_rid)?;
            }
        }

        let new_nid = match &old_node.op {
            Op::Gamma {
                pred,
                inputs,
                branches,
                output_tys,
            } => {
                let new_pred = emit_operand_node(ctx, *pred, old_rid, new_rid)?;
                let mut new_inputs = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    new_inputs.push(emit_operand_node(ctx, in_id, old_rid, new_rid)?);
                }
                let mut new_branches = Vec::with_capacity(branches.len());
                for (b_idx, &br_id) in branches.iter().enumerate() {
                    let kind = RegionKind::GammaBranch {
                        gamma_node: 0,
                        branch_idx: b_idx,
                    };
                    let new_br = ctx.out.new_region(new_rid, kind);
                    let res = emit_region(ctx, br_id, new_br)?;
                    ctx.out.set_results(new_br, res);
                    new_branches.push(new_br);
                }
                p_gamma(
                    ctx.out,
                    new_rid,
                    new_pred,
                    new_inputs,
                    new_branches,
                    output_tys.clone(),
                )
            }
            Op::Theta {
                inputs,
                body,
                output_tys,
            } => {
                let mut new_inputs = Vec::with_capacity(inputs.len());
                for &in_id in inputs {
                    new_inputs.push(emit_operand_node(ctx, in_id, old_rid, new_rid)?);
                }
                let new_body = ctx
                    .out
                    .new_region(new_rid, RegionKind::ThetaBody { theta_node: 0 });
                let res = emit_region(ctx, *body, new_body)?;
                ctx.out.set_results(new_body, res);
                p_theta(ctx.out, new_rid, new_inputs, new_body, output_tys.clone())
            }
            Op::Project { owner, index } => {
                let new_owner =
                    ctx.old_to_out[*owner].ok_or_else(|| DangerSignal::MalformedBinary {
                        detail: format!("aegraph_elab missing owner {owner} for Project {old_nid}"),
                    })?;
                p_proj(ctx.out, new_rid, old_node.ty, new_owner, *index)
            }
            _ => {
                op_buf.clear();
                old_node.op.operands(&mut op_buf);
                let mut mapped_ids = Vec::with_capacity(op_buf.len());
                for &oid in &op_buf {
                    mapped_ids.push((oid, emit_operand_node(ctx, oid, old_rid, new_rid)?));
                }
                let final_op = try_clone_op_mapped(&old_node.op, |oid| {
                    mapped_ids
                        .iter()
                        .find(|&&(k, _)| k == oid)
                        .map(|&(_, v)| v)
                        .ok_or_else(|| DangerSignal::MalformedBinary {
                            detail: format!("aegraph_elab missing mapped anchored arg {oid}"),
                        })
                })?;
                ctx.out
                    .push_node_checked(new_rid, old_node.ty, final_op, old_node.checked_overflow)
            }
        };

        ctx.old_to_out[old_nid] = Some(new_nid);
        if let Some(ev) = ctx.node_to_eval[old_nid] {
            ctx.eval_to_out[ev as usize] = Some(new_nid);
        }
    }

    let mut out_results = Vec::with_capacity(old_reg.results.len());
    for (res_idx, &res_nid) in old_reg.results.iter().enumerate() {
        let out_res = if res_idx > 0
            && matches!(old_reg.kind, RegionKind::ThetaBody { .. })
            && ctx.invariant_args[res_nid]
        {
            ctx.old_to_out[res_nid].ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("aegraph_elab missing invariant theta arg {res_nid}"),
            })?
        } else {
            emit_operand_node(ctx, res_nid, old_rid, new_rid)?
        };
        out_results.push(out_res);
    }

    for (&old_op, &old_guard) in &old_reg.proof_guards {
        let err = || DangerSignal::HoistedPastGuard {
            node: old_op,
            guard: old_guard,
            region: old_rid,
        };
        let new_op = ctx.old_to_out[old_op].ok_or_else(err)?;
        let new_guard = ctx.old_to_out[old_guard].ok_or_else(err)?;
        ctx.pending_guards.push((new_rid, new_op, new_guard));
    }

    if !is_root {
        ctx.elab_map.pop_scope();
    }
    Ok(out_results)
}

fn emit_operand_node(
    ctx: &mut EmitCtx<'_>,
    old_nid: NodeId,
    cur_old_rid: RegionId,
    cur_new_rid: RegionId,
) -> Result<NodeId, DangerSignal> {
    let ev = ctx.node_to_eval[old_nid].ok_or_else(|| DangerSignal::MalformedBinary {
        detail: format!("aegraph_elab missing eval for operand {old_nid}"),
    })?;
    let demand_pull = ctx.high_pressure[cur_old_rid]
        && !ctx.used_in_child[old_nid]
        && !ctx.guard_nodes.contains(&old_nid)
        && !ctx.anchored_flags[old_nid]
        && is_cheap_remat_op(&ctx.old_func.nodes[old_nid].op, |oid| {
            matches!(ctx.old_func.nodes[oid].op, Op::ConstInt(_))
        })
        && ctx
            .dag
            .get(ctx.plan.best_choice[ev as usize])
            .is_some_and(|k| {
                k.avail_region() == cur_old_rid && !matches!(k, EValKind::Root { .. })
            });
    if !demand_pull && let Some(out_id) = ctx.old_to_out[old_nid] {
        return Ok(out_id);
    }
    let out_id = emit_eval(ctx, ev, cur_old_rid, cur_new_rid)?;
    ctx.old_to_out[old_nid] = Some(out_id);
    Ok(out_id)
}

fn emit_eval(
    ctx: &mut EmitCtx<'_>,
    ev_id: EValId,
    cur_old_rid: RegionId,
    cur_new_rid: RegionId,
) -> Result<NodeId, DangerSignal> {
    let chosen = ctx.plan.best_choice[ev_id as usize];
    if let Some(existing) = ctx.eval_to_out[chosen as usize] {
        return Ok(existing);
    }
    let Some(kind) = ctx.dag.get(chosen).cloned() else {
        return Err(DangerSignal::MalformedBinary {
            detail: format!("aegraph_elab invalid chosen eval {chosen}"),
        });
    };
    match kind {
        EValKind::Root { orig, .. } => {
            let out_id = ctx.old_to_out[orig].ok_or_else(|| DangerSignal::MalformedBinary {
                detail: format!("aegraph_elab unemitted root {orig}"),
            })?;
            ctx.eval_to_out[chosen as usize] = Some(out_id);
            Ok(out_id)
        }
        EValKind::Pure {
            op,
            ty,
            avail_region,
            orig,
        } => {
            if !ctx.dom.dominates(avail_region, cur_old_rid) || avail_region != cur_old_rid {
                return Err(DangerSignal::HoistedPastGuard {
                    node: orig.unwrap_or(0),
                    guard: orig.unwrap_or(0),
                    region: avail_region,
                });
            }

            let mut op_buf = Vec::new();
            op.operands(&mut op_buf);
            let mut mapped_args = Vec::with_capacity(op_buf.len());
            for &raw_arg in &op_buf {
                let out_arg = emit_eval(ctx, op_id_to_eval(raw_arg), cur_old_rid, cur_new_rid)?;
                mapped_args.push((raw_arg, out_arg));
            }
            let mapped_op = try_clone_op_mapped(&op, |raw| {
                mapped_args
                    .iter()
                    .find(|&&(k, _)| k == raw)
                    .map(|&(_, v)| v)
                    .ok_or_else(|| DangerSignal::MalformedBinary {
                        detail: format!("aegraph_elab missing pure arg {raw}"),
                    })
            })?;
            let canon_op = canonicalize_pure_op(&mapped_op);
            let demand_pull_local = ctx.high_pressure[cur_old_rid]
                && avail_region == cur_old_rid
                && orig.is_some_and(|n| !ctx.used_in_child[n] && !ctx.guard_nodes.contains(&n))
                && matches!(
                    mapped_op,
                    Op::ConstInt(_) | Op::ConstF32(_) | Op::BufPtr(_) | Op::SliceLen(_)
                );
            if !demand_pull_local
                && let Some((_, &hit_nid)) =
                    ctx.elab_map
                        .get_dominating(ty, &canon_op, cur_old_rid, &ctx.dom.parent)
            {
                ctx.cse_hits += 1;
                ctx.eval_to_out[chosen as usize] = Some(hit_nid);
                return Ok(hit_nid);
            }

            let new_nid = ctx.out.push_node(cur_new_rid, ty, mapped_op);
            let cur_depth = usize::try_from(ctx.dom.depth[cur_old_rid]).unwrap_or(0);
            let _ = ctx.elab_map.insert_at_depth_if(
                cur_depth,
                ScopedKey::new(ty, canon_op, cur_old_rid),
                new_nid,
                !demand_pull_local,
            );
            ctx.eval_to_out[chosen as usize] = Some(new_nid);

            if let Some(src_nid) = orig {
                let orig_rid = ctx.old_func.nodes[src_nid].region;
                if ctx.dom.depth[cur_old_rid] < ctx.dom.depth[orig_rid] {
                    let barrier = ctx.dom.gamma_barrier[orig_rid];
                    if ctx.anchored_flags[src_nid] || !ctx.dom.dominates(barrier, cur_old_rid) {
                        ctx.guarded_hoisted_count += 1;
                        return Err(DangerSignal::HoistedPastGuard {
                            node: src_nid,
                            guard: src_nid,
                            region: cur_old_rid,
                        });
                    }
                    if !ctx.hoisted_counted[chosen as usize] {
                        ctx.hoisted_counted[chosen as usize] = true;
                        ctx.pure_hoisted_count += 1;
                    }
                }
            }
            Ok(new_nid)
        }
        EValKind::Union { .. } => Err(DangerSignal::MalformedBinary {
            detail: format!("aegraph_elab best_choice resolved to Union {chosen}"),
        }),
    }
}
