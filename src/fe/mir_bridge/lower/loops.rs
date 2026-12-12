//! Natural-loop lowering and pure-condition normalization for MIR lowering.

use super::FnEmit;
use std::collections::BTreeSet;

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::cfg::{
    NaturalLoop, collect_assigned_locals_in_subcfg, collect_read_locals_in_subcfg,
    collect_upward_exposed_reads,
};
use super::super::{
    MirBinOp, MirBlock, MirFn, MirOperand, MirPlace, MirProj, MirRvalue, MirStmt, MirTerm, MirTy,
};
use super::eval::{apply_stmt, emit_mir_assert, eval_operand_node};
use super::place_call::lower_call;
use super::place_host::{emit_host_effect_drop, is_elidable_non_drop, opaque_top_val_for_ty};
use super::shape::{default_val_for_ty, unify_state_outputs};
use super::{LowerState, MirCtx, MirVal, SegmentExit, lower_cfg_segment};
use crate::fe::FrontendError;

pub(super) fn lower_natural_loop(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    parent_region: RegionId,
    lp: &NaturalLoop,
    state: &mut LowerState,
) -> Result<Option<usize>, FrontendError> {
    let exit_bb = lp.exits.first().copied();
    let header_res = lower_loop_header_step(ctx, mir_fn, parent_region, lp, state);
    let (body_entry_bb, header_cond, cond_is_true_arm, has_header_switch, header_exit_bb) =
        match header_res {
            Ok(v) => (v.0, v.1, v.2, true, Some(v.3)),
            Err(_) if ctx.permissive => {
                let always = ctx
                    .func
                    .push_node(parent_region, ElemTy::Bool, Op::ConstInt(1));
                (lp.header, always, true, false, None)
            }
            Err(e) => return Err(e),
        };

    let merge_bb = find_loop_merge_bb(ctx, lp);
    let multi_exit_guard =
        lp.exits.len() > 1 && header_exit_bb.is_some() && header_exit_bb != merge_bb;
    let collapse_to_merge = lp.exits.len() > 1
        && (multi_exit_guard || (header_exit_bb.is_some() && header_exit_bb == merge_bb));
    if collapse_to_merge {
        let empty = BTreeSet::new();
        let mut reads_after = if let Some(m) = merge_bb {
            collect_upward_exposed_reads(mir_fn, m, &empty)
        } else {
            BTreeSet::new()
        };
        if multi_exit_guard && let Some(heb) = header_exit_bb {
            reads_after.extend(collect_upward_exposed_reads(mir_fn, heb, &empty));
        }
        let merge_stop: BTreeSet<usize> = merge_bb.into_iter().collect();
        let assigned = collect_assigned_locals_in_subcfg(mir_fn, lp.header, &merge_stop);
        if !mir_fn.locals.is_empty()
            && !matches!(mir_fn.locals[0].ty, MirTy::Unit)
            && assigned.contains(&0)
        {
            reads_after.insert(0);
        }
        for idx in assigned {
            if reads_after.contains(&idx) && state.locals.get(idx).is_some_and(Option::is_none) {
                let ty = mir_fn.locals.get(idx).map(|d| &d.ty);
                let init = match default_val_for_ty(ctx.func, parent_region, ty) {
                    Ok(v) => v,
                    Err(_) if ctx.permissive => {
                        opaque_top_val_for_ty(ctx, parent_region, ty, state)
                    }
                    Err(e) => return Err(e),
                };
                state.locals[idx] = Some(init);
            }
        }
    }

    let pred = if cond_is_true_arm {
        header_cond
    } else {
        let z = ctx
            .func
            .push_node(parent_region, ElemTy::Bool, Op::ConstInt(0));
        ctx.cmp(parent_region, CmpKind::Eq, header_cond, z)
    };

    let mut loop_locals = Vec::new();
    for idx in 0..mir_fn.locals.len() {
        if state.locals[idx]
            .as_ref()
            .is_some_and(MirVal::is_region_state_val)
        {
            loop_locals.push(idx);
        }
    }
    let (in_nodes_tys, shape) = state.snapshot_slots(&loop_locals);
    let inputs: Vec<NodeId> = in_nodes_tys.iter().map(|&(id, _)| id).collect();
    let output_tys: Vec<ElemTy> = in_nodes_tys.iter().map(|&(_, ty)| ty).collect();
    let mut theta_inputs_tys = output_tys.clone();
    if multi_exit_guard {
        theta_inputs_tys.push(ElemTy::Bool);
    }

    let br_skip = ctx.func.new_region(
        parent_region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br_run = ctx.func.new_region(
        parent_region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );

    let mut skip_args = Vec::with_capacity(output_tys.len());
    let mut run_args = Vec::with_capacity(output_tys.len());
    for &ty in &output_tys {
        skip_args.push(ctx.func.add_region_arg(br_skip, ty, None));
        run_args.push(ctx.func.add_region_arg(br_run, ty, None));
    }
    if multi_exit_guard {
        let norm_skip = ctx.ci(br_skip, ElemTy::Bool, 1);
        skip_args.push(norm_skip);
    }
    ctx.func.set_results(br_skip, skip_args);

    let mut run_state = state.clone();
    run_state.apply_region_args(&shape, &run_args);
    ctx.pending_region_inputs.insert(br_run, inputs.clone());

    let theta_body = ctx
        .func
        .new_region(br_run, crate::ir::RegionKind::ThetaBody { theta_node: 0 });
    let mut theta_args = Vec::with_capacity(output_tys.len());
    for &ty in &output_tys {
        theta_args.push(ctx.func.add_region_arg(theta_body, ty, None));
    }
    if multi_exit_guard {
        let _ = ctx.func.add_region_arg(theta_body, ElemTy::Bool, None);
    }
    let mut t_state = run_state.clone();
    t_state.apply_region_args(&shape, &theta_args);
    ctx.pending_region_inputs
        .insert(theta_body, run_args.clone());
    if crate::fe::is_guard_candidate(ctx.func, pred) {
        t_state.branch_guard = Some(pred);
    }

    let mut stop_bbs = BTreeSet::new();
    stop_bbs.insert(lp.header);
    if collapse_to_merge {
        if let Some(m) = merge_bb {
            stop_bbs.insert(m);
        }
    } else {
        for &ex in &lp.exits {
            stop_bbs.insert(ex);
        }
    }

    let saved_merges = std::mem::take(&mut ctx.tracked_merges);
    let seg_exit_res = lower_cfg_segment(
        ctx,
        mir_fn,
        theta_body,
        body_entry_bb,
        &stop_bbs,
        Some(lp.header),
        &mut t_state,
    );
    ctx.tracked_merges = saved_merges;
    let seg_exit = seg_exit_res?;

    let (continue_pred, normal_exit_node) = match seg_exit {
        SegmentExit::StopReached(s) if s == lp.header => {
            t_state.commit_pending_iter_steps();
            let norm = ctx
                .func
                .push_node(theta_body, ElemTy::Bool, Op::ConstInt(1));
            let cont = if has_header_switch {
                if let Ok((_, next_cond, next_true_arm, _)) =
                    lower_loop_header_step(ctx, mir_fn, theta_body, lp, &mut t_state)
                {
                    if next_true_arm {
                        next_cond
                    } else {
                        let z = ctx
                            .func
                            .push_node(theta_body, ElemTy::Bool, Op::ConstInt(0));
                        ctx.cmp(theta_body, CmpKind::Eq, next_cond, z)
                    }
                } else {
                    ctx.func
                        .push_node(theta_body, ElemTy::Bool, Op::ConstInt(0))
                }
            } else {
                ctx.func
                    .push_node(theta_body, ElemTy::Bool, Op::ConstInt(0))
            };
            (cont, norm)
        }
        SegmentExit::LoopBranch { stayed } => {
            t_state.commit_pending_iter_steps();
            let cont = if has_header_switch {
                if let Ok((_, next_cond, next_true_arm, _)) =
                    lower_loop_header_step(ctx, mir_fn, theta_body, lp, &mut t_state)
                {
                    let next_bool = if next_true_arm {
                        next_cond
                    } else {
                        let z = ctx
                            .func
                            .push_node(theta_body, ElemTy::Bool, Op::ConstInt(0));
                        ctx.cmp(theta_body, CmpKind::Eq, next_cond, z)
                    };
                    ctx.func
                        .push_node(theta_body, ElemTy::Bool, Op::BitAnd(stayed, next_bool))
                } else {
                    stayed
                }
            } else {
                stayed
            };
            (cont, stayed)
        }
        _ => {
            let f = ctx
                .func
                .push_node(theta_body, ElemTy::Bool, Op::ConstInt(0));
            (f, f)
        }
    };

    unify_state_outputs(ctx, mir_fn, theta_body, &shape, &mut t_state)?;
    let mut raw_results = t_state.collect_outputs(&shape);
    let empty_reads = BTreeSet::new();
    let mut reads_after = BTreeSet::new();
    for &ex in &lp.exits {
        reads_after.extend(collect_upward_exposed_reads(mir_fn, ex, &empty_reads));
    }
    let mut slot_dead_after = Vec::with_capacity(raw_results.len());
    let mut slot_tmp = Vec::new();
    for (local_idx, val) in &shape {
        slot_tmp.clear();
        val.collect_nodes(&mut slot_tmp);
        let dead = !reads_after.contains(local_idx);
        slot_dead_after.resize(slot_dead_after.len() + slot_tmp.len(), dead);
    }
    slot_dead_after.push(false);
    let continue_pred = simplify_lockstep_zip_pred(
        ctx.func,
        theta_body,
        &inputs,
        &mut raw_results,
        &slot_dead_after,
        continue_pred,
    );
    let mut theta_results = vec![continue_pred];
    theta_results.extend(raw_results);
    if multi_exit_guard {
        theta_results.push(normal_exit_node);
    }
    ctx.func.set_results(theta_body, theta_results);

    let mut theta_inputs = run_args;
    if multi_exit_guard {
        theta_inputs.push(ctx.ci(br_run, ElemTy::Bool, 1));
    }
    let theta = ctx.op(
        br_run,
        theta_inputs_tys
            .first()
            .copied()
            .unwrap_or(ElemTy::MemToken),
        Op::Theta {
            inputs: theta_inputs,
            body: theta_body,
            output_tys: theta_inputs_tys.clone(),
        },
    );
    let mut run_outs = Vec::with_capacity(theta_inputs_tys.len());
    for (i, &ty) in theta_inputs_tys.iter().enumerate() {
        run_outs.push(ctx.op(
            br_run,
            ty,
            Op::Project {
                owner: theta,
                index: i,
            },
        ));
    }
    ctx.func.set_results(br_run, run_outs);

    let gamma = ctx.op(
        parent_region,
        theta_inputs_tys
            .first()
            .copied()
            .unwrap_or(ElemTy::MemToken),
        Op::Gamma {
            pred,
            inputs,
            branches: vec![br_skip, br_run],
            output_tys: theta_inputs_tys.clone(),
        },
    );
    let mut gamma_outs = Vec::with_capacity(theta_inputs_tys.len());
    for (i, &ty) in theta_inputs_tys.iter().enumerate() {
        gamma_outs.push(ctx.op(
            parent_region,
            ty,
            Op::Project {
                owner: gamma,
                index: i,
            },
        ));
    }
    state.apply_region_args(&shape, &gamma_outs[..output_tys.len()]);
    if multi_exit_guard {
        if let Some(heb) = header_exit_bb {
            let normal_exit = gamma_outs[output_tys.len()];
            lower_multi_exit_tail_gamma(
                ctx,
                mir_fn,
                MultiExitTail {
                    parent_region,
                    normal_exit,
                    header_exit_bb: heb,
                    merge_bb,
                    loop_locals: &loop_locals,
                },
                state,
            )?;
        }
        return Ok(merge_bb);
    }
    if collapse_to_merge {
        return Ok(merge_bb);
    }
    Ok(exit_bb)
}

struct MultiExitTail<'a> {
    parent_region: RegionId,
    normal_exit: NodeId,
    header_exit_bb: usize,
    merge_bb: Option<usize>,
    loop_locals: &'a [usize],
}

fn find_loop_merge_bb(ctx: &MirCtx<'_>, lp: &NaturalLoop) -> Option<usize> {
    let mut cur = ctx.ipdom.get(lp.header).copied().flatten();
    for _ in 0..ctx.ipdom.len() {
        let bb = cur?;
        if !lp.body.contains(&bb) {
            return Some(bb);
        }
        cur = ctx.ipdom.get(bb).copied().flatten();
    }
    None
}

fn lower_multi_exit_tail_gamma(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    tail: MultiExitTail<'_>,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let MultiExitTail {
        parent_region,
        normal_exit,
        header_exit_bb,
        merge_bb,
        loop_locals,
    } = tail;
    let (in_nodes_tys, shape) = state.snapshot_slots(loop_locals);
    let inputs: Vec<NodeId> = in_nodes_tys.iter().map(|&(id, _)| id).collect();
    let output_tys: Vec<ElemTy> = in_nodes_tys.iter().map(|&(_, ty)| ty).collect();
    let br0 = ctx.func.new_region(
        parent_region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = ctx.func.new_region(
        parent_region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let mut br0_args = Vec::with_capacity(output_tys.len());
    let mut br1_args = Vec::with_capacity(output_tys.len());
    for &ty in &output_tys {
        br0_args.push(ctx.func.add_region_arg(br0, ty, None));
        br1_args.push(ctx.func.add_region_arg(br1, ty, None));
    }
    ctx.func.set_results(br0, br0_args);

    let mut br1_state = state.clone();
    br1_state.apply_region_args(&shape, &br1_args);
    let mut post_stop = BTreeSet::new();
    if let Some(m) = merge_bb {
        post_stop.insert(m);
    }
    lower_cfg_segment(
        ctx,
        mir_fn,
        br1,
        header_exit_bb,
        &post_stop,
        None,
        &mut br1_state,
    )?;
    unify_state_outputs(ctx, mir_fn, br1, &shape, &mut br1_state)?;
    ctx.func.set_results(br1, br1_state.collect_outputs(&shape));

    let g = ctx.op(
        parent_region,
        output_tys.first().copied().unwrap_or(ElemTy::MemToken),
        Op::Gamma {
            pred: normal_exit,
            inputs,
            branches: vec![br0, br1],
            output_tys: output_tys.clone(),
        },
    );
    let mut g_outs = Vec::with_capacity(output_tys.len());
    for (i, &ty) in output_tys.iter().enumerate() {
        g_outs.push(
            ctx.func
                .push_node(parent_region, ty, Op::Project { owner: g, index: i }),
        );
    }
    state.apply_region_args(&shape, &g_outs);
    Ok(())
}

pub(super) fn lower_loop_header_step(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    lp: &NaturalLoop,
    state: &mut LowerState,
) -> Result<(usize, NodeId, bool, usize), FrontendError> {
    let mut cur = lp.header;
    for _ in 0..16 {
        let block = &mir_fn.blocks[cur];
        for stmt in &block.stmts {
            apply_stmt(ctx, mir_fn, region, stmt, state)?;
        }
        match &block.term {
            MirTerm::Goto(next) if lp.body.contains(next) && *next != lp.header => cur = *next,
            MirTerm::Assert(cond, expected, msg, target) if lp.body.contains(target) => {
                emit_mir_assert(ctx, mir_fn, region, cond, *expected, msg, state)?;
                cur = *target;
            }
            MirTerm::Call(callee, args, dest, target) if lp.body.contains(target) => {
                lower_call(ctx, mir_fn, region, callee, args, dest, state)?;
                cur = *target;
            }
            MirTerm::Drop(place, target) if ctx.permissive && lp.body.contains(target) => {
                if !is_elidable_non_drop(mir_fn, place, state, true) {
                    emit_host_effect_drop(ctx, region, place, state);
                }
                cur = *target;
            }
            MirTerm::SwitchInt(disc, targets, otherwise) => {
                let disc_val = eval_operand_node(ctx, mir_fn, region, disc, state)?;
                if let (Some((ev, exit_tgt)), Some((_, mut body_tgt))) =
                    split_loop_header_switch(mir_fn, lp, targets, *otherwise)
                {
                    let mut comb_pred = normalize_switch_bool(ctx.func, region, disc_val, ev == 0);
                    let exit_reads = collect_read_locals_in_subcfg(mir_fn, exit_tgt, &lp.body);
                    while lp.body.contains(&body_tgt)
                        && body_tgt != lp.header
                        && ctx.preds_count.get(body_tgt).copied().unwrap_or(0) == 1
                        && is_pure_conjunction_block(&mir_fn.blocks[body_tgt], &exit_reads)
                    {
                        let MirTerm::SwitchInt(next_disc, nt, no) = &mir_fn.blocks[body_tgt].term
                        else {
                            break;
                        };
                        let (Some((nev, next_exit)), Some((_, next_body))) =
                            split_loop_header_switch(mir_fn, lp, nt, *no)
                        else {
                            break;
                        };
                        if next_exit != exit_tgt || next_body == body_tgt {
                            break;
                        }
                        let stmts = mir_fn.blocks[body_tgt].stmts.clone();
                        for stmt in &stmts {
                            apply_stmt(ctx, mir_fn, region, stmt, state)?;
                        }
                        let next_val = eval_operand_node(ctx, mir_fn, region, next_disc, state)?;
                        let next_bool = normalize_switch_bool(ctx.func, region, next_val, nev == 0);
                        comb_pred = ctx.op(region, ElemTy::Bool, Op::BitAnd(comb_pred, next_bool));
                        body_tgt = next_body;
                    }
                    return Ok((body_tgt, comb_pred, true, exit_tgt));
                }
                return Err(FrontendError::new(format!(
                    "loop header bb{} switchInt does not separate body vs exit",
                    lp.header
                )));
            }
            other => {
                return Err(FrontendError::new(format!(
                    "unsupported loop header terminator in bb{cur}: {other:?}"
                )));
            }
        }
    }
    Err(FrontendError::new(format!(
        "loop header bb{} exceeded step limit",
        lp.header
    )))
}

pub(super) fn bool_switch_arms(
    mir_fn: &MirFn,
    disc_val: NodeId,
    targets: &[(i64, usize)],
    otherwise: usize,
) -> Option<(NodeId, usize, usize)> {
    let live_arms: Vec<(i64, usize)> = targets
        .iter()
        .copied()
        .filter(|&(_, tgt)| {
            mir_fn
                .blocks
                .get(tgt)
                .is_some_and(|b| !b.is_cleanup && !matches!(b.term, MirTerm::Unreachable))
        })
        .collect();
    if mir_fn
        .blocks
        .get(otherwise)
        .is_none_or(|b| b.is_cleanup || matches!(b.term, MirTerm::Unreachable))
    {
        return None;
    }
    if live_arms.len() == 1 && live_arms[0].0 == 0 {
        Some((disc_val, live_arms[0].1, otherwise))
    } else if live_arms.len() == 1 && live_arms[0].0 == 1 {
        Some((disc_val, otherwise, live_arms[0].1))
    } else if live_arms.len() == 2
        && ((live_arms[0].0 == 0 && live_arms[1].0 == 1)
            || (live_arms[0].0 == 1 && live_arms[1].0 == 0))
    {
        let b0 = live_arms
            .iter()
            .find(|x| x.0 == 0)
            .map_or(otherwise, |x| x.1);
        let b1 = live_arms
            .iter()
            .find(|x| x.0 == 1)
            .map_or(otherwise, |x| x.1);
        Some((disc_val, b0, b1))
    } else {
        None
    }
}

pub(super) fn split_loop_header_switch(
    mir_fn: &MirFn,
    lp: &NaturalLoop,
    targets: &[(i64, usize)],
    otherwise: usize,
) -> (Option<(i64, usize)>, Option<(i64, usize)>) {
    let mut exit_arm = None;
    let mut body_arm = None;
    for &(val, tgt) in targets {
        if mir_fn
            .blocks
            .get(tgt)
            .is_none_or(|b| b.is_cleanup || matches!(b.term, MirTerm::Unreachable))
        {
            continue;
        }
        if lp.body.contains(&tgt) {
            body_arm = Some((val, tgt));
        } else {
            exit_arm = Some((val, tgt));
        }
    }
    if mir_fn
        .blocks
        .get(otherwise)
        .is_some_and(|b| !b.is_cleanup && !matches!(b.term, MirTerm::Unreachable))
    {
        if lp.body.contains(&otherwise) {
            body_arm = body_arm.or(Some((-1, otherwise)));
        } else {
            exit_arm = exit_arm.or(Some((-1, otherwise)));
        }
    }
    (exit_arm, body_arm)
}

pub(super) fn normalize_switch_bool(
    func: &mut Function,
    region: RegionId,
    disc_val: NodeId,
    true_when_nonzero: bool,
) -> NodeId {
    let dty = func.nodes[disc_val].ty;
    crate::fe::kernel_fe::shared::ensure_bool(func, region, disc_val, dty, !true_when_nonzero)
}

pub(super) fn is_pure_place(place: &MirPlace) -> bool {
    !place.projs.iter().any(|p| matches!(p, MirProj::Index(_)))
}

pub(super) fn is_pure_operand(op: &MirOperand) -> bool {
    match op {
        MirOperand::Copy(p) | MirOperand::Move(p) => is_pure_place(p),
        MirOperand::ConstAlloc(_, _) | MirOperand::ConstTable(_, _, _) => true,
        _ => true,
    }
}

pub(super) fn is_pure_rvalue(rval: &MirRvalue) -> bool {
    match rval {
        MirRvalue::Use(op)
        | MirRvalue::UnaryNeg(op)
        | MirRvalue::UnaryNot(op)
        | MirRvalue::Cast(op, _)
        | MirRvalue::Transmute(op, _)
        | MirRvalue::PtrMetadata(op) => is_pure_operand(op),
        MirRvalue::Binary(op, a, b) => {
            !matches!(
                op,
                MirBinOp::Div | MirBinOp::Rem | MirBinOp::Shl | MirBinOp::Shr
            ) && is_pure_operand(a)
                && is_pure_operand(b)
        }
        MirRvalue::Discriminant(p) => is_pure_place(p),
        MirRvalue::Ref(_) => true,
        MirRvalue::TupleAgg(ops) | MirRvalue::AdtAgg(_, ops, _) => ops.iter().all(is_pure_operand),
        MirRvalue::RangeAgg(start, end, _) => is_pure_operand(start) && is_pure_operand(end),
        MirRvalue::RangeToAgg(end, _) => is_pure_operand(end),
        MirRvalue::RangeFromAgg(start, _) => is_pure_operand(start),
        MirRvalue::RepeatAgg(val, _) => is_pure_operand(val),
    }
}

pub(super) fn is_pure_conjunction_block(
    block: &MirBlock,
    forbidden_writes: &BTreeSet<usize>,
) -> bool {
    if !matches!(block.term, MirTerm::SwitchInt(_, _, _)) {
        return false;
    }
    for stmt in &block.stmts {
        if let MirStmt::Assign(place, rval) = stmt {
            if !place.projs.is_empty() {
                return false;
            }
            if forbidden_writes.contains(&place.local) || !is_pure_rvalue(rval) {
                return false;
            }
        }
    }
    true
}

fn is_const_one(func: &Function, mut nid: NodeId) -> bool {
    for _ in 0..8 {
        match func.nodes.get(nid).map(|n| &n.op) {
            Some(Op::ConstInt(1)) => return true,
            Some(Op::Cast { val, .. }) => nid = *val,
            _ => return false,
        }
    }
    false
}

fn same_pure_expr(func: &Function, a: NodeId, b: NodeId, depth: u8) -> bool {
    if a == b {
        return true;
    }
    if depth >= 8 {
        return false;
    }
    let (Some(na), Some(nb)) = (func.nodes.get(a), func.nodes.get(b)) else {
        return false;
    };
    if na.ty != nb.ty {
        return false;
    }
    match (&na.op, &nb.op) {
        (Op::ConstInt(x), Op::ConstInt(y)) => x == y,
        (Op::SliceLen(ba), Op::SliceLen(bb)) => {
            ba == bb
                || func
                    .bufs
                    .get(usize::from(*ba))
                    .and_then(|d| d.known_len())
                    .zip(func.bufs.get(usize::from(*bb)).and_then(|d| d.known_len()))
                    .is_some_and(|(la, lb)| la == lb)
        }
        (Op::Add(a1, a2), Op::Add(b1, b2))
        | (Op::Sub(a1, a2), Op::Sub(b1, b2))
        | (Op::BitAnd(a1, a2), Op::BitAnd(b1, b2)) => {
            same_pure_expr(func, *a1, *b1, depth + 1) && same_pure_expr(func, *a2, *b2, depth + 1)
        }
        (Op::Cmp(ka, a1, a2), Op::Cmp(kb, b1, b2)) if ka == kb => {
            same_pure_expr(func, *a1, *b1, depth + 1) && same_pure_expr(func, *a2, *b2, depth + 1)
        }
        (
            Op::Select {
                cond: ca,
                t_val: ta,
                f_val: fa,
            },
            Op::Select {
                cond: cb,
                t_val: tb,
                f_val: fb,
            },
        ) => {
            same_pure_expr(func, *ca, *cb, depth + 1)
                && same_pure_expr(func, *ta, *tb, depth + 1)
                && same_pure_expr(func, *fa, *fb, depth + 1)
        }
        _ => false,
    }
}

fn lockstep_step_slot(
    func: &Function,
    theta_body: RegionId,
    back_results: &[NodeId],
    pred: NodeId,
    cmp_node: NodeId,
    cmp_lhs: NodeId,
) -> Option<(usize, bool)> {
    let (arg_id, slot, is_pre_step) = match &func.nodes.get(cmp_lhs)?.op {
        Op::RegionArg { region, index } if *region == theta_body => (cmp_lhs, *index, true),
        Op::Add(lhs, rhs) => {
            let (arg_id, one_id) = match (&func.nodes.get(*lhs)?.op, &func.nodes.get(*rhs)?.op) {
                (Op::RegionArg { region, .. }, _) if *region == theta_body => (*lhs, *rhs),
                (_, Op::RegionArg { region, .. }) if *region == theta_body => (*rhs, *lhs),
                _ => return None,
            };
            if !is_const_one(func, one_id) {
                return None;
            }
            let Op::RegionArg { index, .. } = func.nodes.get(arg_id)?.op else {
                return None;
            };
            (arg_id, index, false)
        }
        _ => return None,
    };
    let back = *back_results.get(slot)?;
    let ok = if !is_pre_step && back == cmp_lhs {
        true
    } else if let Op::Select { cond, t_val, f_val } = func.nodes.get(back)?.op
        && (cond == pred || cond == cmp_node)
        && f_val == arg_id
    {
        if !is_pre_step {
            t_val == cmp_lhs
        } else if let Op::Add(al, ar) = func.nodes.get(t_val)?.op {
            (al == arg_id && is_const_one(func, ar)) || (ar == arg_id && is_const_one(func, al))
        } else {
            false
        }
    } else {
        false
    };
    ok.then_some((slot, is_pre_step))
}

fn resolve_theta_invariant(
    func: &Function,
    theta_body: RegionId,
    inputs: &[NodeId],
    back_results: &[NodeId],
    nid: NodeId,
) -> NodeId {
    if let Some(Op::RegionArg { region, index }) = func.nodes.get(nid).map(|n| &n.op)
        && *region == theta_body
        && back_results.get(*index) == Some(&nid)
        && let Some(&entry) = inputs.get(*index)
    {
        return entry;
    }
    nid
}

fn remap_id(subst: &[(NodeId, NodeId)], id: NodeId) -> NodeId {
    subst
        .iter()
        .find_map(|&(from, to)| (from == id).then_some(to))
        .unwrap_or(id)
}

fn rewrite_theta_subtree_ids(func: &mut Function, reg: RegionId, subst: &[(NodeId, NodeId)]) {
    let nodes = func.regions[reg].nodes.clone();
    for nid in nodes {
        let mut op = func.nodes[nid].op.clone();
        if crate::opt::ir_util::remap_op_ids(&mut op, |id| remap_id(subst, id)) > 0 {
            func.nodes[nid].op = op;
        }
        match &func.nodes[nid].op {
            Op::Gamma { branches, .. } => {
                let branches = branches.clone();
                for br in branches {
                    rewrite_theta_subtree_ids(func, br, subst);
                }
            }
            Op::Theta { body, .. } => {
                let body = *body;
                rewrite_theta_subtree_ids(func, body, subst);
            }
            _ => {}
        }
    }
    for res in &mut func.regions[reg].results {
        *res = remap_id(subst, *res);
    }
    for g in func.regions[reg].proof_guards.values_mut() {
        *g = remap_id(subst, *g);
    }
}

fn simplify_lockstep_zip_pred(
    func: &mut Function,
    theta_body: RegionId,
    inputs: &[NodeId],
    back_results: &mut [NodeId],
    slot_dead_after: &[bool],
    pred: NodeId,
) -> NodeId {
    let Op::BitAnd(lhs, rhs) = func.nodes[pred].op else {
        return pred;
    };
    let lhs_s =
        simplify_lockstep_zip_pred(func, theta_body, inputs, back_results, slot_dead_after, lhs);
    let rhs_s =
        simplify_lockstep_zip_pred(func, theta_body, inputs, back_results, slot_dead_after, rhs);
    if let (Op::Cmp(ka, na, la), Op::Cmp(kb, nb, lb)) =
        (&func.nodes[lhs_s].op, &func.nodes[rhs_s].op)
        && ka == kb
        && matches!(ka, CmpKind::Ult | CmpKind::Lt)
        && same_pure_expr(
            func,
            resolve_theta_invariant(func, theta_body, inputs, back_results, *la),
            resolve_theta_invariant(func, theta_body, inputs, back_results, *lb),
            0,
        )
        && let (Some((sa, sa_pre)), Some((sb, sb_pre))) = (
            lockstep_step_slot(func, theta_body, back_results, pred, lhs_s, *na),
            lockstep_step_slot(func, theta_body, back_results, pred, rhs_s, *nb),
        )
        && sa != sb
        && let (Some(&ia), Some(&ib)) = (inputs.get(sa), inputs.get(sb))
        && same_pure_expr(func, ia, ib, 0)
    {
        if !sb_pre {
            return lhs_s;
        }
        let sb_dead = slot_dead_after.get(sb).copied().unwrap_or(false);
        if sa_pre && sb_dead {
            let arg_a = func.regions[theta_body].arguments[sa];
            let arg_b = func.regions[theta_body].arguments[sb];
            let subst = [(arg_b, arg_a), (rhs_s, lhs_s), (pred, lhs_s)];
            rewrite_theta_subtree_ids(func, theta_body, &subst);
            for res in back_results.iter_mut() {
                *res = remap_id(&subst, *res);
            }
            back_results[sb] = arg_b;
            return lhs_s;
        }
    }
    pred
}
