//! Lowers iterator combinators (`.any()`, `.all()`, `.position()`) with closure inlining.

use super::FnEmit;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::super::cfg::analyze_cfg;
use super::super::{MirFn, MirOperand, MirPlace};
use super::eval::eval_operand_val;
use super::iter::{eval_deref_arg_opt, mir_callee_method, resolve_iter_target, step_iterator};
use super::place::write_place;
use super::{LowerState, MirCtx, MirVal, ensure_bool_node, lower_cfg_segment};
use crate::fe::FrontendError;

pub(super) fn try_lower_iter_combinator(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let method = mir_callee_method(callee);
    if args.len() != 2
        || !callee.contains("Iterator")
        || !matches!(method, "any" | "all" | "position")
    {
        return Ok(false);
    }
    let Some(tag) = extract_closure_tag(mir_fn, callee, &args[1]) else {
        return Ok(false);
    };
    let Some(closure_idx) = ctx
        .mir_fns
        .iter()
        .position(|f| f.locals.get(1).is_some_and(|d| d.raw_ty.contains(&tag)))
    else {
        return Ok(false);
    };
    let closure_fn = &ctx.mir_fns[closure_idx];
    if ctx.call_depth >= 4 || ctx.active_fns.contains(&closure_fn.name) {
        return Ok(false);
    }
    let iter_target = resolve_iter_target(args, state);
    let Some(init_iter) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) else {
        return Ok(false);
    };
    if !super::place_call::is_iter_val(&init_iter) {
        return Ok(false);
    }
    let Some(has_items) = iter_has_items_node(ctx.func, region, &init_iter) else {
        return Ok(false);
    };

    let raw_closure =
        eval_operand_val(ctx, mir_fn, region, &args[1], state).unwrap_or(MirVal::Unit);
    let init_closure = resolve_capture_val(raw_closure, state, 0);

    let is_position = method == "position";
    let mut iter_nt = Vec::new();
    init_iter.collect_nodes(&mut iter_nt);
    let mut closure_nt = Vec::new();
    init_closure.collect_nodes(&mut closure_nt);

    let mut base_inputs: Vec<NodeId> = Vec::new();
    let mut base_tys: Vec<ElemTy> = Vec::new();
    for &(nid, ty) in &iter_nt {
        base_inputs.push(nid);
        base_tys.push(ty);
    }
    for &(nid, ty) in &closure_nt {
        base_inputs.push(nid);
        base_tys.push(ty);
    }
    let iter_len = iter_nt.len();
    let clos_len = closure_nt.len();

    let mut out_tys = base_tys.clone();
    out_tys.push(ElemTy::Bool);
    if is_position {
        out_tys.push(ElemTy::U64);
    }
    out_tys.push(ElemTy::MemToken);
    let mut gamma_inputs = base_inputs.clone();
    gamma_inputs.push(state.mem);

    let br_skip = ctx.func.new_region(
        region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br_run = ctx.func.new_region(
        region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );

    let mut skip_args = Vec::with_capacity(gamma_inputs.len());
    let mut run_args = Vec::with_capacity(gamma_inputs.len());
    for &ty in &base_tys {
        skip_args.push(ctx.func.add_region_arg(br_skip, ty, None));
        run_args.push(ctx.func.add_region_arg(br_run, ty, None));
    }
    let skip_mem = ctx.func.add_region_arg(br_skip, ElemTy::MemToken, None);
    let run_mem = ctx.func.add_region_arg(br_run, ElemTy::MemToken, None);

    let skip_flag = ctx.ci(br_skip, ElemTy::Bool, i64::from(method == "all"));
    let mut skip_res = skip_args;
    skip_res.push(skip_flag);
    if is_position {
        skip_res.push(ctx.ci(br_skip, ElemTy::U64, 0));
    }
    skip_res.push(skip_mem);
    ctx.func.set_results(br_skip, skip_res);

    let plan = CombThetaPlan {
        closure_fn,
        br_run,
        method,
        is_position,
        init_iter: &init_iter,
        init_closure: &init_closure,
        base_tys: &base_tys,
        iter_len,
        clos_len,
        run_args: &run_args,
        run_mem,
        caller_state: state,
    };
    let run_out = emit_combinator_theta(ctx, &plan)?;
    ctx.func.set_results(br_run, run_out);

    let gamma = ctx.op(
        region,
        out_tys[0],
        Op::Gamma {
            pred: has_items,
            inputs: gamma_inputs,
            branches: vec![br_skip, br_run],
            output_tys: out_tys.clone(),
        },
    );
    let mut projs = Vec::with_capacity(out_tys.len());
    for (i, &ty) in out_tys.iter().enumerate() {
        projs.push(ctx.op(
            region,
            ty,
            Op::Project {
                owner: gamma,
                index: i,
            },
        ));
    }
    let mut cursor = 0usize;
    let final_iter = init_iter.rebuild_with_args(&projs[..iter_len], &mut cursor);
    if let Some(target) = iter_target {
        state.locals[target] = Some(final_iter);
    }
    let out_flag = projs[iter_len + clos_len];
    let (out_idx, mem_pos) = if is_position {
        (
            Some(projs[iter_len + clos_len + 1]),
            iter_len + clos_len + 2,
        )
    } else {
        (None, iter_len + clos_len + 1)
    };
    state.mem = projs[mem_pos];

    let dest_val = match out_idx {
        Some(idx_node) => MirVal::Option(out_flag, Box::new(MirVal::Scalar(idx_node, ElemTy::U64))),
        None => MirVal::Scalar(out_flag, ElemTy::Bool),
    };
    write_place(ctx, mir_fn, region, dest, dest_val, state)?;
    Ok(true)
}

struct CombThetaPlan<'a> {
    closure_fn: &'a MirFn,
    br_run: RegionId,
    method: &'a str,
    is_position: bool,
    init_iter: &'a MirVal,
    init_closure: &'a MirVal,
    base_tys: &'a [ElemTy],
    iter_len: usize,
    clos_len: usize,
    run_args: &'a [NodeId],
    run_mem: NodeId,
    caller_state: &'a LowerState,
}

fn emit_combinator_theta(
    ctx: &mut MirCtx<'_>,
    plan: &CombThetaPlan<'_>,
) -> Result<Vec<NodeId>, FrontendError> {
    let CombThetaPlan {
        closure_fn,
        br_run,
        method,
        is_position,
        init_iter,
        init_closure,
        base_tys,
        iter_len,
        clos_len,
        run_args,
        run_mem,
        caller_state,
    } = *plan;
    let mut theta_tys = base_tys.to_vec();
    theta_tys.push(ElemTy::Bool);
    if is_position {
        theta_tys.push(ElemTy::U64);
        theta_tys.push(ElemTy::U64);
    }
    theta_tys.push(ElemTy::MemToken);

    let mut theta_inputs = run_args.to_vec();
    theta_inputs.push(ctx.ci(br_run, ElemTy::Bool, i64::from(method == "all")));
    if is_position {
        theta_inputs.push(ctx.ci(br_run, ElemTy::U64, 0));
        theta_inputs.push(ctx.ci(br_run, ElemTy::U64, 0));
    }
    theta_inputs.push(run_mem);

    let theta_body = ctx
        .func
        .new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let mut t_args = Vec::with_capacity(theta_tys.len());
    for &ty in &theta_tys {
        t_args.push(ctx.func.add_region_arg(theta_body, ty, None));
    }

    let mut ic = 0usize;
    let cur_iter = init_iter.rebuild_with_args(&t_args[..iter_len], &mut ic);
    let mut cc = 0usize;
    let cur_closure =
        init_closure.rebuild_with_args(&t_args[iter_len..iter_len + clos_len], &mut cc);
    let (cur_pos, cur_mem) = if is_position {
        (
            Some(t_args[iter_len + clos_len + 2]),
            t_args[iter_len + clos_len + 3],
        )
    } else {
        (None, t_args[iter_len + clos_len + 1])
    };

    let mut body_state = LowerState {
        locals: Vec::new(),
        mem: cur_mem,
        local_bufs: caller_state.local_bufs.clone(),
        storage_live: BTreeSet::new(),
        div_assert: None,
        shift_assert: None,
        branch_guard: None,
        nonzero_guards: BTreeMap::new(),
    };
    let (mut next_iter, _has_this, item) =
        step_iterator(ctx, theta_body, cur_iter, method, &mut body_state)?;
    commit_iter_steps(&mut next_iter);

    let (pred_raw, next_closure, next_mem) = inline_closure_step(
        ctx,
        closure_fn,
        theta_body,
        cur_closure,
        item,
        body_state.mem,
        &caller_state.local_bufs,
    )?;
    let pred_bool = ensure_bool_node(ctx.func, theta_body, pred_raw);
    let has_more = iter_has_items_node(ctx.func, theta_body, &next_iter)
        .ok_or_else(|| FrontendError::new("combinator iterator lacks remaining check"))?;
    let cont = if method == "all" {
        ctx.func
            .push_node(theta_body, ElemTy::Bool, Op::BitAnd(has_more, pred_bool))
    } else {
        let z = ctx
            .func
            .push_node(theta_body, ElemTy::Bool, Op::ConstInt(0));
        let not_found =
            ctx.func
                .push_node(theta_body, ElemTy::Bool, Op::Cmp(CmpKind::Eq, pred_bool, z));
        ctx.func
            .push_node(theta_body, ElemTy::Bool, Op::BitAnd(has_more, not_found))
    };

    let mut iter_out = Vec::new();
    next_iter.collect_nodes(&mut iter_out);
    let mut clos_out = Vec::new();
    next_closure.collect_nodes(&mut clos_out);

    let mut t_res = Vec::with_capacity(theta_tys.len() + 1);
    t_res.push(cont);
    for (nid, _) in iter_out {
        t_res.push(nid);
    }
    for (nid, _) in clos_out {
        t_res.push(nid);
    }
    t_res.push(pred_bool);
    if let Some(pos) = cur_pos {
        let one = ctx.ci(theta_body, ElemTy::U64, 1);
        let next_pos = ctx
            .func
            .push_node(theta_body, ElemTy::U64, Op::Add(pos, one));
        t_res.push(pos);
        t_res.push(next_pos);
    }
    t_res.push(next_mem);
    ctx.func.set_results(theta_body, t_res);

    let theta = ctx.op(
        br_run,
        theta_tys[0],
        Op::Theta {
            inputs: theta_inputs,
            body: theta_body,
            output_tys: theta_tys.clone(),
        },
    );
    let mut run_outs = Vec::with_capacity(theta_tys.len());
    for (i, &ty) in theta_tys.iter().enumerate() {
        if is_position && i == iter_len + clos_len + 2 {
            continue;
        }
        run_outs.push(ctx.op(
            br_run,
            ty,
            Op::Project {
                owner: theta,
                index: i,
            },
        ));
    }
    Ok(run_outs)
}

fn inline_closure_step(
    ctx: &mut MirCtx<'_>,
    closure_fn: &MirFn,
    region: RegionId,
    closure_val: MirVal,
    item: MirVal,
    mem: NodeId,
    local_bufs: &BTreeMap<usize, u8>,
) -> Result<(NodeId, MirVal, NodeId), FrontendError> {
    let mut callee_locals = vec![None; closure_fn.locals.len()];
    if callee_locals.len() > 1 {
        callee_locals[1] = Some(MirVal::PtrBox(Box::new(closure_val.clone())));
    }
    if callee_locals.len() > 2 {
        callee_locals[2] = Some(item);
    }
    let mut callee_state = LowerState {
        locals: callee_locals,
        mem,
        local_bufs: local_bufs.clone(),
        storage_live: BTreeSet::new(),
        div_assert: None,
        shift_assert: None,
        branch_guard: None,
        nonzero_guards: BTreeMap::new(),
    };
    let (loops, ipdom, preds_count) = analyze_cfg(&closure_fn.blocks);
    let mut next_active = ctx.active_fns.clone();
    next_active.insert(closure_fn.name.clone());
    let mut sub_ctx = MirCtx {
        mir_fns: ctx.mir_fns,
        fn_index: ctx.fn_index,
        func: ctx.func,
        loops,
        ipdom,
        preds_count,
        permissive: ctx.permissive,
        call_depth: ctx.call_depth + 1,
        cfg_depth: ctx.cfg_depth,
        cfg_steps: ctx.cfg_steps,
        in_loop_body: true,
        active_fns: next_active,
    };
    lower_cfg_segment(
        &mut sub_ctx,
        closure_fn,
        region,
        0,
        &BTreeSet::new(),
        None,
        &mut callee_state,
    )?;
    ctx.cfg_steps = sub_ctx.cfg_steps;
    let pred_node = match callee_state.locals.first().and_then(|v| v.as_ref()) {
        Some(MirVal::Scalar(n, _)) => *n,
        _ => ctx.ci(region, ElemTy::Bool, 0),
    };
    let next_closure = match callee_state.locals.get(1).and_then(|v| v.as_ref()) {
        Some(MirVal::PtrBox(inner)) => (**inner).clone(),
        Some(other) => other.clone(),
        None => closure_val,
    };
    Ok((pred_node, next_closure, callee_state.mem))
}

fn extract_closure_tag(mir_fn: &MirFn, callee: &str, clos_arg: &MirOperand) -> Option<String> {
    if let Some(start) = callee.find("{closure@")
        && let Some(rel_end) = callee[start..].find('}')
    {
        return Some(callee[start..=start + rel_end].to_owned());
    }
    if let MirOperand::Copy(p) | MirOperand::Move(p) = clos_arg
        && let Some(decl) = mir_fn.locals.get(p.local)
        && let Some(start) = decl.raw_ty.find("{closure@")
        && let Some(rel_end) = decl.raw_ty[start..].find('}')
    {
        return Some(decl.raw_ty[start..=start + rel_end].to_owned());
    }
    None
}

fn resolve_capture_val(val: MirVal, state: &LowerState, depth: usize) -> MirVal {
    if depth >= 8 {
        return val;
    }
    match val {
        MirVal::Tuple(items) => MirVal::Tuple(
            items
                .into_iter()
                .map(|it| resolve_capture_val(it, state, depth + 1))
                .collect(),
        ),
        MirVal::PtrBox(inner) => {
            MirVal::PtrBox(Box::new(resolve_capture_val(*inner, state, depth + 1)))
        }
        MirVal::Ref(target) => {
            if let Some(&buf_id) = state.local_bufs.get(&target) {
                return MirVal::Buf(buf_id);
            }
            match state.locals.get(target).and_then(|v| v.as_ref()).cloned() {
                Some(MirVal::Scalar(n, ty)) => MirVal::BorrowedScalar(n, ty),
                Some(MirVal::Ref(_)) => resolve_capture_val(
                    state.locals[target].clone().unwrap_or(MirVal::Unit),
                    state,
                    depth + 1,
                ),
                Some(ct @ MirVal::ConstTable(_, _, _)) => ct,
                Some(other) => {
                    MirVal::PtrBox(Box::new(resolve_capture_val(other, state, depth + 1)))
                }
                None => MirVal::Unit,
            }
        }
        other => other,
    }
}

fn iter_has_items_node(func: &mut Function, region: RegionId, iter: &MirVal) -> Option<NodeId> {
    match iter {
        MirVal::Range(cur, end, ty, _) => {
            let cmp = if ty.is_unsigned() {
                CmpKind::Ult
            } else {
                CmpKind::Lt
            };
            Some(func.cmp(region, cmp, *cur, *end))
        }
        MirVal::SliceIter(_, idx, len, _, _, _, _) => {
            Some(func.cmp(region, CmpKind::Ult, *idx, *len))
        }
        MirVal::ConstSliceIter(_, len, _, idx, _) => {
            let ln = func.ci(region, ElemTy::U64, *len as i64);
            Some(func.cmp(region, CmpKind::Ult, *idx, ln))
        }
        MirVal::CharsIter(inner)
        | MirVal::EnumerateIter(_, _, inner)
        | MirVal::CopiedIter(inner) => iter_has_items_node(func, region, inner),
        MirVal::ZipIter(a, b) => {
            let ha = iter_has_items_node(func, region, a)?;
            let hb = iter_has_items_node(func, region, b)?;
            Some(func.op(region, ElemTy::Bool, Op::BitAnd(ha, hb)))
        }
        _ => None,
    }
}

fn commit_iter_steps(val: &mut MirVal) {
    let mut dummy = LowerState {
        locals: vec![Some(std::mem::replace(val, MirVal::Unit))],
        mem: 0,
        local_bufs: BTreeMap::new(),
        storage_live: BTreeSet::new(),
        div_assert: None,
        shift_assert: None,
        branch_guard: None,
        nonzero_guards: BTreeMap::new(),
    };
    dummy.commit_pending_iter_steps();
    *val = dummy.locals[0].take().unwrap_or(MirVal::Unit);
}
