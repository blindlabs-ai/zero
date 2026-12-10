//! Pure MIR lowering for `Iterator::filter`, `FilterIter::count`, and `Iterator::fold`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, NodeId, Op, RegionId, RegionKind};

use super::super::{MirFn, MirOperand, MirPlace};
use super::FnEmit;
use super::char_closed::is_ascii_closed_char_pred;
use super::eval::eval_operand_val;
use super::iter::{eval_deref_arg_opt, mir_callee_method, resolve_iter_target, step_iterator};
use super::iter_comb::{commit_iter_steps, iter_has_items_node, resolve_capture_val};
use super::place::write_place;
use super::str_iter::{
    PredTarget, inline_pred_step, intern_ascii_pred_method, resolve_pred_target,
};
use super::switch_cfg::ensure_bool_node;
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;

pub(super) fn widen_char_byte_item(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    raw_item: MirVal,
    char_byte_mode: bool,
) -> Result<MirVal, FrontendError> {
    if !char_byte_mode {
        return Ok(raw_item);
    }
    let b_n = match raw_item {
        MirVal::Scalar(n, _) | MirVal::BorrowedScalar(n, _) => n,
        _ => return Err(FrontendError::new("CharsIter byte scan expected u8")),
    };
    let ch_n = ctx.op(
        region,
        ElemTy::U32,
        Op::Cast {
            val: b_n,
            to: ElemTy::U32,
            signed: false,
        },
    );
    Ok(MirVal::Scalar(ch_n, ElemTy::U32))
}

fn encode_pred_key(target: PredTarget<'_>) -> String {
    match target {
        PredTarget::MirFn {
            idx,
            has_closure_env,
        } => format!("fn:{idx}:{}", u8::from(has_closure_env)),
        PredTarget::BuiltinAscii { method, ty } => {
            format!("ascii:{}:{method}", ty.bits())
        }
    }
}

fn decode_pred_key(key: &str) -> Option<PredTarget<'static>> {
    if let Some(rest) = key.strip_prefix("fn:") {
        let (idx_s, env_s) = rest.split_once(':')?;
        let idx = idx_s.parse::<usize>().ok()?;
        let has_closure_env = env_s == "1";
        return Some(PredTarget::MirFn {
            idx,
            has_closure_env,
        });
    }
    if let Some(rest) = key.strip_prefix("ascii:") {
        let (bits_s, m) = rest.split_once(':')?;
        let ty = if bits_s == "8" {
            ElemTy::U8
        } else {
            ElemTy::U32
        };
        let static_m = intern_ascii_pred_method(m)?;
        return Some(PredTarget::BuiltinAscii {
            method: static_m,
            ty,
        });
    }
    None
}

struct FoldLoopPlan<'a> {
    init_iter: MirVal,
    init_acc: MirVal,
    init_filter_env: MirVal,
    init_clos: MirVal,
    fold_target: Option<PredTarget<'a>>,
    filter_pred: Option<PredTarget<'a>>,
    char_byte_mode: bool,
}

pub(super) fn try_lower_filter_or_fold(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let method = mir_callee_method(callee);
    if !callee.contains("Iterator") {
        return Ok(false);
    }
    if method == "filter" && args.len() == 2 {
        let Some(target) = resolve_pred_target(ctx, mir_fn, callee, &args[1], 1) else {
            return Ok(false);
        };
        let Some(raw_iter) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let (init_iter, char_byte_mode) = match raw_iter {
            MirVal::CharsIter(inner) => {
                if !is_ascii_closed_char_pred(ctx, target) {
                    return Ok(false);
                }
                (*inner, true)
            }
            other => (other, false),
        };
        if iter_has_items_node(ctx.func, region, &init_iter).is_none() {
            return Ok(false);
        }
        let raw_clos =
            eval_operand_val(ctx, mir_fn, region, &args[1], state).unwrap_or(MirVal::Unit);
        let env = resolve_capture_val(raw_clos, state, 0);
        let key = encode_pred_key(target);
        write_place(
            ctx,
            mir_fn,
            region,
            dest,
            MirVal::FilterIter(Box::new(init_iter), key, Box::new(env), char_byte_mode),
            state,
        )?;
        return Ok(true);
    }
    if method == "count" && args.len() == 1 {
        let Some(MirVal::FilterIter(inner, pred_key, init_env, char_byte_mode)) =
            eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state)
        else {
            return Ok(false);
        };
        let Some(pred_target) = decode_pred_key(&pred_key) else {
            return Ok(false);
        };
        let zero = ctx.ci(region, ElemTy::U64, 0);
        let plan = FoldLoopPlan {
            init_iter: *inner,
            init_acc: MirVal::Scalar(zero, ElemTy::U64),
            init_filter_env: *init_env,
            init_clos: MirVal::Unit,
            fold_target: None,
            filter_pred: Some(pred_target),
            char_byte_mode,
        };
        let acc = lower_fold_loop(ctx, region, plan, state)?;
        write_place(ctx, mir_fn, region, dest, acc, state)?;
        return Ok(true);
    }
    if method == "fold" && args.len() == 3 {
        let Some(target) = resolve_pred_target(ctx, mir_fn, callee, &args[2], 2) else {
            return Ok(false);
        };
        let iter_target = resolve_iter_target(args, state);
        let Some(init_iter) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let (base_iter, filter_pred, init_filter_env, char_byte_mode) = match init_iter {
            MirVal::FilterIter(inner, pk, fenv, cbm) => {
                let Some(pt) = decode_pred_key(&pk) else {
                    return Ok(false);
                };
                (*inner, Some(pt), *fenv, cbm)
            }
            MirVal::CharsIter(_) => return Ok(false),
            other => (other, None, MirVal::Unit, false),
        };
        if iter_has_items_node(ctx.func, region, &base_iter).is_none() {
            return Ok(false);
        }
        let init_acc = eval_operand_val(ctx, mir_fn, region, &args[1], state)?;
        let raw_clos =
            eval_operand_val(ctx, mir_fn, region, &args[2], state).unwrap_or(MirVal::Unit);
        let init_clos = resolve_capture_val(raw_clos, state, 0);
        let plan = FoldLoopPlan {
            init_iter: base_iter,
            init_acc,
            init_filter_env,
            init_clos,
            fold_target: Some(target),
            filter_pred,
            char_byte_mode,
        };
        let out_acc = lower_fold_loop(ctx, region, plan, state)?;
        let _ = iter_target;
        write_place(ctx, mir_fn, region, dest, out_acc, state)?;
        return Ok(true);
    }
    Ok(false)
}

fn check_node_tys_match(
    val: &MirVal,
    expected: &[ElemTy],
    err_msg: &str,
) -> Result<(), FrontendError> {
    let mut nodes = Vec::new();
    val.collect_nodes(&mut nodes);
    if nodes.len() != expected.len() || !nodes.iter().zip(expected.iter()).all(|((_, a), b)| a == b)
    {
        return Err(FrontendError::new(err_msg));
    }
    Ok(())
}

fn emit_gated_fold_step(
    ctx: &mut MirCtx<'_>,
    theta_body: RegionId,
    keep_b: NodeId,
    fold_t: PredTarget<'_>,
    cur_clos: &MirVal,
    cur_acc: &MirVal,
    item: &MirVal,
    mid_mem: NodeId,
    local_bufs: &BTreeMap<usize, u8>,
) -> Result<(MirVal, MirVal, NodeId), FrontendError> {
    let mut clos_nt = Vec::new();
    cur_clos.collect_nodes(&mut clos_nt);
    let mut acc_nt = Vec::new();
    cur_acc.collect_nodes(&mut acc_nt);
    let mut item_nt = Vec::new();
    item.collect_nodes(&mut item_nt);

    let clos_len = clos_nt.len();
    let acc_len = acc_nt.len();
    let clos_tys: Vec<ElemTy> = clos_nt.iter().map(|&(_, ty)| ty).collect();
    let acc_tys: Vec<ElemTy> = acc_nt.iter().map(|&(_, ty)| ty).collect();

    let mut g_inputs = Vec::with_capacity(clos_len + acc_len + item_nt.len() + 1);
    let mut in_tys = Vec::with_capacity(clos_len + acc_len + item_nt.len() + 1);
    for (nid, ty) in clos_nt.into_iter().chain(acc_nt).chain(item_nt) {
        g_inputs.push(nid);
        in_tys.push(ty);
    }
    g_inputs.push(mid_mem);
    in_tys.push(ElemTy::MemToken);

    let mut out_tys = Vec::with_capacity(clos_len + acc_len + 1);
    out_tys.extend_from_slice(&clos_tys);
    out_tys.extend_from_slice(&acc_tys);
    out_tys.push(ElemTy::MemToken);

    let br_skip = ctx.func.new_region(
        theta_body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br_take = ctx.func.new_region(
        theta_body,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );

    let mut skip_args = Vec::with_capacity(in_tys.len());
    let mut take_args = Vec::with_capacity(in_tys.len());
    for &ty in &in_tys {
        skip_args.push(ctx.func.add_region_arg(br_skip, ty, None));
        take_args.push(ctx.func.add_region_arg(br_take, ty, None));
    }

    let mut skip_res = Vec::with_capacity(out_tys.len());
    skip_res.extend_from_slice(&skip_args[..clos_len + acc_len]);
    skip_res.push(*skip_args.last().unwrap_or(&mid_mem));
    ctx.func.set_results(br_skip, skip_res);

    let mut cc = 0usize;
    let br_clos = cur_clos.rebuild_with_args(&take_args[..clos_len], &mut cc);
    let mut ac = 0usize;
    let br_acc = cur_acc.rebuild_with_args(&take_args[clos_len..clos_len + acc_len], &mut ac);
    let mut ic = 0usize;
    let br_item = item.rebuild_with_args(&take_args[clos_len + acc_len..in_tys.len() - 1], &mut ic);
    let br_mem = *take_args.last().unwrap_or(&mid_mem);

    let (cand_acc, cand_clos, cand_mem) = inline_pred_step(
        ctx,
        fold_t,
        br_take,
        br_clos,
        &[br_acc, br_item],
        br_mem,
        local_bufs,
    )?;
    check_node_tys_match(&cand_clos, &clos_tys, "filter fold closure shape mismatch")?;
    check_node_tys_match(
        &cand_acc,
        &acc_tys,
        "filter fold accumulator shape mismatch",
    )?;

    let mut take_nodes = Vec::new();
    cand_clos.collect_nodes(&mut take_nodes);
    cand_acc.collect_nodes(&mut take_nodes);
    let mut take_res: Vec<NodeId> = take_nodes.into_iter().map(|(nid, _)| nid).collect();
    take_res.push(cand_mem);
    ctx.func.set_results(br_take, take_res);

    let gamma = ctx.op(
        theta_body,
        out_tys[0],
        Op::Gamma {
            pred: keep_b,
            inputs: g_inputs,
            branches: vec![br_skip, br_take],
            output_tys: out_tys.clone(),
        },
    );
    let mut projs = Vec::with_capacity(out_tys.len());
    for (i, &ty) in out_tys.iter().enumerate() {
        projs.push(ctx.op(
            theta_body,
            ty,
            Op::Project {
                owner: gamma,
                index: i,
            },
        ));
    }
    let mut oc = 0usize;
    let next_clos = cur_clos.rebuild_with_args(&projs[..clos_len], &mut oc);
    let mut oa = 0usize;
    let next_acc = cur_acc.rebuild_with_args(&projs[clos_len..clos_len + acc_len], &mut oa);
    let next_mem = *projs.last().unwrap_or(&mid_mem);
    Ok((next_clos, next_acc, next_mem))
}

fn lower_fold_loop(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    plan: FoldLoopPlan<'_>,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    let FoldLoopPlan {
        init_iter,
        init_acc,
        init_filter_env,
        init_clos,
        fold_target,
        filter_pred,
        char_byte_mode,
    } = plan;
    let Some(has_items) = iter_has_items_node(ctx.func, region, &init_iter) else {
        return Err(FrontendError::new("fold iterator lacks length check"));
    };
    let mut iter_nt = Vec::new();
    init_iter.collect_nodes(&mut iter_nt);
    let mut fenv_nt = Vec::new();
    init_filter_env.collect_nodes(&mut fenv_nt);
    let mut clos_nt = Vec::new();
    init_clos.collect_nodes(&mut clos_nt);
    let mut acc_nt = Vec::new();
    init_acc.collect_nodes(&mut acc_nt);

    let iter_len = iter_nt.len();
    let fenv_len = fenv_nt.len();
    let clos_len = clos_nt.len();
    let acc_len = acc_nt.len();
    let fenv_tys: Vec<ElemTy> = fenv_nt.iter().map(|&(_, ty)| ty).collect();
    let clos_tys: Vec<ElemTy> = clos_nt.iter().map(|&(_, ty)| ty).collect();
    let acc_tys: Vec<ElemTy> = acc_nt.iter().map(|&(_, ty)| ty).collect();

    let mut base_inputs = Vec::new();
    let mut base_tys = Vec::new();
    for (nid, ty) in iter_nt
        .into_iter()
        .chain(fenv_nt)
        .chain(clos_nt)
        .chain(acc_nt)
    {
        base_inputs.push(nid);
        base_tys.push(ty);
    }
    let mut out_tys = base_tys.clone();
    out_tys.push(ElemTy::MemToken);
    let mut gamma_inputs = base_inputs;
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
    let mut skip_res = Vec::with_capacity(gamma_inputs.len());
    let mut run_args = Vec::with_capacity(base_tys.len());
    for &ty in &base_tys {
        skip_res.push(ctx.func.add_region_arg(br_skip, ty, None));
        run_args.push(ctx.func.add_region_arg(br_run, ty, None));
    }
    skip_res.push(ctx.func.add_region_arg(br_skip, ElemTy::MemToken, None));
    let run_mem = ctx.func.add_region_arg(br_run, ElemTy::MemToken, None);
    ctx.func.set_results(br_skip, skip_res);

    let theta_body = ctx
        .func
        .new_region(br_run, RegionKind::ThetaBody { theta_node: 0 });
    let mut t_args = Vec::with_capacity(out_tys.len());
    for &ty in &out_tys {
        t_args.push(ctx.func.add_region_arg(theta_body, ty, None));
    }
    let fenv_off = iter_len;
    let clos_off = fenv_off + fenv_len;
    let acc_off = clos_off + clos_len;
    let mem_off = acc_off + acc_len;

    let mut ic = 0usize;
    let cur_iter = init_iter.rebuild_with_args(&t_args[..fenv_off], &mut ic);
    let mut fc = 0usize;
    let cur_fenv = init_filter_env.rebuild_with_args(&t_args[fenv_off..clos_off], &mut fc);
    let mut cc = 0usize;
    let cur_clos = init_clos.rebuild_with_args(&t_args[clos_off..acc_off], &mut cc);
    let mut ac = 0usize;
    let cur_acc = init_acc.rebuild_with_args(&t_args[acc_off..mem_off], &mut ac);
    let cur_mem = t_args[mem_off];

    let mut body_state = LowerState {
        locals: Vec::new(),
        mem: cur_mem,
        local_bufs: state.local_bufs.clone(),
        storage_live: BTreeSet::new(),
        div_assert: None,
        shift_assert: None,
        branch_guard: None,
        nonzero_guards: BTreeMap::new(),
    };
    let (mut next_iter, _, raw_item) =
        step_iterator(ctx, theta_body, cur_iter, "fold", &mut body_state)?;
    commit_iter_steps(&mut next_iter);
    let item = widen_char_byte_item(ctx, theta_body, raw_item, char_byte_mode)?;
    let cur_mem_n = body_state.mem;

    let (next_fenv, next_clos, next_acc, next_mem) = if let Some(ft) = filter_pred {
        let ref_item = MirVal::PtrBox(Box::new(item.clone()));
        let (keep_v, mid_fenv, mid_mem) = inline_pred_step(
            ctx,
            ft,
            theta_body,
            cur_fenv,
            &[ref_item],
            cur_mem_n,
            &state.local_bufs,
        )?;
        check_node_tys_match(&mid_fenv, &fenv_tys, "filter env shape mismatch")?;
        let keep_raw = match keep_v {
            MirVal::Scalar(n, _) => n,
            _ => ctx.ci(theta_body, ElemTy::Bool, 0),
        };
        let keep_b = ensure_bool_node(ctx.func, theta_body, keep_raw);
        if let Some(fold_t) = fold_target {
            let (nc, na, nm) = emit_gated_fold_step(
                ctx,
                theta_body,
                keep_b,
                fold_t,
                &cur_clos,
                &cur_acc,
                &item,
                mid_mem,
                &state.local_bufs,
            )?;
            (mid_fenv, nc, na, nm)
        } else {
            let MirVal::Scalar(cnt, ElemTy::U64) = cur_acc else {
                return Err(FrontendError::new("count accumulator must be u64"));
            };
            let one = ctx.ci(theta_body, ElemTy::U64, 1);
            let inc = ctx.op(theta_body, ElemTy::U64, Op::Add(cnt, one));
            let next_cnt = ctx.op(
                theta_body,
                ElemTy::U64,
                Op::Select {
                    cond: keep_b,
                    t_val: inc,
                    f_val: cnt,
                },
            );
            (
                mid_fenv,
                cur_clos,
                MirVal::Scalar(next_cnt, ElemTy::U64),
                mid_mem,
            )
        }
    } else if let Some(fold_t) = fold_target {
        let (na, nc, nm) = inline_pred_step(
            ctx,
            fold_t,
            theta_body,
            cur_clos,
            &[cur_acc, item],
            cur_mem_n,
            &state.local_bufs,
        )?;
        check_node_tys_match(&nc, &clos_tys, "fold closure shape mismatch")?;
        check_node_tys_match(&na, &acc_tys, "fold accumulator shape mismatch")?;
        (cur_fenv, nc, na, nm)
    } else {
        return Err(FrontendError::new("missing fold/count target"));
    };

    let has_more = iter_has_items_node(ctx.func, theta_body, &next_iter)
        .ok_or_else(|| FrontendError::new("fold iterator lacks remaining check"))?;
    let mut t_res = Vec::with_capacity(out_tys.len() + 1);
    t_res.push(has_more);
    let mut tmp = Vec::new();
    next_iter.collect_nodes(&mut tmp);
    next_fenv.collect_nodes(&mut tmp);
    next_clos.collect_nodes(&mut tmp);
    next_acc.collect_nodes(&mut tmp);
    for (nid, _) in tmp {
        t_res.push(nid);
    }
    t_res.push(next_mem);
    ctx.func.set_results(theta_body, t_res);

    let mut theta_inputs = run_args;
    theta_inputs.push(run_mem);
    let theta = ctx.op(
        br_run,
        out_tys[0],
        Op::Theta {
            inputs: theta_inputs,
            body: theta_body,
            output_tys: out_tys.clone(),
        },
    );
    let mut run_outs = Vec::with_capacity(out_tys.len());
    for (i, &ty) in out_tys.iter().enumerate() {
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
    state.mem = *projs.last().unwrap_or(&state.mem);
    let mut ac_out = 0usize;
    Ok(init_acc.rebuild_with_args(&projs[acc_off..mem_off], &mut ac_out))
}
