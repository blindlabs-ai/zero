//! MIR `TerminatorKind::Call` lowering into RVSDG builtins, slices, const tables, inlining, or `HostEffect`.

use super::FnEmit;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{ElemTy, Op, RegionId};

use super::super::cfg::analyze_cfg;
use super::super::{MirFn, MirOperand, MirPlace};
use super::eval::eval_operand_val;
use super::iter::{
    emit_checked_slice_get, eval_deref_arg_opt, iter_as_slice_val, mir_callee_method,
    remaining_len_node, resolve_iter_target, step_iterator,
};
use super::place::{resolve_operand_buf, write_place};
use super::place_host::emit_host_effect_call;
use super::{LowerState, MirCtx, MirVal, lower_cfg_segment};
use crate::fe::FrontendError;

pub(super) fn lower_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let method = mir_callee_method(callee);
    if method == "enumerate" && args.len() == 1 {
        if let Ok(inner) = eval_operand_val(ctx, mir_fn, region, &args[0], state)
            && matches!(
                inner,
                MirVal::Range(_, _, _, _)
                    | MirVal::SliceIter(_, _, _, _, _, _, _)
                    | MirVal::ConstSliceIter(_, _, _, _, _)
                    | MirVal::SliceChunks(_, _, _, _, _, _, _)
                    | MirVal::EnumerateIter(_, _, _)
                    | MirVal::CharsIter(_)
                    | MirVal::CopiedIter(_)
                    | MirVal::ZipIter(_, _)
            )
        {
            let zero = ctx.ci(region, ElemTy::U64, 0);
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::EnumerateIter(zero, zero, Box::new(inner)),
                state,
            );
        }
    }
    if matches!(method, "copied" | "cloned")
        && args.len() == 1
        && (callee.contains("Iterator") || callee.contains("Copied") || callee.contains("Cloned"))
    {
        if let Ok(inner) = eval_operand_val(ctx, mir_fn, region, &args[0], state)
            && is_iter_val(&inner)
        {
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::CopiedIter(Box::new(inner)),
                state,
            );
        }
    }
    if method == "zip" && args.len() == 2 && (callee.contains("Iterator") || callee.contains("Zip"))
    {
        if let Some(iter_a) = eval_as_iter_val(ctx, mir_fn, region, &args[0], state)
            && let Some(iter_b) = eval_as_iter_val(ctx, mir_fn, region, &args[1], state)
        {
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::ZipIter(Box::new(iter_a), Box::new(iter_b)),
                state,
            );
        }
    }
    if super::iter_comb::try_lower_iter_combinator(ctx, mir_fn, region, callee, args, dest, state)?
    {
        return Ok(());
    }
    if super::builtins::try_lower_subslice_index(ctx, mir_fn, region, callee, args, dest, state)? {
        return Ok(());
    }
    if method == "chars" && args.len() == 1 && callee.contains("str") {
        let zero = ctx.ci(region, ElemTy::U64, 0);
        let inner = if let Ok(buf_id) = resolve_operand_buf(&args[0], state) {
            (ctx.func.bufs[usize::from(buf_id)].elem_ty == ElemTy::U8).then(|| {
                let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
                MirVal::SliceIter(buf_id, zero, len, ElemTy::U8, zero, None, false)
            })
        } else if let Some(val) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) {
            match val {
                MirVal::Subslice(buf, start, len, ElemTy::U8) => {
                    Some(super::iter::subslice_to_slice_iter(
                        ctx.func,
                        region,
                        buf,
                        start,
                        len,
                        ElemTy::U8,
                        false,
                    ))
                }
                MirVal::ConstTable(ElemTy::U8, len, bytes)
                    if super::const_table::supports_const_table_get(
                        ElemTy::U8,
                        len,
                        bytes.len(),
                    ) =>
                {
                    Some(MirVal::ConstSliceIter(ElemTy::U8, len, bytes, zero, zero))
                }
                _ => None,
            }
        } else {
            None
        };
        if let Some(inner_iter) = inner {
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::CharsIter(Box::new(inner_iter)),
                state,
            );
        }
    }
    if ((callee.contains("IntoIterator") && callee.contains("into_iter"))
        || (callee.contains("slice") && matches!(method, "iter" | "iter_mut")))
        && args.len() == 1
    {
        let is_mut = method == "iter_mut"
            || matches!(
                mir_fn.locals.get(dest.local).map(|d| &d.ty),
                Some(super::super::MirTy::SliceIter(_, true))
            )
            || (callee.contains("IntoIterator") && operand_is_mut_ref(mir_fn, &args[0]));
        if let Some(val) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) {
            if matches!(
                val,
                MirVal::Range(_, _, _, _)
                    | MirVal::SliceIter(_, _, _, _, _, _, _)
                    | MirVal::ConstSliceIter(_, _, _, _, _)
                    | MirVal::SliceChunks(_, _, _, _, _, _, _)
                    | MirVal::EnumerateIter(_, _, _)
                    | MirVal::CharsIter(_)
                    | MirVal::CopiedIter(_)
                    | MirVal::ZipIter(_, _)
            ) {
                return write_place(ctx, mir_fn, region, dest, val, state);
            }
            if let MirVal::Subslice(buf, start, len, elem) = val {
                let iter_val = super::iter::subslice_to_slice_iter(
                    ctx.func, region, buf, start, len, elem, is_mut,
                );
                return write_place(ctx, mir_fn, region, dest, iter_val, state);
            }
            if let MirVal::ConstTable(elem, len, bytes) = val
                && super::const_table::supports_const_table_get(elem, len, bytes.len())
            {
                let zero = ctx.ci(region, ElemTy::U64, 0);
                return write_place(
                    ctx,
                    mir_fn,
                    region,
                    dest,
                    MirVal::ConstSliceIter(elem, len, bytes, zero, zero),
                    state,
                );
            }
        }
        if let Ok(buf_id) = resolve_operand_buf(&args[0], state) {
            let elem = ctx.func.bufs[usize::from(buf_id)].elem_ty;
            let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
            let zero = ctx.ci(region, ElemTy::U64, 0);
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::SliceIter(buf_id, zero, len, elem, zero, None, is_mut),
                state,
            );
        }
        if ctx.permissive {
            return emit_host_effect_call(ctx, mir_fn, region, callee, args, dest, state);
        }
        return Err(FrontendError::new("IntoIterator missing buf"));
    }
    if method == "next"
        && args.len() == 1
        && (callee.contains("Range")
            || callee.contains("slice::Iter")
            || callee.contains("slice::iter::Iter")
            || callee.contains("IterMut")
            || callee.contains("Enumerate")
            || callee.contains("ChunksExact")
            || callee.contains("Chunks")
            || callee.contains("Chars")
            || callee.contains("Copied")
            || callee.contains("Zip"))
    {
        if let Some(target) = resolve_iter_target(args, state)
            && let Some(cur_iter) = state.locals.get(target).and_then(|v| v.clone())
            && is_iter_val(&cur_iter)
        {
            let (next_iter, has_next, item_val) =
                step_iterator(ctx, region, cur_iter, callee, state)?;
            state.locals[target] = Some(next_iter);
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Option(has_next, Box::new(item_val)),
                state,
            );
        }
        if !ctx.permissive {
            return Err(FrontendError::new(format!(
                "unsupported Iterator::next `{callee}`"
            )));
        }
    }
    if matches!(method, "as_slice" | "as_str") && args.len() == 1 {
        if let Some(val) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state)
            && let Some(slice_val) = iter_as_slice_val(ctx.func, region, &val)
        {
            return write_place(ctx, mir_fn, region, dest, slice_val, state);
        }
    }

    if method == "get"
        && args.len() == 2
        && (callee.contains("slice") || callee.contains("::[") || callee.starts_with("<["))
    {
        if let Some((buf_id, start, len, elem)) =
            super::builtins::resolve_slice_descriptor(ctx, mir_fn, region, &args[0], state)
        {
            if let Ok(MirVal::Scalar(idx_node, ElemTy::U64)) =
                eval_operand_val(ctx, mir_fn, region, &args[1], state)
            {
                let (is_some, out_v) = if let Some(off) = start {
                    let abs_idx = ctx
                        .func
                        .push_node(region, ElemTy::U64, Op::Add(off, idx_node));
                    let in_b = ctx.cmp(region, crate::ir::CmpKind::Ult, idx_node, len);
                    let buf_len = crate::fe::buf_len_node(ctx.func, region, buf_id);
                    let (_, v) =
                        emit_checked_slice_get(ctx, region, buf_id, abs_idx, buf_len, elem, state);
                    (in_b, v)
                } else {
                    emit_checked_slice_get(ctx, region, buf_id, idx_node, len, elem, state)
                };
                return write_place(
                    ctx,
                    mir_fn,
                    region,
                    dest,
                    MirVal::Option(is_some, Box::new(MirVal::BorrowedScalar(out_v, elem))),
                    state,
                );
            }
        }
        if let Ok(MirVal::ConstTable(elem, len, bytes)) =
            eval_operand_val(ctx, mir_fn, region, &args[0], state)
            && let Ok(MirVal::Scalar(idx_node, _)) =
                eval_operand_val(ctx, mir_fn, region, &args[1], state)
            && let Some((is_some, out_v)) = super::const_table::emit_checked_const_table_get(
                ctx.func, region, elem, len, &bytes, idx_node,
            )
        {
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Option(is_some, Box::new(MirVal::BorrowedScalar(out_v, elem))),
                state,
            );
        }
    }
    if method == "as_bytes" && args.len() == 1 {
        if let Ok(ct @ MirVal::ConstTable(_, _, _)) =
            eval_operand_val(ctx, mir_fn, region, &args[0], state)
        {
            return write_place(ctx, mir_fn, region, dest, ct, state);
        }
    }
    if method == "is_empty" && args.len() == 1 {
        if let Some((_, _, len, _)) =
            super::builtins::resolve_slice_descriptor(ctx, mir_fn, region, &args[0], state)
        {
            let z = ctx.ci(region, ElemTy::U64, 0);
            let eq = ctx.cmp(region, crate::ir::CmpKind::Eq, len, z);
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(eq, ElemTy::Bool),
                state,
            );
        }
        if let Ok(MirVal::ConstTable(_, len, _)) =
            eval_operand_val(ctx, mir_fn, region, &args[0], state)
        {
            let empty = ctx
                .func
                .push_node(region, ElemTy::Bool, Op::ConstInt(i64::from(len == 0)));
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(empty, ElemTy::Bool),
                state,
            );
        }
    }
    if method == "len" && args.len() == 1 {
        if let Some((_, _, l, _)) =
            super::builtins::resolve_slice_descriptor(ctx, mir_fn, region, &args[0], state)
        {
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(l, ElemTy::U64),
                state,
            );
        }
        if let Some(val) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) {
            let l = match val {
                MirVal::ConstTable(_, len, _) => Some(ctx.ci(region, ElemTy::U64, len as i64)),
                MirVal::SliceMetaLen(n) => Some(ctx.ci(region, ElemTy::U64, n as i64)),
                MirVal::SliceIter(_, idx, len, _, _, _, _) => {
                    Some(remaining_len_node(ctx.func, region, idx, len))
                }
                MirVal::ConstSliceIter(_, len, _, idx, _) => {
                    let ln = ctx
                        .func
                        .push_node(region, ElemTy::U64, Op::ConstInt(len as i64));
                    Some(remaining_len_node(ctx.func, region, idx, ln))
                }
                _ => None,
            };
            if let Some(l) = l {
                return write_place(
                    ctx,
                    mir_fn,
                    region,
                    dest,
                    MirVal::Scalar(l, ElemTy::U64),
                    state,
                );
            }
        }
        if let Some(n) = super::iter::fixed_array_operand_len(mir_fn, &args[0]) {
            let l = ctx.ci(region, ElemTy::U64, n as i64);
            return write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(l, ElemTy::U64),
                state,
            );
        }
    }

    if super::adt::try_lower_adt_call(ctx, mir_fn, region, callee, args, dest, state)? {
        return Ok(());
    }
    if super::builtins::try_lower_builtin_call(ctx, mir_fn, region, callee, args, dest, state)? {
        return Ok(());
    }

    if ctx.call_depth < 4 && !ctx.active_fns.contains(callee) {
        if let Some(callee_idx) = resolve_callee_idx(ctx, mir_fn, callee, method) {
            let callee_fn = &ctx.mir_fns[callee_idx];
            if callee_fn.blocks.len() <= 24 {
                let mut callee_locals: Vec<Option<MirVal>> = vec![None; callee_fn.locals.len()];
                let mut callee_local_bufs = BTreeMap::new();
                for (i, arg) in args.iter().enumerate() {
                    if i + 1 >= callee_locals.len() {
                        break;
                    }
                    if let Ok(buf_id) = resolve_operand_buf(arg, state) {
                        callee_local_bufs.insert(i + 1, buf_id);
                        callee_locals[i + 1] = Some(MirVal::Buf(buf_id));
                        continue;
                    }
                    let arg_val = eval_operand_val(ctx, mir_fn, region, arg, state)?;
                    let mapped = match arg_val {
                        MirVal::Buf(buf_id) => {
                            callee_local_bufs.insert(i + 1, buf_id);
                            MirVal::Buf(buf_id)
                        }
                        MirVal::Ref(target) => {
                            if let Some(&buf_id) = state.local_bufs.get(&target) {
                                callee_local_bufs.insert(i + 1, buf_id);
                                MirVal::Buf(buf_id)
                            } else {
                                match state.locals.get(target).and_then(|v| v.as_ref()) {
                                    Some(MirVal::Scalar(n, ty)) => MirVal::BorrowedScalar(*n, *ty),
                                    Some(other) => other.clone(),
                                    None => MirVal::Unit,
                                }
                            }
                        }
                        other => other,
                    };
                    callee_locals[i + 1] = Some(mapped);
                }
                let mut callee_state = LowerState {
                    locals: callee_locals,
                    mem: state.mem,
                    local_bufs: callee_local_bufs,
                    storage_live: BTreeSet::new(),
                    div_assert: state.div_assert,
                    shift_assert: state.shift_assert,
                    branch_guard: state.branch_guard,
                    nonzero_guards: BTreeMap::new(),
                };
                let (callee_loops, callee_ipdom, callee_preds) = analyze_cfg(&callee_fn.blocks);
                let mut next_active = ctx.active_fns.clone();
                next_active.insert(callee.to_owned());
                let mut sub_ctx = MirCtx {
                    mir_fns: ctx.mir_fns,
                    fn_index: ctx.fn_index,
                    func: ctx.func,
                    loops: callee_loops,
                    ipdom: callee_ipdom,
                    preds_count: callee_preds,
                    permissive: ctx.permissive,
                    call_depth: ctx.call_depth + 1,
                    cfg_depth: ctx.cfg_depth,
                    cfg_steps: ctx.cfg_steps,
                    in_loop_body: ctx.in_loop_body,
                    active_fns: next_active,
                };
                let inline_res = lower_cfg_segment(
                    &mut sub_ctx,
                    callee_fn,
                    region,
                    0,
                    &BTreeSet::new(),
                    None,
                    &mut callee_state,
                );
                ctx.cfg_steps = sub_ctx.cfg_steps;
                match inline_res {
                    Ok(_) => {
                        state.mem = callee_state.mem;
                        let ret = callee_state.locals[0].clone().unwrap_or(MirVal::Unit);
                        return write_place(ctx, mir_fn, region, dest, ret, state);
                    }
                    Err(e) if !ctx.permissive => return Err(e),
                    Err(_) => {}
                }
            }
        }
    }

    if ctx.permissive {
        return emit_host_effect_call(ctx, mir_fn, region, callee, args, dest, state);
    }

    Err(FrontendError::new(format!(
        "unsupported MIR call `{callee}`"
    )))
}

fn resolve_callee_idx(
    ctx: &MirCtx<'_>,
    mir_fn: &MirFn,
    callee: &str,
    method: &str,
) -> Option<usize> {
    if let Some(&idx) = ctx
        .fn_index
        .get(callee)
        .or_else(|| ctx.fn_index.get(method))
    {
        return Some(idx);
    }
    let ty_hint = extract_callee_type_hint(callee);
    let caller_mod = mir_fn
        .name
        .split("<impl")
        .next()
        .unwrap_or("")
        .trim_end_matches("::");
    let suffix = format!("::{method}");
    let mut matches: Vec<(bool, usize)> = Vec::new();
    for (idx, cand) in ctx.mir_fns.iter().enumerate() {
        if cand.name != method && !cand.name.ends_with(&suffix) {
            continue;
        }
        if let Some(ty) = ty_hint {
            let ret_matches = cand
                .locals
                .first()
                .is_some_and(|d| raw_ty_matches_ident(&d.raw_ty, ty));
            let self_matches = cand
                .locals
                .get(1)
                .is_some_and(|d| raw_ty_matches_ident(&d.raw_ty, ty));
            let name_matches = cand.name.contains(&format!("<{ty} "))
                || cand.name.contains(&format!("<{ty}>"))
                || cand.name.contains(&format!("::{ty}::"));
            if !ret_matches && !self_matches && !name_matches {
                continue;
            }
        } else if callee.contains("::") {
            let seg = callee.trim_start_matches("crate::");
            if !cand.name.ends_with(seg) {
                continue;
            }
        }
        let same_mod = !caller_mod.is_empty() && cand.name.starts_with(caller_mod);
        matches.push((same_mod, idx));
    }
    if matches.len() == 1 {
        return Some(matches[0].1);
    }
    let scoped: Vec<usize> = matches
        .iter()
        .filter(|(same, _)| *same)
        .map(|(_, i)| *i)
        .collect();
    (scoped.len() == 1).then(|| scoped[0])
}

fn extract_callee_type_hint(callee: &str) -> Option<&str> {
    if let Some(rest) = callee.strip_prefix('<') {
        let head = rest.split(" as ").next()?.trim();
        let clean = head
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .split('<')
            .next()?
            .trim();
        let ident = clean.rsplit("::").next()?.trim();
        return ident
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
            .then_some(ident);
    }
    let prefix = callee.rsplit_once("::")?.0;
    let clean = prefix.split("::<").next().unwrap_or(prefix).trim();
    let ident = clean.rsplit("::").next()?.trim();
    ident
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_uppercase())
        .then_some(ident)
}

fn raw_ty_matches_ident(raw: &str, ident: &str) -> bool {
    let mut s = raw.trim();
    while let Some(rest) = s
        .strip_prefix('&')
        .or_else(|| s.strip_prefix("*const "))
        .or_else(|| s.strip_prefix("*mut "))
    {
        s = rest.trim_start();
        if let Some(after_lt) = s.strip_prefix('\'') {
            s = after_lt
                .split_once(char::is_whitespace)
                .map_or("", |(_, r)| r)
                .trim_start();
        }
        s = s.strip_prefix("mut ").unwrap_or(s).trim_start();
    }
    let base = s.split('<').next().unwrap_or(s).trim();
    base == ident || base.rsplit("::").next() == Some(ident)
}

pub(super) fn is_iter_val(val: &MirVal) -> bool {
    match val {
        MirVal::Range(_, _, _, _)
        | MirVal::SliceIter(_, _, _, _, _, _, _)
        | MirVal::ConstSliceIter(_, _, _, _, _)
        | MirVal::SliceChunks(_, _, _, _, _, _, _)
        | MirVal::CharsIter(_) => true,
        MirVal::EnumerateIter(_, _, _) | MirVal::CopiedIter(_) | MirVal::ZipIter(_, _) => true,
        _ => false,
    }
}

fn operand_is_mut_ref(mir_fn: &MirFn, op: &MirOperand) -> bool {
    match op {
        MirOperand::Copy(p) | MirOperand::Move(p) => matches!(
            mir_fn.locals.get(p.local).map(|d| &d.ty),
            Some(super::super::MirTy::Ref(true, ..) | super::super::MirTy::SliceIter(_, true))
        ),
        _ => false,
    }
}

fn eval_as_iter_val(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    state: &mut LowerState,
) -> Option<MirVal> {
    let is_mut = operand_is_mut_ref(mir_fn, op);
    if let Ok(buf_id) = resolve_operand_buf(op, state) {
        let elem = ctx.func.bufs[usize::from(buf_id)].elem_ty;
        let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
        let zero = ctx.ci(region, ElemTy::U64, 0);
        return Some(MirVal::SliceIter(
            buf_id, zero, len, elem, zero, None, is_mut,
        ));
    }
    let val = eval_deref_arg_opt(ctx, mir_fn, region, op, state)?;
    if is_iter_val(&val) {
        return Some(val);
    }
    match val {
        MirVal::Subslice(buf, start, len, elem) => Some(super::iter::subslice_to_slice_iter(
            ctx.func, region, buf, start, len, elem, is_mut,
        )),
        MirVal::ConstTable(elem, len, bytes)
            if super::const_table::supports_const_table_get(elem, len, bytes.len()) =>
        {
            let zero = ctx.ci(region, ElemTy::U64, 0);
            Some(MirVal::ConstSliceIter(elem, len, bytes, zero, zero))
        }
        _ => None,
    }
}
