//! `Op::HostEffect` lowering and typed opaque-value construction for MIR places and calls.

use super::FnEmit;
use crate::ir::host_effect::{
    MIR_DROP, MIR_OPAQUE_TOP_ADT, MIR_OPAQUE_TOP_BORROWED, MIR_OPAQUE_TOP_OPTION,
    MIR_OPAQUE_TOP_RANGE_CUR, MIR_OPAQUE_TOP_RANGE_END, MIR_OPAQUE_TOP_SCALAR, fnv1a_u16,
};
use crate::ir::{ElemTy, Function, NodeId, Op, RegionId};

use super::super::{MirFn, MirOperand, MirPlace, MirTy};
use super::eval::eval_operand_val;
use super::place::{resolve_operand_buf, write_place};
use super::{LowerState, MirCtx, MirFnIndex, MirVal};
use crate::fe::FrontendError;

pub(super) fn collect_mir_val_args(val: &MirVal) -> Vec<NodeId> {
    let mut nodes = Vec::new();
    val.collect_nodes(&mut nodes);
    nodes
        .into_iter()
        .filter(|(_, ty)| !ty.is_float())
        .take(4)
        .map(|(nid, _)| nid)
        .collect()
}

pub(super) fn emit_opaque_proj(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    cur: &MirVal,
    op_tag: u16,
    state: &mut LowerState,
) -> MirVal {
    let args = collect_mir_val_args(cur);
    let out = emit_host_val_and_barrier(ctx, region, ElemTy::I64, op_tag, args, state);
    MirVal::Scalar(out, ElemTy::I64)
}

pub(super) fn opaque_top_val_for_ty(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    ty: Option<&MirTy>,
    state: &mut LowerState,
) -> MirVal {
    build_host_val_for_ty(ctx, region, ty, None, &mut None, state)
}

fn build_host_val_for_ty(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    ty: Option<&MirTy>,
    call_tag: Option<u16>,
    pending_args: &mut Option<Vec<NodeId>>,
    state: &mut LowerState,
) -> MirVal {
    let take_args = |pending: &mut Option<Vec<NodeId>>| -> Vec<NodeId> {
        if call_tag.is_some() {
            pending.take().unwrap_or_default()
        } else {
            Vec::new()
        }
    };
    let tag_or = |default_tag: u16| call_tag.unwrap_or(default_tag);
    match ty {
        Some(MirTy::Unit) => MirVal::Unit,
        Some(MirTy::Scalar(e) | MirTy::NonZero(e)) => {
            let args = take_args(pending_args);
            let id = emit_host_val_and_barrier(
                ctx,
                region,
                *e,
                tag_or(MIR_OPAQUE_TOP_SCALAR),
                args,
                state,
            );
            MirVal::Scalar(id, *e)
        }
        Some(MirTy::Tuple(items)) => MirVal::Tuple(
            items
                .iter()
                .map(|t| build_host_val_for_ty(ctx, region, Some(t), call_tag, pending_args, state))
                .collect(),
        ),
        Some(MirTy::OptionTy(inner)) => {
            let args = take_args(pending_args);
            let flag = emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::Bool,
                tag_or(MIR_OPAQUE_TOP_OPTION),
                args,
                state,
            );
            let payload =
                build_host_val_for_ty(ctx, region, Some(inner), call_tag, pending_args, state);
            MirVal::Option(flag, Box::new(payload))
        }
        Some(MirTy::Either(v0, v1)) => {
            let args = take_args(pending_args);
            let disc = emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::I64,
                tag_or(MIR_OPAQUE_TOP_ADT),
                args,
                state,
            );
            let val0 = build_host_val_for_ty(ctx, region, Some(v0), call_tag, pending_args, state);
            let val1 = build_host_val_for_ty(ctx, region, Some(v1), call_tag, pending_args, state);
            MirVal::Either(disc, Box::new(val0), Box::new(val1))
        }
        Some(MirTy::PtrTo(false, inner)) if matches!(**inner, MirTy::Scalar(_)) => {
            let MirTy::Scalar(e) = **inner else {
                unreachable!()
            };
            let args = take_args(pending_args);
            let id = emit_host_val_and_barrier(
                ctx,
                region,
                e,
                tag_or(MIR_OPAQUE_TOP_BORROWED),
                args,
                state,
            );
            MirVal::BorrowedScalar(id, e)
        }
        Some(MirTy::PtrTo(_, inner)) => MirVal::PtrBox(Box::new(build_host_val_for_ty(
            ctx,
            region,
            Some(inner),
            call_tag,
            pending_args,
            state,
        ))),
        Some(MirTy::Range(e)) => {
            let args = take_args(pending_args);
            let cur = emit_host_val_and_barrier(
                ctx,
                region,
                *e,
                tag_or(MIR_OPAQUE_TOP_RANGE_CUR),
                args,
                state,
            );
            let end = emit_host_val_and_barrier(
                ctx,
                region,
                *e,
                tag_or(MIR_OPAQUE_TOP_RANGE_END),
                Vec::new(),
                state,
            );
            MirVal::Range(cur, end, *e, cur)
        }
        Some(MirTy::Ref(_, _, None, true) | MirTy::NonScalarRef(_, None, true)) => {
            let args = take_args(pending_args);
            let id = emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::U64,
                tag_or(MIR_OPAQUE_TOP_ADT),
                args,
                state,
            );
            MirVal::OpaqueSliceLen(id)
        }
        Some(MirTy::Ref(_, _, Some(n), false) | MirTy::NonScalarRef(_, Some(n), false)) => {
            if let Some(args) = call_tag.and_then(|_| pending_args.take()) {
                let _ = ctx.hfx(region, &mut state.mem, tag_or(MIR_OPAQUE_TOP_ADT), args);
            }
            MirVal::SliceMetaLen(*n)
        }
        _ => {
            let args = take_args(pending_args);
            let id = emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::I64,
                tag_or(MIR_OPAQUE_TOP_ADT),
                args,
                state,
            );
            MirVal::Scalar(id, ElemTy::I64)
        }
    }
}

pub(super) fn is_elidable_non_drop(
    mir_fn: &MirFn,
    place: &MirPlace,
    state: &LowerState,
    in_loop: bool,
) -> bool {
    if !place.projs.is_empty() {
        return false;
    }
    let Some(decl) = mir_fn.locals.get(place.local) else {
        return false;
    };
    if !is_provably_non_drop_raw_ty(decl.raw_ty.trim(), 0) {
        return false;
    }
    in_loop || is_ref_slice_iter_or_const_local(state, place.local, decl)
}

fn is_ref_slice_iter_or_const_local(
    state: &LowerState,
    local: usize,
    decl: &super::super::MirLocalDecl,
) -> bool {
    if state.local_bufs.contains_key(&local)
        || matches!(
            decl.ty,
            MirTy::Ref(_, _, _, _)
                | MirTy::NonScalarRef(_, _, _)
                | MirTy::PtrTo(_, _)
                | MirTy::SliceIter(..)
                | MirTy::Range(..)
        )
    {
        return true;
    }
    if matches!(
        state.locals.get(local).and_then(|v| v.as_ref()),
        Some(
            MirVal::Ref(_)
                | MirVal::PtrBox(_)
                | MirVal::Buf(_)
                | MirVal::Subslice(_, _, _, _)
                | MirVal::ConstTable(_, _, _)
                | MirVal::SliceMetaLen(_)
                | MirVal::OpaqueSliceLen(_)
                | MirVal::SliceIter(_, _, _, _, _, _, _)
                | MirVal::MutSliceElem { .. }
                | MirVal::ConstSliceIter(_, _, _, _, _)
                | MirVal::CharsIter(_)
                | MirVal::SliceChunks(_, _, _, _, _, _, _)
                | MirVal::EnumerateIter(_, _, _)
                | MirVal::CopiedIter(_)
                | MirVal::ZipIter(_, _)
                | MirVal::FilterIter(_, _, _, _)
                | MirVal::Range(_, _, _, _)
                | MirVal::RangeTo(_, _)
                | MirVal::RangeFrom(_, _)
        )
    ) {
        return true;
    }
    let raw = decl.raw_ty.trim();
    raw.starts_with('&')
        || raw.starts_with('*')
        || raw.contains("slice::Iter")
        || raw.contains("Enumerate<")
        || raw.contains("Copied<")
        || raw.contains("Zip<")
        || raw.contains("Filter<")
        || raw.contains("str::Bytes")
        || raw.contains("Range<")
        || raw.contains("Chars<")
}

fn is_provably_non_drop_raw_ty(raw: &str, depth: usize) -> bool {
    if depth >= 8 {
        return false;
    }
    let s = raw.trim();
    if s.is_empty() {
        return false;
    }
    if s.starts_with('&') || s.starts_with("*const ") || s.starts_with("*mut ") {
        return true;
    }
    if matches!(
        s,
        "()" | "bool"
            | "char"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f32"
            | "f64"
            | "!"
    ) || s.contains("::NonZero")
    {
        return true;
    }
    if let Some(inner) = s.strip_prefix('[').and_then(|r| r.strip_suffix(']'))
        && let Some((elem_s, _)) = inner.rsplit_once(';')
    {
        return is_provably_non_drop_raw_ty(elem_s, depth + 1);
    }
    if let Some(inner) = s.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        return super::super::parse_place::split_top_level_commas(inner)
            .into_iter()
            .all(|part| is_provably_non_drop_raw_ty(part, depth + 1));
    }
    if s.starts_with("std::slice::Iter")
        || s.starts_with("core::slice::Iter")
        || s.starts_with("std::str::Chars")
        || s.starts_with("core::str::Chars")
        || s.starts_with("std::str::Bytes")
        || s.starts_with("core::str::Bytes")
    {
        return true;
    }
    for prefix in [
        "std::ops::Range<",
        "core::ops::Range<",
        "std::ops::RangeTo<",
        "core::ops::RangeTo<",
        "std::ops::RangeFrom<",
        "core::ops::RangeFrom<",
        "std::ops::RangeInclusive<",
        "core::ops::RangeInclusive<",
        "std::iter::Enumerate<",
        "core::iter::Enumerate<",
        "std::iter::Copied<",
        "core::iter::Copied<",
        "std::option::Option<",
        "core::option::Option<",
    ] {
        if let Some(inner) = s.strip_prefix(prefix).and_then(|r| r.strip_suffix('>')) {
            return is_provably_non_drop_raw_ty(inner, depth + 1);
        }
    }
    for prefix in [
        "std::iter::Zip<",
        "core::iter::Zip<",
        "std::iter::Filter<",
        "core::iter::Filter<",
        "std::result::Result<",
        "core::result::Result<",
    ] {
        if let Some(inner) = s.strip_prefix(prefix).and_then(|r| r.strip_suffix('>')) {
            let parts = super::super::parse_place::split_top_level_commas(inner);
            return !parts.is_empty()
                && parts
                    .into_iter()
                    .all(|p| is_provably_non_drop_raw_ty(p, depth + 1));
        }
    }
    false
}

pub(super) fn emit_host_effect_drop(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    place: &MirPlace,
    state: &mut LowerState,
) {
    let mut args = if let Some(Some(v)) = state.locals.get(place.local) {
        collect_mir_val_args(v)
    } else {
        Vec::new()
    };
    if let Some(&buf_id) = state.local_bufs.get(&place.local) {
        args.push(ctx.op(region, ElemTy::Ptr, Op::BufPtr(buf_id)));
    }
    let _ = ctx.hfx(region, &mut state.mem, MIR_DROP, args);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MirCallPurity {
    ModuleLocalPure,
    ImpureHostEffect,
}

fn is_external_std_or_sys_path(callee: &str) -> bool {
    let c = callee.trim();
    c.starts_with("core::")
        || c.starts_with("std::")
        || c.starts_with("alloc::")
        || c.starts_with("libc::")
        || c.contains("<core::")
        || c.contains("<std::")
        || c.contains("<alloc::")
        || c.contains("<libc::")
}

fn has_impure_host_segment(callee: &str) -> bool {
    let c = callee.trim();
    let base = match c.rsplit_once("::<") {
        Some((head, tail)) if tail.ends_with('>') => head,
        _ => c,
    };
    base.split("::").any(|seg| {
        matches!(
            seg,
            "println"
                | "eprintln"
                | "print"
                | "eprint"
                | "_print"
                | "_eprint"
                | "panic"
                | "begin_panic"
                | "panic_fmt"
                | "drop_in_place"
        )
    })
}

fn is_impure_host_callee(callee: &str) -> bool {
    let c = callee.trim();
    if c.is_empty() {
        return true;
    }
    const PATH_MARKERS: [&str; 20] = [
        "std::io::",
        "std::fs::",
        "std::net::",
        "std::env::",
        "std::process::",
        "std::thread::",
        "std::sync::",
        "std::alloc::",
        "std::panicking::",
        "std::ffi::",
        "std::mem::drop",
        "core::panicking::",
        "core::intrinsics::",
        "core::sync::",
        "::atomic::",
        "core::ffi::",
        "core::mem::drop",
        "alloc::",
        "libc::",
        "UnsafeCell",
    ];
    PATH_MARKERS.iter().any(|m| c.contains(m)) || has_impure_host_segment(c)
}

pub(super) fn classify_mir_call_purity(
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    mir_fn: &MirFn,
    fn_index: &MirFnIndex<'_>,
) -> MirCallPurity {
    let has_impure_ty = |local: usize| {
        mir_fn.locals.get(local).is_some_and(|d| {
            let r = d.raw_ty.trim();
            r.starts_with("*const ") || r.starts_with("*mut ") || r.contains("UnsafeCell")
        })
    };
    if has_impure_ty(dest.local) {
        return MirCallPurity::ImpureHostEffect;
    }
    for a in args {
        if let MirOperand::Copy(p) | MirOperand::Move(p) = a
            && has_impure_ty(p.local)
        {
            return MirCallPurity::ImpureHostEffect;
        }
    }
    let c = callee.trim();
    if c.is_empty() || c.contains("UnsafeCell") {
        return MirCallPurity::ImpureHostEffect;
    }
    let method = super::iter::mir_callee_method(c);
    let in_module = fn_index.by_name.contains_key(c)
        || (!is_external_std_or_sys_path(c)
            && (fn_index.by_name.contains_key(method) || fn_index.methods.contains(method)));
    if in_module {
        return MirCallPurity::ModuleLocalPure;
    }
    if is_impure_host_callee(c) {
        MirCallPurity::ImpureHostEffect
    } else if !c.contains("::") {
        MirCallPurity::ModuleLocalPure
    } else {
        MirCallPurity::ImpureHostEffect
    }
}

pub(super) fn emit_host_effect_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let mut fx_args = Vec::with_capacity(args.len());
    let purity = classify_mir_call_purity(callee, args, dest, mir_fn, ctx.fn_index);
    let preserve_all_scalars = purity == MirCallPurity::ModuleLocalPure;
    for a in args {
        if let Ok(buf_id) = resolve_operand_buf(a, state) {
            fx_args.push(ctx.op(region, ElemTy::Ptr, Op::BufPtr(buf_id)));
            continue;
        }
        if let Ok(val) = eval_operand_val(ctx, mir_fn, region, a, state) {
            match val {
                MirVal::ConstTable(_, len, ref bytes) => {
                    fx_args.extend(super::const_table::const_table_host_args(
                        ctx.func, region, len, bytes,
                    ));
                }
                _ => {
                    let mut nodes = Vec::new();
                    val.collect_nodes(&mut nodes);
                    if preserve_all_scalars {
                        for (nid, _) in nodes {
                            fx_args.push(nid);
                        }
                    } else {
                        for (nid, _) in nodes.into_iter().filter(|(_, ty)| !ty.is_float()).take(2) {
                            fx_args.push(nid);
                        }
                    }
                }
            }
        }
    }
    let op_tag = fnv1a_u16(callee);
    let ret_ty = mir_fn.locals.get(dest.local).map(|d| &d.ty);
    let mut pending_args = Some(fx_args);
    let ret_val =
        build_host_val_for_ty(ctx, region, ret_ty, Some(op_tag), &mut pending_args, state);
    if let Some(leftover_args) = pending_args.take() {
        let _ = ctx.hfx(region, &mut state.mem, op_tag, leftover_args);
    }
    write_place(ctx, mir_fn, region, dest, ret_val, state)
}

pub(super) fn emit_host_val_and_barrier(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    ty: ElemTy,
    op_tag: u16,
    args: Vec<NodeId>,
    state: &mut LowerState,
) -> NodeId {
    emit_host_val_and_barrier_raw(ctx.func, region, ty, op_tag, args, &mut state.mem)
}

pub(super) fn emit_host_val_and_barrier_raw(
    func: &mut Function,
    region: RegionId,
    ty: ElemTy,
    op_tag: u16,
    args: Vec<NodeId>,
    mem: &mut NodeId,
) -> NodeId {
    func.hfx_val(region, mem, ty, op_tag, args)
}
