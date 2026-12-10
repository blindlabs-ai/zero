//! Pure MIR lowering for `str::bytes`, ASCII scalar ops, `RangeInclusive::contains`,
//! and free/const `fn` or builtin ASCII predicates.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::cfg::analyze_cfg;
use super::super::{MirFn, MirOperand, MirPlace, MirTy};
use super::FnEmit;
use super::const_table::{RANGE_INCLUSIVE_SENTINEL_LEN, decode_le_scalar};
use super::eval::eval_operand_node;
use super::iter::{eval_deref_arg_opt, mir_callee_method};
use super::iter_comb::extract_closure_tag;
use super::place::{resolve_operand_buf, write_place};
use super::place_call::resolve_callee_idx;
use super::shape::default_val_for_ty;
use super::{LowerState, MirCtx, MirVal, lower_cfg_segment};
use crate::fe::FrontendError;

#[derive(Clone, Copy)]
pub(super) enum PredTarget<'a> {
    MirFn { idx: usize, has_closure_env: bool },
    BuiltinAscii { method: &'a str, ty: ElemTy },
}

pub(super) fn intern_ascii_pred_method(method: &str) -> Option<&'static str> {
    Some(match method {
        "is_ascii" => "is_ascii",
        "is_ascii_digit" => "is_ascii_digit",
        "is_ascii_lowercase" => "is_ascii_lowercase",
        "is_ascii_uppercase" => "is_ascii_uppercase",
        "is_ascii_alphabetic" => "is_ascii_alphabetic",
        "is_ascii_alphanumeric" => "is_ascii_alphanumeric",
        "is_ascii_hexdigit" => "is_ascii_hexdigit",
        "is_ascii_whitespace" => "is_ascii_whitespace",
        "is_ascii_control" => "is_ascii_control",
        "is_ascii_graphic" => "is_ascii_graphic",
        "is_ascii_punctuation" => "is_ascii_punctuation",
        _ => return None,
    })
}

pub(super) fn resolve_str_byte_iter(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    arg: &MirOperand,
    state: &mut LowerState,
) -> Option<MirVal> {
    let zero = ctx.ci(region, ElemTy::U64, 0);
    if let Ok(buf_id) = resolve_operand_buf(arg, state) {
        return (ctx.func.bufs[usize::from(buf_id)].elem_ty == ElemTy::U8).then(|| {
            let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
            MirVal::SliceIter(buf_id, zero, len, ElemTy::U8, zero, None, false)
        });
    }
    let val = eval_deref_arg_opt(ctx, mir_fn, region, arg, state)?;
    match val {
        MirVal::Buf(buf_id) if ctx.func.bufs[usize::from(buf_id)].elem_ty == ElemTy::U8 => {
            let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
            Some(MirVal::SliceIter(
                buf_id,
                zero,
                len,
                ElemTy::U8,
                zero,
                None,
                false,
            ))
        }
        MirVal::Subslice(buf, start, len, ElemTy::U8) => Some(super::iter::subslice_to_slice_iter(
            ctx.func,
            region,
            buf,
            start,
            len,
            ElemTy::U8,
            false,
        )),
        MirVal::ConstTable(ElemTy::U8, len, bytes)
            if super::const_table::supports_const_table_get(ElemTy::U8, len, bytes.len()) =>
        {
            Some(MirVal::ConstSliceIter(ElemTy::U8, len, bytes, zero, zero))
        }
        _ => None,
    }
}

fn eval_deref_scalar(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    state: &mut LowerState,
) -> Option<(NodeId, ElemTy)> {
    let val = eval_deref_arg_opt(ctx, mir_fn, region, op, state)?;
    match val {
        MirVal::Scalar(n, ty)
        | MirVal::BorrowedScalar(n, ty)
        | MirVal::MutSliceElem {
            val: n, elem: ty, ..
        } => Some((n, ty)),
        MirVal::ConstTable(ty, 1, bytes) => {
            let s = decode_le_scalar(&bytes, 0, ty)?;
            Some((ctx.ci(region, ty, s), ty))
        }
        _ => None,
    }
}

fn cmp_inclusive_range(
    func: &mut Function,
    region: RegionId,
    val: NodeId,
    lo: NodeId,
    hi: NodeId,
    ty: ElemTy,
) -> NodeId {
    let u = ty.is_unsigned();
    let ge = func.cmp(region, if u { CmpKind::Uge } else { CmpKind::Ge }, val, lo);
    let le = func.cmp(region, if u { CmpKind::Ule } else { CmpKind::Le }, val, hi);
    func.op(region, ElemTy::Bool, Op::BitAnd(ge, le))
}

fn emit_ascii_bytes_membership(
    func: &mut Function,
    region: RegionId,
    val: NodeId,
    ty: ElemTy,
    bytes: &[u8],
) -> NodeId {
    if bytes.is_empty() {
        return func.ci(region, ElemTy::Bool, 0);
    }
    let mut sorted = bytes.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut intervals: Vec<(u8, u8)> = Vec::new();
    for b in sorted {
        match intervals.last_mut() {
            Some((_, hi)) if *hi + 1 == b => *hi = b,
            _ => intervals.push((b, b)),
        }
    }
    let mut acc: Option<NodeId> = None;
    for (lo, hi) in intervals {
        let term = if lo == hi {
            let kn = func.ci(region, ty, i64::from(lo));
            func.cmp(region, CmpKind::Eq, val, kn)
        } else {
            cmp_const_range(func, region, val, ty, i64::from(lo), i64::from(hi))
        };
        acc = Some(match acc {
            None => term,
            Some(prev) => func.op(region, ElemTy::Bool, Op::BitOr(prev, term)),
        });
    }
    acc.unwrap_or_else(|| func.ci(region, ElemTy::Bool, 0))
}

fn cmp_const_range(
    func: &mut Function,
    region: RegionId,
    val: NodeId,
    ty: ElemTy,
    lo: i64,
    hi: i64,
) -> NodeId {
    let lo_n = func.ci(region, ty, lo);
    let hi_n = func.ci(region, ty, hi);
    cmp_inclusive_range(func, region, val, lo_n, hi_n, ty)
}

fn emit_ascii_case_map(
    func: &mut Function,
    region: RegionId,
    val: NodeId,
    ty: ElemTy,
    to_lower: bool,
) -> NodeId {
    let (lo, hi) = if to_lower { (65, 90) } else { (97, 122) };
    let in_rng = cmp_const_range(func, region, val, ty, lo, hi);
    let mapped = if to_lower {
        let bit = func.ci(region, ty, 0x20);
        func.op(region, ty, Op::BitOr(val, bit))
    } else {
        let mask = if ty == ElemTy::U8 {
            0xDF
        } else {
            0xFFFF_FFDFu32 as i64
        };
        let m = func.ci(region, ty, mask);
        func.op(region, ty, Op::BitAnd(val, m))
    };
    func.op(
        region,
        ty,
        Op::Select {
            cond: in_rng,
            t_val: mapped,
            f_val: val,
        },
    )
}

pub(super) fn emit_ascii_pred(
    func: &mut Function,
    region: RegionId,
    val: NodeId,
    ty: ElemTy,
    method: &str,
) -> Option<NodeId> {
    let or_nodes =
        |f: &mut Function, a: NodeId, b: NodeId| f.op(region, ElemTy::Bool, Op::BitOr(a, b));
    let eq_c = |f: &mut Function, c: i64| {
        let k = f.ci(region, ty, c);
        f.cmp(region, CmpKind::Eq, val, k)
    };
    Some(match method {
        "is_ascii" => {
            let lim = func.ci(region, ty, 0x7F);
            func.cmp(region, CmpKind::Ule, val, lim)
        }
        "is_ascii_digit" => cmp_const_range(func, region, val, ty, 48, 57),
        "is_ascii_lowercase" => cmp_const_range(func, region, val, ty, 97, 122),
        "is_ascii_uppercase" => cmp_const_range(func, region, val, ty, 65, 90),
        "is_ascii_alphabetic" => {
            let up = cmp_const_range(func, region, val, ty, 65, 90);
            let lo = cmp_const_range(func, region, val, ty, 97, 122);
            or_nodes(func, up, lo)
        }
        "is_ascii_alphanumeric" => {
            let up = cmp_const_range(func, region, val, ty, 65, 90);
            let lo = cmp_const_range(func, region, val, ty, 97, 122);
            let dg = cmp_const_range(func, region, val, ty, 48, 57);
            let ab = or_nodes(func, up, lo);
            or_nodes(func, ab, dg)
        }
        "is_ascii_hexdigit" => {
            let dg = cmp_const_range(func, region, val, ty, 48, 57);
            let up = cmp_const_range(func, region, val, ty, 65, 70);
            let lo = cmp_const_range(func, region, val, ty, 97, 102);
            let du = or_nodes(func, dg, up);
            or_nodes(func, du, lo)
        }
        "is_ascii_whitespace" => {
            let sp = eq_c(func, 32);
            let tb = eq_c(func, 9);
            let lf = eq_c(func, 10);
            let ff = eq_c(func, 12);
            let cr = eq_c(func, 13);
            let a = or_nodes(func, sp, tb);
            let b = or_nodes(func, lf, ff);
            let ab = or_nodes(func, a, b);
            or_nodes(func, ab, cr)
        }
        "is_ascii_control" => {
            let lo = cmp_const_range(func, region, val, ty, 0, 31);
            let del = eq_c(func, 127);
            or_nodes(func, lo, del)
        }
        "is_ascii_graphic" => cmp_const_range(func, region, val, ty, 33, 126),
        "is_ascii_punctuation" => {
            let r1 = cmp_const_range(func, region, val, ty, 33, 47);
            let r2 = cmp_const_range(func, region, val, ty, 58, 64);
            let r3 = cmp_const_range(func, region, val, ty, 91, 96);
            let r4 = cmp_const_range(func, region, val, ty, 123, 126);
            let a = or_nodes(func, r1, r2);
            let b = or_nodes(func, r3, r4);
            or_nodes(func, a, b)
        }
        _ => return None,
    })
}

pub(super) fn try_lower_str_or_ascii_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let method = mir_callee_method(callee);
    if callee.contains("RangeInclusive") && method == "new" && args.len() == 2 {
        let lo = eval_operand_node(ctx, mir_fn, region, &args[0], state)?;
        let hi = eval_operand_node(ctx, mir_fn, region, &args[1], state)?;
        let ty = ctx.func.nodes[lo].ty;
        let out = MirVal::Tuple(vec![MirVal::Scalar(lo, ty), MirVal::Scalar(hi, ty)]);
        write_place(ctx, mir_fn, region, dest, out, state)?;
        return Ok(true);
    }
    if callee.contains("RangeInclusive") && method == "contains" && args.len() == 2 {
        let Some(rng) = eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let Some((val_n, val_ty)) = eval_deref_scalar(ctx, mir_fn, region, &args[1], state) else {
            return Ok(false);
        };
        let (lo_n, hi_n, rng_ty) = match rng {
            MirVal::Tuple(items) if items.len() == 2 => {
                let (MirVal::Scalar(lo, lt), MirVal::Scalar(hi, _)) = (&items[0], &items[1]) else {
                    return Ok(false);
                };
                (*lo, *hi, *lt)
            }
            MirVal::ConstTable(ty, len, bytes) if len == RANGE_INCLUSIVE_SENTINEL_LEN => {
                let Some(lo) = decode_le_scalar(&bytes, 0, ty) else {
                    return Ok(false);
                };
                let Some(hi) = decode_le_scalar(&bytes, 1, ty) else {
                    return Ok(false);
                };
                (ctx.ci(region, ty, lo), ctx.ci(region, ty, hi), ty)
            }
            _ => return Ok(false),
        };
        if rng_ty != val_ty {
            return Ok(false);
        }
        let pred = cmp_inclusive_range(ctx.func, region, val_n, lo_n, hi_n, val_ty);
        write_place(
            ctx,
            mir_fn,
            region,
            dest,
            MirVal::Scalar(pred, ElemTy::Bool),
            state,
        )?;
        return Ok(true);
    }
    if method == "contains"
        && args.len() == 2
        && callee.contains("slice")
        && let Some(MirVal::ConstTable(elem, len, bytes)) =
            eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state)
        && len <= 32
        && let Some((val_n, val_ty)) = eval_deref_scalar(ctx, mir_fn, region, &args[1], state)
        && elem == val_ty
    {
        let mut acc = ctx.ci(region, ElemTy::Bool, 0);
        for i in 0..len {
            let Some(k) = decode_le_scalar(&bytes, i, elem) else {
                return Ok(false);
            };
            let kn = ctx.ci(region, elem, k);
            let eq = ctx.cmp(region, CmpKind::Eq, val_n, kn);
            acc = ctx.op(region, ElemTy::Bool, Op::BitOr(acc, eq));
        }
        write_place(
            ctx,
            mir_fn,
            region,
            dest,
            MirVal::Scalar(acc, ElemTy::Bool),
            state,
        )?;
        return Ok(true);
    }
    if let Some((hay_arg, needle_arg)) =
        if method == "contains" && args.len() == 2 && callee.contains("str") {
            Some((&args[0], &args[1]))
        } else if method == "is_contained_in"
            && args.len() == 2
            && callee.contains("Pattern")
            && callee.contains("char")
        {
            Some((&args[1], &args[0]))
        } else {
            None
        }
        && let Some(MirVal::ConstTable(ElemTy::U8, len, bytes)) =
            eval_deref_arg_opt(ctx, mir_fn, region, hay_arg, state)
        && len <= 64
        && bytes.len() == len
        && bytes.iter().all(|&b| b <= 0x7F)
        && let Some((val_n, val_ty)) = eval_deref_scalar(ctx, mir_fn, region, needle_arg, state)
        && val_ty == ElemTy::U32
    {
        let pred = emit_ascii_bytes_membership(ctx.func, region, val_n, val_ty, &bytes);
        write_place(
            ctx,
            mir_fn,
            region,
            dest,
            MirVal::Scalar(pred, ElemTy::Bool),
            state,
        )?;
        return Ok(true);
    }
    if (callee.contains("u8>::") || callee.contains("char>::")) && args.len() == 1 {
        let Some((val_n, ty)) = eval_deref_scalar(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        if !matches!(ty, ElemTy::U8 | ElemTy::U32) {
            return Ok(false);
        }
        if matches!(method, "to_ascii_lowercase" | "to_ascii_uppercase") {
            let mapped =
                emit_ascii_case_map(ctx.func, region, val_n, ty, method == "to_ascii_lowercase");
            write_place(ctx, mir_fn, region, dest, MirVal::Scalar(mapped, ty), state)?;
            return Ok(true);
        }
        if let Some(pred) = emit_ascii_pred(ctx.func, region, val_n, ty, method) {
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(pred, ElemTy::Bool),
                state,
            )?;
            return Ok(true);
        }
    }
    if (callee.contains("u8>::") || callee.contains("char>::"))
        && method == "eq_ignore_ascii_case"
        && args.len() == 2
    {
        let Some((a_n, a_ty)) = eval_deref_scalar(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let Some((b_n, b_ty)) = eval_deref_scalar(ctx, mir_fn, region, &args[1], state) else {
            return Ok(false);
        };
        if a_ty == b_ty && matches!(a_ty, ElemTy::U8 | ElemTy::U32) {
            let la = emit_ascii_case_map(ctx.func, region, a_n, a_ty, true);
            let lb = emit_ascii_case_map(ctx.func, region, b_n, b_ty, true);
            let eq = ctx.cmp(region, CmpKind::Eq, la, lb);
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(eq, ElemTy::Bool),
                state,
            )?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn extract_fn_item_tag(callee: &str) -> Option<String> {
    let fn_pos = callee.rfind("fn(")?;
    let tail = &callee[fn_pos..];
    let open = tail.find('{')?;
    let rel_end = tail[open..].find('}')?;
    Some(tail[open + 1..open + rel_end].trim().to_owned())
}

pub(super) fn resolve_pred_target<'a>(
    ctx: &MirCtx<'a>,
    mir_fn: &MirFn,
    callee: &str,
    pred_op: &MirOperand,
    expected_arity: usize,
) -> Option<PredTarget<'a>> {
    if let Some(tag) = extract_closure_tag(mir_fn, callee, pred_op) {
        let idx = ctx
            .mir_fns
            .iter()
            .position(|f| f.locals.get(1).is_some_and(|d| d.raw_ty.contains(&tag)))?;
        let f = &ctx.mir_fns[idx];
        if ctx.call_depth >= 4
            || ctx.active_fns.contains(&f.name)
            || f.arg_count != expected_arity + 1
        {
            return None;
        }
        return Some(PredTarget::MirFn {
            idx,
            has_closure_env: true,
        });
    }
    let fn_tag = extract_fn_item_tag(callee)?;
    let method = mir_callee_method(&fn_tag);
    if (fn_tag.contains("u8>::") || fn_tag.contains("char>::"))
        && expected_arity == 1
        && let Some(static_method) = intern_ascii_pred_method(method)
    {
        let ty = if fn_tag.contains("u8>::") {
            ElemTy::U8
        } else {
            ElemTy::U32
        };
        return Some(PredTarget::BuiltinAscii {
            method: static_method,
            ty,
        });
    }
    let idx = resolve_callee_idx(ctx, mir_fn, &fn_tag, method)?;
    let f = &ctx.mir_fns[idx];
    if ctx.call_depth >= 4 || ctx.active_fns.contains(&f.name) || f.arg_count != expected_arity {
        return None;
    }
    Some(PredTarget::MirFn {
        idx,
        has_closure_env: false,
    })
}

pub(super) fn inline_pred_step(
    ctx: &mut MirCtx<'_>,
    target: PredTarget<'_>,
    region: RegionId,
    closure_val: MirVal,
    args: &[MirVal],
    mem: NodeId,
    _local_bufs: &BTreeMap<usize, u8>,
) -> Result<(MirVal, MirVal, NodeId), FrontendError> {
    match target {
        PredTarget::BuiltinAscii { method, ty } => {
            let raw = match args.first() {
                Some(MirVal::Scalar(n, t) | MirVal::BorrowedScalar(n, t)) if *t == ty => *n,
                Some(MirVal::PtrBox(inner)) => match inner.as_ref() {
                    MirVal::Scalar(n, t) | MirVal::BorrowedScalar(n, t) if *t == ty => *n,
                    _ => return Err(FrontendError::new("builtin ascii pred arg mismatch")),
                },
                _ => return Err(FrontendError::new("builtin ascii pred arg mismatch")),
            };
            let res = emit_ascii_pred(ctx.func, region, raw, ty, method)
                .ok_or_else(|| FrontendError::new("unsupported builtin ascii pred"))?;
            Ok((MirVal::Scalar(res, ElemTy::Bool), closure_val, mem))
        }
        PredTarget::MirFn {
            idx,
            has_closure_env,
        } => {
            let fn_ref = &ctx.mir_fns[idx];
            let mut callee_locals = vec![None; fn_ref.locals.len()];
            let base = if has_closure_env {
                if callee_locals.len() > 1 {
                    callee_locals[1] = Some(MirVal::PtrBox(Box::new(closure_val.clone())));
                }
                2usize
            } else {
                1usize
            };
            let mut callee_local_bufs = BTreeMap::new();
            for (i, arg) in args.iter().enumerate() {
                if base + i < callee_locals.len() {
                    if let MirVal::Buf(buf_id) = arg {
                        callee_local_bufs.insert(base + i, *buf_id);
                    }
                    callee_locals[base + i] = Some(arg.clone());
                }
            }
            for (l, slot) in callee_locals.iter_mut().enumerate() {
                if slot.is_none()
                    && (l == 0 || l >= base + args.len())
                    && let Some(decl) = fn_ref.locals.get(l)
                    && (l == 0
                        || matches!(
                            decl.ty,
                            MirTy::Scalar(_) | MirTy::NonZero(_) | MirTy::Tuple(_)
                        ))
                    && let Ok(val) = default_val_for_ty(ctx.func, region, Some(&decl.ty))
                {
                    *slot = Some(val);
                }
            }
            let mut callee_state = LowerState {
                locals: callee_locals,
                mem,
                local_bufs: callee_local_bufs,
                storage_live: BTreeSet::new(),
                div_assert: None,
                shift_assert: None,
                branch_guard: None,
                nonzero_guards: BTreeMap::new(),
            };
            let (loops, ipdom, preds_count) = analyze_cfg(&fn_ref.blocks);
            let mut next_active = ctx.active_fns.clone();
            next_active.insert(fn_ref.name.clone());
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
                tracked_merges: Vec::new(),
                pending_region_inputs: ctx.pending_region_inputs.clone(),
            };
            lower_cfg_segment(
                &mut sub_ctx,
                fn_ref,
                region,
                0,
                &BTreeSet::new(),
                None,
                &mut callee_state,
            )?;
            ctx.cfg_steps = sub_ctx.cfg_steps;
            let ret_val = callee_state
                .locals
                .first()
                .and_then(|v| v.clone())
                .unwrap_or(MirVal::Unit);
            let next_closure = if has_closure_env {
                match callee_state.locals.get(1).and_then(|v| v.as_ref()) {
                    Some(MirVal::PtrBox(inner)) => (**inner).clone(),
                    Some(other) => other.clone(),
                    None => closure_val,
                }
            } else {
                closure_val
            };
            Ok((ret_val, next_closure, callee_state.mem))
        }
    }
}
