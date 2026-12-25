//! Builtin Rust method lowering (`checked_*`, `wrapping_*`, `saturating_*`, `NonZero*`, `chunks_exact`).

use super::FnEmit;
use crate::ir::{BufDecl, CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::{MirBinOp, MirFn, MirOperand, MirPlace, MirTy};
use super::eval::{eval_operand_node, eval_operand_val};
use super::overflow::compute_overflow_flag;
use super::place::{resolve_operand_buf, write_place};
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;
use crate::fe::kernel_fe::shared::{
    PartialOp, coerce_node, emit_euclid_div_rem, emit_guarded_partial_gamma, emit_saturating_op,
    emit_subslice_bound_assert,
};

pub(super) fn try_lower_builtin_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    if let Some(handled) =
        try_lower_nonzero_or_chunks(ctx, mir_fn, region, callee, args, dest, state)?
    {
        if handled {
            return Ok(true);
        }
    }
    if try_lower_ref_scalar_op(ctx, mir_fn, region, callee, args, dest, state)? {
        return Ok(true);
    }
    if super::bit_bytes::try_lower_bit_bytes_call(ctx, mir_fn, region, callee, args, dest, state)? {
        return Ok(true);
    }
    let method = super::iter::mir_callee_method(callee);
    if !is_arithmetic_builtin(method) {
        return Ok(false);
    }
    let evaled: Vec<NodeId> = args
        .iter()
        .map(|a| eval_operand_node(ctx, mir_fn, region, a, state))
        .collect::<Result<Vec<_>, _>>()?;
    let ty = evaled
        .first()
        .map(|&n| ctx.func.nodes[n].ty)
        .unwrap_or(ElemTy::I64);

    if let Some(opt_val) = try_checked_builtin(
        ctx.func,
        region,
        method,
        ty,
        &evaled,
        ctx.permissive,
        &mut state.mem,
    )? {
        write_place(ctx, mir_fn, region, dest, opt_val, state)?;
        return Ok(true);
    }

    let Some(node_id) = lower_scalar_builtin(ctx.func, region, callee, method, ty, &evaled, state)
    else {
        return Ok(false);
    };
    let out_ty = ctx.func.nodes[node_id].ty;
    write_place(
        ctx,
        mir_fn,
        region,
        dest,
        MirVal::Scalar(node_id, out_ty),
        state,
    )?;
    Ok(true)
}

fn try_lower_nonzero_or_chunks(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<Option<bool>, FrontendError> {
    let method = callee.rsplit("::").next().unwrap_or(callee);
    if method == "from" && args.len() == 1 {
        if let Some((src_ty, to_ty)) = parse_from_pair(callee)
            && is_lossless_scalar_from(src_ty, to_ty)
            && (mir_fn
                .locals
                .get(dest.local)
                .is_some_and(|d| d.ty == MirTy::Scalar(to_ty))
                || !dest.projs.is_empty())
        {
            let raw = eval_operand_node(ctx, mir_fn, region, &args[0], state)?;
            let typed = if ctx.func.nodes[raw].ty == src_ty {
                raw
            } else if ctx.permissive {
                coerce_node(ctx.func, region, raw, src_ty)
            } else {
                return Ok(Some(false));
            };
            let cast_id = coerce_node(ctx.func, region, typed, to_ty);
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(cast_id, to_ty),
                state,
            )?;
            return Ok(Some(true));
        }
    }
    if callee.contains("NonZero") {
        if method == "new_unchecked" && args.len() == 1 {
            let v = eval_operand_node(ctx, mir_fn, region, &args[0], state)?;
            let ty = ctx.func.nodes[v].ty;
            let sa = emit_nonzero_assert(ctx.func, region, v, &mut state.mem);
            state.nonzero_guards.insert(v, sa);
            write_place(ctx, mir_fn, region, dest, MirVal::Scalar(v, ty), state)?;
            return Ok(Some(true));
        }
        if method == "new" && args.len() == 1 {
            let v = eval_operand_node(ctx, mir_fn, region, &args[0], state)?;
            let ty = ctx.func.nodes[v].ty;
            let z = ctx.ci(region, ty, 0);
            let is_some = ctx
                .func
                .push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Ne, v, z));
            state.nonzero_guards.insert(v, is_some);
            let opt = MirVal::Option(is_some, Box::new(MirVal::Scalar(v, ty)));
            write_place(ctx, mir_fn, region, dest, opt, state)?;
            return Ok(Some(true));
        }
        if method == "get" && args.len() == 1 {
            let val = eval_operand_val(ctx, mir_fn, region, &args[0], state)?;
            if let MirVal::Scalar(v, ty) = val {
                if !state.nonzero_guards.contains_key(&v) {
                    let sa = emit_nonzero_assert(ctx.func, region, v, &mut state.mem);
                    state.nonzero_guards.insert(v, sa);
                }
                write_place(ctx, mir_fn, region, dest, MirVal::Scalar(v, ty), state)?;
                return Ok(Some(true));
            }
        }
    }

    if callee.contains("Option") && matches!(method, "copied" | "cloned") && args.len() == 1 {
        if let MirVal::Option(is_some, payload) =
            eval_operand_val(ctx, mir_fn, region, &args[0], state)?
        {
            if let MirVal::BorrowedScalar(n, ty) = *payload {
                let opt = MirVal::Option(is_some, Box::new(MirVal::Scalar(n, ty)));
                write_place(ctx, mir_fn, region, dest, opt, state)?;
                return Ok(Some(true));
            }
        }
    }

    if callee.contains("Option") && method == "unwrap_or_default" && args.len() == 1 {
        if let MirVal::Option(is_some, payload) =
            eval_operand_val(ctx, mir_fn, region, &args[0], state)?
        {
            if let MirVal::Scalar(pnode, ty) = *payload {
                if ty != ElemTy::Ptr && ty != ElemTy::MemToken {
                    let def = if ty == ElemTy::F64 {
                        ctx.op(region, ty, Op::ConstF64(0))
                    } else if ty == ElemTy::F32 {
                        ctx.op(region, ty, Op::ConstF32(0))
                    } else {
                        ctx.ci(region, ty, 0)
                    };
                    let res = ctx.op(
                        region,
                        ty,
                        Op::Select {
                            cond: is_some,
                            t_val: pnode,
                            f_val: def,
                        },
                    );
                    write_place(ctx, mir_fn, region, dest, MirVal::Scalar(res, ty), state)?;
                    return Ok(Some(true));
                }
            }
        }
    }

    if callee.contains("Option") && method == "unwrap_or" && args.len() == 2 {
        if let MirVal::Option(is_some, payload) =
            eval_operand_val(ctx, mir_fn, region, &args[0], state)?
        {
            if let MirVal::Scalar(pnode, ty) = *payload {
                let def_raw = eval_operand_node(ctx, mir_fn, region, &args[1], state)?;
                let def = coerce_node(ctx.func, region, def_raw, ty);
                let res = ctx.op(
                    region,
                    ty,
                    Op::Select {
                        cond: is_some,
                        t_val: pnode,
                        f_val: def,
                    },
                );
                write_place(ctx, mir_fn, region, dest, MirVal::Scalar(res, ty), state)?;
                return Ok(Some(true));
            }
        }
    }

    if matches!(
        method,
        "chunks_exact" | "chunks_exact_mut" | "chunks" | "chunks_mut"
    ) && args.len() == 2
    {
        if let Ok(buf_id) = resolve_operand_buf(&args[0], state) {
            let elem = ctx.func.bufs[usize::from(buf_id)].elem_ty;
            let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
            let chunk_sz_raw = eval_operand_node(ctx, mir_fn, region, &args[1], state)?;
            let chunk_sz = coerce_node(ctx.func, region, chunk_sz_raw, ElemTy::U64);
            let static_chunk = match ctx.func.nodes[chunk_sz].op {
                Op::ConstInt(k) if k > 0 => usize::try_from(k).ok(),
                _ => None,
            };
            let zero = ctx.ci(region, ElemTy::U64, 0);
            let val = MirVal::SliceChunks(buf_id, zero, len, chunk_sz, static_chunk, elem, zero);
            write_place(ctx, mir_fn, region, dest, val, state)?;
            return Ok(Some(true));
        }
    }

    Ok(None)
}

pub(super) fn step_slice_chunks(
    func: &mut Function,
    region: RegionId,
    callee_hint: &str,
    buf: u8,
    idx: NodeId,
    len: NodeId,
    chunk_size: NodeId,
    static_chunk: Option<usize>,
    elem: ElemTy,
) -> (MirVal, NodeId, MirVal) {
    let next_end = func.op(region, ElemTy::U64, Op::Add(idx, chunk_size));
    let has_next = if static_chunk.is_some() && callee_hint.contains("ChunksExact") {
        func.cmp(region, CmpKind::Ule, next_end, len)
    } else {
        func.cmp(region, CmpKind::Ult, idx, len)
    };
    let next_idx = func.op(
        region,
        ElemTy::U64,
        Op::Select {
            cond: has_next,
            t_val: next_end,
            f_val: idx,
        },
    );
    let next_iter = MirVal::SliceChunks(buf, idx, len, chunk_size, static_chunk, elem, next_idx);
    let chunk_buf = if func.bufs.len() < 250 {
        let bname = format!("chunk_{}", func.bufs.len());
        func.add_buf(BufDecl {
            id: 0,
            name: bname,
            access: func.bufs[usize::from(buf)].access,
            elem_ty: elem,
            lanes: static_chunk.unwrap_or(0) as u16,
            static_len: static_chunk,
            domain: func.bufs[usize::from(buf)].domain,
            pre_init: true,
            alias_group: func.bufs[usize::from(buf)].alias_group,
        })
    } else {
        buf
    };
    (next_iter, has_next, MirVal::Buf(chunk_buf))
}

fn parse_from_pair(callee: &str) -> Option<(ElemTy, ElemTy)> {
    let rest = callee.strip_prefix('<')?.strip_suffix(">::from")?;
    let (lhs, rhs) = rest.split_once(" as ")?;
    let to_ty = ElemTy::from_rust_name(lhs.trim())?;
    let (_, after_from) = rhs.split_once("From<")?;
    let src_s = after_from.strip_suffix('>')?.trim();
    let src_ty = ElemTy::from_rust_name(src_s)?;
    Some((src_ty, to_ty))
}

fn is_lossless_scalar_from(src: ElemTy, dst: ElemTy) -> bool {
    if src == dst {
        return !src.is_float() && src != ElemTy::Ptr && src != ElemTy::MemToken;
    }
    if src == ElemTy::Bool {
        return dst.is_int() && dst != ElemTy::Bool;
    }
    if !src.is_int() || !dst.is_int() || src == ElemTy::Bool || dst == ElemTy::Bool {
        return false;
    }
    src.bits() < dst.bits() && (src.is_unsigned() || dst.is_signed())
}

const ARITHMETIC_BUILTINS: &[&str] = &[
    "wrapping_add",
    "wrapping_sub",
    "wrapping_mul",
    "wrapping_neg",
    "wrapping_shl",
    "wrapping_shr",
    "wrapping_div",
    "wrapping_rem",
    "div_euclid",
    "rem_euclid",
    "saturating_add",
    "saturating_sub",
    "saturating_mul",
    "checked_add",
    "checked_sub",
    "checked_mul",
    "checked_div",
    "checked_rem",
    "checked_shl",
    "checked_shr",
    "overflowing_add",
    "overflowing_sub",
    "overflowing_mul",
    "abs",
    "min",
    "max",
    "count_ones",
    "trailing_zeros",
    "leading_zeros",
    "sqrt",
    "recip",
    "mul_add",
    "powi",
];

fn is_arithmetic_builtin(method: &str) -> bool {
    ARITHMETIC_BUILTINS.contains(&method)
}

fn lower_scalar_builtin(
    f: &mut Function,
    r: RegionId,
    _callee: &str,
    m: &str,
    ty: ElemTy,
    ev: &[NodeId],
    st: &mut LowerState,
) -> Option<NodeId> {
    let n = match m {
        "wrapping_add" if ev.len() >= 2 => f.op(r, ty, Op::Add(ev[0], ev[1])),
        "wrapping_sub" if ev.len() >= 2 => f.op(r, ty, Op::Sub(ev[0], ev[1])),
        "wrapping_mul" if ev.len() >= 2 => f.op(r, ty, Op::Mul(ev[0], ev[1])),
        "wrapping_neg" if !ev.is_empty() => f.op(r, ty, Op::Neg(ev[0])),
        "wrapping_shl" | "wrapping_shr" if ev.len() >= 2 => {
            emit_masked_shift(f, r, ty, ev[0], ev[1], m == "wrapping_shl", &mut st.mem)
        }
        "wrapping_div" | "wrapping_rem" if ev.len() >= 2 => {
            let rhs = coerce_node(f, r, ev[1], ty);
            let op = if m == "wrapping_div" {
                Op::Div(ev[0], rhs)
            } else {
                Op::Rem(ev[0], rhs)
            };
            let id = f.op(r, ty, op);
            if let Some(g) = resolve_div_rem_guard(f, ev[1], rhs, st) {
                f.bind_proof_guard(r, id, g);
            }
            id
        }
        "div_euclid" | "rem_euclid" if ev.len() >= 2 => {
            let rhs = coerce_node(f, r, ev[1], ty);
            let guard = resolve_div_rem_guard(f, ev[1], rhs, st);
            emit_euclid_div_rem(f, r, ty, ev[0], rhs, m == "div_euclid", guard)
        }
        "saturating_add" | "saturating_sub" | "saturating_mul" if ev.len() >= 2 => {
            emit_saturating_op(f, r, m, ty, ev[0], ev[1])
        }
        "abs" if !ev.is_empty() => f.op(r, ty, Op::Abs(ev[0])),
        "min" if ev.len() >= 2 => {
            let rhs = coerce_node(f, r, ev[1], ty);
            f.op(r, ty, Op::Min(ev[0], rhs))
        }
        "max" if ev.len() >= 2 => {
            let rhs = coerce_node(f, r, ev[1], ty);
            f.op(r, ty, Op::Max(ev[0], rhs))
        }
        "count_ones" if !ev.is_empty() => f.op(r, ElemTy::U32, Op::Popcnt(ev[0])),
        "trailing_zeros" if !ev.is_empty() => f.op(r, ElemTy::U32, Op::Tzcnt(ev[0])),
        "leading_zeros" if !ev.is_empty() => f.op(r, ElemTy::U32, Op::Lzcnt(ev[0])),
        "sqrt"
            if !ev.is_empty()
                && ty.is_float()
                && f.nodes[ev[0]].ty == ty =>
        {
            f.op(r, ty, Op::FSqrt(ev[0]))
        }
        "recip"
            if ev.len() == 1
                && ty.is_float()
                && f.nodes[ev[0]].ty == ty =>
        {
            let one = match ty {
                ElemTy::F32 => f.op(r, ElemTy::F32, Op::ConstF32(1.0_f32.to_bits())),
                ElemTy::F64 => f.op(r, ElemTy::F64, Op::ConstF64(1.0_f64.to_bits())),
                _ => return None,
            };
            f.op(r, ty, Op::Div(one, ev[0]))
        }
        "mul_add"
            if ev.len() >= 3
                && ty.is_float()
                && ev[..3].iter().all(|&n| f.nodes[n].ty == ty) =>
        {
            f.op(r, ty, Op::Fma(ev[0], ev[1], ev[2]))
        }
        "powi"
            if ev.len() >= 2
                && ty.is_float()
                && f.nodes[ev[0]].ty == ty
                && matches!(f.nodes[ev[1]].op, Op::ConstInt(2)) =>
        {
            f.op(r, ty, Op::Mul(ev[0], ev[0]))
        }
        _ => return None,
    };
    Some(n)
}

fn emit_masked_shift(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    lhs: NodeId,
    rhs: NodeId,
    is_shl: bool,
    mem: &mut NodeId,
) -> NodeId {
    f.emit_masked_shift(r, mem, ty, lhs, rhs, is_shl)
}

fn resolve_div_rem_guard(
    f: &Function,
    raw_rhs: NodeId,
    rhs: NodeId,
    st: &LowerState,
) -> Option<NodeId> {
    st.nonzero_guards
        .get(&raw_rhs)
        .copied()
        .or_else(|| st.nonzero_guards.get(&rhs).copied())
        .or(st.div_assert)
        .or(st.branch_guard)
        .filter(|&g| crate::fe::is_guard_candidate(f, g))
}

fn try_checked_builtin(
    f: &mut Function,
    r: RegionId,
    m: &str,
    ty: ElemTy,
    ev: &[NodeId],
    permissive: bool,
    mem: &mut NodeId,
) -> Result<Option<MirVal>, FrontendError> {
    if ev.len() < 2 {
        return Ok(None);
    }
    let (a, b) = (ev[0], ev[1]);
    let opt = |is_some, v| {
        Ok(Some(MirVal::Option(
            is_some,
            Box::new(MirVal::Scalar(v, ty)),
        )))
    };
    match m {
        "checked_add" | "checked_sub" | "checked_mul" | "overflowing_add" | "overflowing_sub"
        | "overflowing_mul" => {
            let (ov_k, op) = if m.ends_with("add") {
                (MirBinOp::AddOv, Op::Add(a, b))
            } else if m.ends_with("sub") {
                (MirBinOp::SubOv, Op::Sub(a, b))
            } else {
                (MirBinOp::MulOv, Op::Mul(a, b))
            };
            let ov = compute_overflow_flag(f, r, ov_k, ty, (a, b), permissive, mem)?;
            let val = f.op(r, ty, op);
            if m.starts_with("checked_") {
                let z = f.ci(r, ElemTy::Bool, 0);
                opt(f.cmp(r, CmpKind::Eq, ov, z), val)
            } else {
                Ok(Some(MirVal::Tuple(vec![
                    MirVal::Scalar(val, ty),
                    MirVal::Scalar(ov, ElemTy::Bool),
                ])))
            }
        }
        "checked_div" | "checked_rem" | "checked_shl" | "checked_shr" => {
            let (is_some, rhs) = if m.ends_with("div") || m.ends_with("rem") {
                let z = f.ci(r, ty, 0);
                (f.cmp(r, CmpKind::Ne, b, z), b)
            } else {
                let b32 = coerce_node(f, r, b, ElemTy::U32);
                let w = f.ci(r, ElemTy::U32, i64::from(ty.bits()));
                (f.cmp(r, CmpKind::Ult, b32, w), b32)
            };
            let p = PartialOp::from_checked_method(m);
            let val = emit_guarded_partial_gamma(f, r, is_some, a, rhs, ty, p, mem);
            opt(is_some, val)
        }
        _ => Ok(None),
    }
}

fn emit_nonzero_assert(f: &mut Function, r: RegionId, v: NodeId, mem: &mut NodeId) -> NodeId {
    f.sassert_div_zero(r, mem, v)
}

pub(super) fn resolve_slice_descriptor(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    arg: &MirOperand,
    state: &mut LowerState,
) -> Option<(u8, Option<NodeId>, NodeId, ElemTy)> {
    if let Ok(buf_id) = resolve_operand_buf(arg, state) {
        let elem = ctx.func.bufs[usize::from(buf_id)].elem_ty;
        let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
        return Some((buf_id, None, len, elem));
    }
    if let Some(val) = super::iter::eval_deref_arg_opt(ctx, mir_fn, region, arg, state) {
        match val {
            MirVal::Subslice(buf, start, len, elem) => return Some((buf, start, len, elem)),
            MirVal::Buf(buf_id) => {
                let elem = ctx.func.bufs[usize::from(buf_id)].elem_ty;
                let len = crate::fe::buf_len_node(ctx.func, region, buf_id);
                return Some((buf_id, None, len, elem));
            }
            _ => {}
        }
    }
    None
}

pub(super) fn try_lower_subslice_index(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let method = callee.rsplit("::").next().unwrap_or(callee);
    if args.len() != 2
        || (method != "index" && method != "index_mut")
        || !callee.contains("Index")
        || callee.starts_with("<str as ")
        || callee.contains("core::str::")
        || callee.contains("::str as ")
        || super::slice_ops::is_str_operand(mir_fn, &args[0])
    {
        return Ok(false);
    }
    let Some((buf, base_start, outer_len, elem)) =
        resolve_slice_descriptor(ctx, mir_fn, region, &args[0], state)
    else {
        return try_lower_const_table_subslice(
            ctx, mir_fn, region, &args[0], &args[1], dest, state,
        );
    };
    let Ok(idx_val) = eval_operand_val(ctx, mir_fn, region, &args[1], state) else {
        return Ok(false);
    };
    match idx_val {
        MirVal::RangeTo(end, _) => {
            emit_subslice_bound_assert(ctx.func, region, buf, end, outer_len, &mut state.mem);
            let start = base_start.unwrap_or_else(|| ctx.ci(region, ElemTy::U64, 0));
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Subslice(buf, Some(start), end, elem),
                state,
            )?;
            Ok(true)
        }
        MirVal::Range(cur, end, _, _) => {
            emit_subslice_bound_assert(ctx.func, region, buf, cur, end, &mut state.mem);
            emit_subslice_bound_assert(ctx.func, region, buf, end, outer_len, &mut state.mem);
            let is_zero = matches!(ctx.func.nodes[cur].op, Op::ConstInt(0))
                || matches!(
                    ctx.func.nodes[cur].op,
                    Op::Cast { val, .. } if matches!(ctx.func.nodes[val].op, Op::ConstInt(0))
                );
            let sub_len = if is_zero {
                end
            } else {
                ctx.op(region, ElemTy::U64, Op::Sub(end, cur))
            };
            let new_start = match base_start {
                None => Some(cur),
                Some(st) if is_zero => Some(st),
                Some(st) => Some(ctx.op(region, ElemTy::U64, Op::Add(st, cur))),
            };
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Subslice(buf, new_start, sub_len, elem),
                state,
            )?;
            Ok(true)
        }
        MirVal::RangeFrom(start, _) => {
            emit_subslice_bound_assert(ctx.func, region, buf, start, outer_len, &mut state.mem);
            let sub_len = ctx
                .func
                .push_node(region, ElemTy::U64, Op::Sub(outer_len, start));
            let new_start = match base_start {
                None => Some(start),
                Some(st) => Some(ctx.op(region, ElemTy::U64, Op::Add(st, start))),
            };
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Subslice(buf, new_start, sub_len, elem),
                state,
            )?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn try_lower_ref_scalar_op(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    if args.len() != 2 {
        return Ok(false);
    }
    let method = super::iter::mir_callee_method(callee);
    let op_tag = match method {
        "bitxor" if callee.contains("BitXor") => 0u8,
        "bitand" if callee.contains("BitAnd") => 1u8,
        "bitor" if callee.contains("BitOr") => 2u8,
        "add" if callee.contains("Add") => 3u8,
        "sub" if callee.contains("Sub") => 4u8,
        "mul" if callee.contains("Mul") => 5u8,
        "eq" if callee.contains("PartialEq") => 6u8,
        "ne" if callee.contains("PartialEq") => 7u8,
        "lt" if callee.contains("PartialOrd") => 8u8,
        "le" if callee.contains("PartialOrd") => 9u8,
        "gt" if callee.contains("PartialOrd") => 10u8,
        "ge" if callee.contains("PartialOrd") => 11u8,
        _ => return Ok(false),
    };
    let Some(lhs) = super::iter::eval_deref_arg_opt(ctx, mir_fn, region, &args[0], state) else {
        return Ok(false);
    };
    let Some(rhs) = super::iter::eval_deref_arg_opt(ctx, mir_fn, region, &args[1], state) else {
        return Ok(false);
    };
    let (MirVal::Scalar(a, ta) | MirVal::BorrowedScalar(a, ta)) = lhs else {
        return Ok(false);
    };
    let (MirVal::Scalar(b, tb) | MirVal::BorrowedScalar(b, tb)) = rhs else {
        return Ok(false);
    };
    if ta != tb || (ta.is_float() && !(3..=11).contains(&op_tag)) {
        return Ok(false);
    }
    let u = ta.is_unsigned();
    let (op, out_ty) = match op_tag {
        0 => (Op::BitXor(a, b), ta),
        1 => (Op::BitAnd(a, b), ta),
        2 => (Op::BitOr(a, b), ta),
        3 => (Op::Add(a, b), ta),
        4 => (Op::Sub(a, b), ta),
        5 => (Op::Mul(a, b), ta),
        6 => (Op::Cmp(CmpKind::Eq, a, b), ElemTy::Bool),
        7 => (Op::Cmp(CmpKind::Ne, a, b), ElemTy::Bool),
        8 => (
            Op::Cmp(if u { CmpKind::Ult } else { CmpKind::Lt }, a, b),
            ElemTy::Bool,
        ),
        9 => (
            Op::Cmp(if u { CmpKind::Ule } else { CmpKind::Le }, a, b),
            ElemTy::Bool,
        ),
        10 => (
            Op::Cmp(if u { CmpKind::Ugt } else { CmpKind::Gt }, a, b),
            ElemTy::Bool,
        ),
        _ => (
            Op::Cmp(if u { CmpKind::Uge } else { CmpKind::Ge }, a, b),
            ElemTy::Bool,
        ),
    };
    let id = ctx.op(region, out_ty, op);
    write_place(ctx, mir_fn, region, dest, MirVal::Scalar(id, out_ty), state)?;
    Ok(true)
}

pub(super) fn const_usize_node(func: &Function, mut id: NodeId) -> Option<usize> {
    if let Op::Cast { val, .. } = func.nodes[id].op {
        id = val;
    }
    match func.nodes[id].op {
        Op::ConstInt(v) if v >= 0 => Some(v as usize),
        _ => None,
    }
}

fn try_lower_const_table_subslice(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    slice_arg: &MirOperand,
    range_arg: &MirOperand,
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let Some(MirVal::ConstTable(elem, len, bytes)) =
        super::iter::eval_deref_arg_opt(ctx, mir_fn, region, slice_arg, state)
    else {
        return Ok(false);
    };
    let Some(sz) = super::const_table::elem_byte_size(elem) else {
        return Ok(false);
    };
    if bytes.len() != len.saturating_mul(sz) {
        return Ok(false);
    }
    let Ok(idx_val) = eval_operand_val(ctx, mir_fn, region, range_arg, state) else {
        return Ok(false);
    };
    let (s, e) = match idx_val {
        MirVal::RangeTo(end, _) => {
            let Some(e) = const_usize_node(ctx.func, end) else {
                return Ok(false);
            };
            (0usize, e)
        }
        MirVal::Range(cur, end, _, _) => {
            let (Some(s), Some(e)) = (
                const_usize_node(ctx.func, cur),
                const_usize_node(ctx.func, end),
            ) else {
                return Ok(false);
            };
            (s, e)
        }
        MirVal::RangeFrom(start, _) => {
            let Some(s) = const_usize_node(ctx.func, start) else {
                return Ok(false);
            };
            (s, len)
        }
        _ => return Ok(false),
    };
    if s > e || e > len {
        return Ok(false);
    }
    let sliced = bytes[s * sz..e * sz].to_vec();
    write_place(
        ctx,
        mir_fn,
        region,
        dest,
        MirVal::ConstTable(elem, e - s, sliced),
        state,
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use crate::fe::mir_bridge::{compile_source_via_rustc_mir, parse_mir_module};
    use crate::ir::{ElemTy, Function, Op};

    fn assert_pure_recip_ir(f: &Function, expected_ty: ElemTy) {
        let host_effects = f
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::HostEffect { .. }))
            .count();
        assert_eq!(host_effects, 0, "{} must emit zero HostEffect nodes", f.name);
        let has_div_one = f.nodes.iter().any(|n| match n.op {
            Op::Div(lhs, _) => match expected_ty {
                ElemTy::F32 => {
                    n.ty == ElemTy::F32
                        && matches!(f.nodes[lhs].op, Op::ConstF32(b) if b == 1.0_f32.to_bits())
                }
                ElemTy::F64 => {
                    n.ty == ElemTy::F64
                        && matches!(f.nodes[lhs].op, Op::ConstF64(b) if b == 1.0_f64.to_bits())
                }
                _ => false,
            },
            _ => false,
        });
        assert!(
            has_div_one,
            "{} must lower recip to Op::Div(1.0, x) with carrier {:?}",
            f.name, expected_ty
        );
    }

    #[test]
    fn recip_f32_and_f64_lower_to_pure_div_via_rustc_mir() {
        let src = r#"
            pub fn recip_f32(x: f32) -> f32 {
                x.recip()
            }
            pub fn recip_f64(x: f64) -> f64 {
                x.recip()
            }
        "#;
        let m = compile_source_via_rustc_mir("recip_mir", src).expect("rustc mir recip");
        let f32_fn = m
            .functions
            .iter()
            .find(|f| f.name == "recip_f32")
            .expect("recip_f32");
        let f64_fn = m
            .functions
            .iter()
            .find(|f| f.name == "recip_f64")
            .expect("recip_f64");
        assert_pure_recip_ir(f32_fn, ElemTy::F32);
        assert_pure_recip_ir(f64_fn, ElemTy::F64);

        let r2 = f32_fn
            .eval(&[i64::from(2.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        let r4 = f32_fn
            .eval(&[i64::from(4.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        let r3 = f32_fn
            .eval(&[i64::from(3.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        assert_eq!(r2, 0.5_f32.to_bits());
        assert_eq!(r4, 0.25_f32.to_bits());
        assert_ne!(r2, r4);
        assert_eq!(r3, 3.0_f32.recip().to_bits());

        let d2 = f64_fn.eval(&[2.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        let d4 = f64_fn.eval(&[4.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        let d3 = f64_fn.eval(&[3.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        assert_eq!(d2, 0.5_f64.to_bits());
        assert_eq!(d4, 0.25_f64.to_bits());
        assert_ne!(d2, d4);
        assert_eq!(d3, 3.0_f64.recip().to_bits());
        assert_ne!(d3, (3.0_f32.recip() as f64).to_bits());
    }

    #[test]
    fn recip_direct_mir_call_lowers_f32_and_f64_without_host_effect() {
        let mir = r#"
fn mir_recip_f32(_1: f32) -> f32 {
    debug x => _1;
    let mut _0: f32;
    bb0: {
        _0 = core::num::<impl f32>::recip(move _1) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
fn mir_recip_f64(_1: f64) -> f64 {
    debug x => _1;
    let mut _0: f64;
    bb0: {
        _0 = core::num::<impl f64>::recip(move _1) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}
"#;
        let m = parse_mir_module(mir).expect("parse direct mir recip");
        let f32_fn = m
            .functions
            .iter()
            .find(|f| f.name == "mir_recip_f32")
            .expect("mir_recip_f32");
        let f64_fn = m
            .functions
            .iter()
            .find(|f| f.name == "mir_recip_f64")
            .expect("mir_recip_f64");
        assert_pure_recip_ir(f32_fn, ElemTy::F32);
        assert_pure_recip_ir(f64_fn, ElemTy::F64);

        let r2 = f32_fn
            .eval(&[i64::from(2.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        let r4 = f32_fn
            .eval(&[i64::from(4.0_f32.to_bits())], &mut [])
            .unwrap()[0] as u32;
        assert_eq!(r2, 0.5_f32.to_bits());
        assert_eq!(r4, 0.25_f32.to_bits());
        assert_ne!(r2, r4);

        let d2 = f64_fn.eval(&[2.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        let d4 = f64_fn.eval(&[4.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        let d3 = f64_fn.eval(&[3.0_f64.to_bits() as i64], &mut []).unwrap()[0] as u64;
        assert_eq!(d2, 0.5_f64.to_bits());
        assert_eq!(d4, 0.25_f64.to_bits());
        assert_ne!(d2, d4);
        assert_eq!(d3, 3.0_f64.recip().to_bits());
        assert_ne!(d3, (3.0_f32.recip() as f64).to_bits());
    }
}
