//! Pure MIR lowering for `str` byte-view methods and `[T]::split_at` subslices.

use super::FnEmit;
use crate::ir::{CmpKind, ElemTy, Op, RegionId};

use super::super::consts_prim::strip_ref_or_raw_ptr;
use super::super::{MirFn, MirOperand, MirPlace};
use super::builtins::{const_usize_node, resolve_slice_descriptor};
use super::const_table::elem_byte_size;
use super::eval::{eval_operand_node, eval_operand_val};
use super::iter::{
    eval_deref_arg_opt, fixed_array_operand_len, mir_callee_method, remaining_len_node,
    resolve_ptr_metadata_len,
};
use super::place::{resolve_operand_buf, write_place};
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;
use crate::fe::kernel_fe::shared::{coerce_node, emit_subslice_bound_assert};

pub(super) fn is_str_operand(mir_fn: &MirFn, op: &MirOperand) -> bool {
    let (MirOperand::Copy(p) | MirOperand::Move(p)) = op else {
        return false;
    };
    if p.projs.is_empty()
        && let Some(decl) = mir_fn.locals.get(p.local)
    {
        let raw = decl.raw_ty.trim();
        return raw == "str" || strip_ref_or_raw_ptr(raw).is_some_and(|(_, tgt)| tgt == "str");
    }
    false
}

pub(super) fn try_lower_slice_or_str_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let method = mir_callee_method(callee);
    if method == "as_bytes"
        && args.len() == 1
        && (callee.contains("str") || is_str_operand(mir_fn, &args[0]))
    {
        return try_lower_str_as_bytes(ctx, mir_fn, region, &args[0], dest, state);
    }
    if method == "split_at"
        && args.len() == 2
        && callee.contains("slice")
        && !callee.contains("str")
        && !is_str_operand(mir_fn, &args[0])
    {
        return try_lower_slice_split_at(ctx, mir_fn, region, &args[0], &args[1], dest, state);
    }
    if method == "is_empty" && args.len() == 1 {
        return try_lower_len_or_empty(ctx, mir_fn, region, &args[0], dest, state, true);
    }
    if method == "len" && args.len() == 1 {
        return try_lower_len_or_empty(ctx, mir_fn, region, &args[0], dest, state, false);
    }
    Ok(false)
}

fn try_lower_str_as_bytes(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    arg: &MirOperand,
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    if let Ok(buf_id) = resolve_operand_buf(arg, state) {
        if ctx.func.bufs[usize::from(buf_id)].elem_ty == ElemTy::U8 {
            write_place(ctx, mir_fn, region, dest, MirVal::Buf(buf_id), state)?;
            return Ok(true);
        }
        return Ok(false);
    }
    if let Some(val) = eval_deref_arg_opt(ctx, mir_fn, region, arg, state) {
        let out = match val {
            MirVal::Buf(buf_id) if ctx.func.bufs[usize::from(buf_id)].elem_ty == ElemTy::U8 => {
                Some(MirVal::Buf(buf_id))
            }
            sub @ MirVal::Subslice(_, _, _, ElemTy::U8) => Some(sub),
            ct @ MirVal::ConstTable(ElemTy::U8, _, _) => Some(ct),
            _ => None,
        };
        if let Some(byte_val) = out {
            write_place(ctx, mir_fn, region, dest, byte_val, state)?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn try_lower_slice_split_at(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    slice_arg: &MirOperand,
    mid_arg: &MirOperand,
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    if let Some((buf, base_start, outer_len, elem)) =
        resolve_slice_descriptor(ctx, mir_fn, region, slice_arg, state)
    {
        let mid_raw = eval_operand_node(ctx, mir_fn, region, mid_arg, state)?;
        let mid = coerce_node(ctx.func, region, mid_raw, ElemTy::U64);
        emit_subslice_bound_assert(ctx.func, region, buf, mid, outer_len, &mut state.mem);
        let left_start = base_start.unwrap_or_else(|| ctx.ci(region, ElemTy::U64, 0));
        let left = MirVal::Subslice(buf, Some(left_start), mid, elem);
        let right_start = match base_start {
            None => mid,
            Some(st) => ctx.op(region, ElemTy::U64, Op::Add(st, mid)),
        };
        let right_len = ctx.op(region, ElemTy::U64, Op::Sub(outer_len, mid));
        let right = MirVal::Subslice(buf, Some(right_start), right_len, elem);
        write_place(
            ctx,
            mir_fn,
            region,
            dest,
            MirVal::Tuple(vec![left, right]),
            state,
        )?;
        return Ok(true);
    }
    if let Some(MirVal::ConstTable(elem, len, bytes)) =
        eval_deref_arg_opt(ctx, mir_fn, region, slice_arg, state)
        && let Some(sz) = elem_byte_size(elem)
        && bytes.len() == len.saturating_mul(sz)
    {
        let mid_raw = eval_operand_node(ctx, mir_fn, region, mid_arg, state)?;
        if let Some(m) = const_usize_node(ctx.func, mid_raw)
            && m <= len
        {
            let split_byte = m * sz;
            let left = MirVal::ConstTable(elem, m, bytes[..split_byte].to_vec());
            let right = MirVal::ConstTable(elem, len - m, bytes[split_byte..].to_vec());
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Tuple(vec![left, right]),
                state,
            )?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn try_lower_len_or_empty(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    arg: &MirOperand,
    dest: &MirPlace,
    state: &mut LowerState,
    is_empty: bool,
) -> Result<bool, FrontendError> {
    let len_node =
        if let Some((_, _, len, _)) = resolve_slice_descriptor(ctx, mir_fn, region, arg, state) {
            Some(len)
        } else if let Some(val) = eval_deref_arg_opt(ctx, mir_fn, region, arg, state) {
            match val {
                MirVal::ConstTable(_, len, _) | MirVal::SliceMetaLen(len) => {
                    Some(ctx.ci(region, ElemTy::U64, len as i64))
                }
                MirVal::OpaqueSliceLen(id) => Some(id),
                MirVal::SliceIter(_, idx, len, _, _, _, _) if !is_empty => {
                    Some(remaining_len_node(ctx.func, region, idx, len))
                }
                MirVal::ConstSliceIter(_, len, _, idx, _) if !is_empty => {
                    let ln = ctx.ci(region, ElemTy::U64, len as i64);
                    Some(remaining_len_node(ctx.func, region, idx, ln))
                }
                other => resolve_ptr_metadata_len(ctx, mir_fn, region, &other, state, 0),
            }
        } else if let Ok(val) = eval_operand_val(ctx, mir_fn, region, arg, state) {
            resolve_ptr_metadata_len(ctx, mir_fn, region, &val, state, 0)
        } else {
            None
        }
        .or_else(|| {
            fixed_array_operand_len(mir_fn, arg).map(|n| ctx.ci(region, ElemTy::U64, n as i64))
        });

    let Some(l) = len_node else {
        return Ok(false);
    };
    let out = if is_empty {
        let z = ctx.ci(region, ElemTy::U64, 0);
        let eq = ctx.cmp(region, CmpKind::Eq, l, z);
        MirVal::Scalar(eq, ElemTy::Bool)
    } else {
        MirVal::Scalar(l, ElemTy::U64)
    };
    write_place(ctx, mir_fn, region, dest, out, state)?;
    Ok(true)
}
