//! Iterator stepping and checked slice-element lowering for MIR calls.

use super::FnEmit;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId, RegionKind};

use super::super::{MirFn, MirOperand};
use super::eval::eval_operand_val;
use super::place::read_place;
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;

pub(super) fn remaining_len_node(
    func: &mut Function,
    region: RegionId,
    idx: NodeId,
    len: NodeId,
) -> NodeId {
    let in_b = func.cmp(region, CmpKind::Ult, idx, len);
    let rem = func.op(region, ElemTy::U64, Op::Sub(len, idx));
    let z = func.ci(region, ElemTy::U64, 0);
    func.op(
        region,
        ElemTy::U64,
        Op::Select {
            cond: in_b,
            t_val: rem,
            f_val: z,
        },
    )
}

pub(super) fn subslice_to_slice_iter(
    func: &mut Function,
    region: RegionId,
    buf: u8,
    start: Option<NodeId>,
    len: NodeId,
    elem: ElemTy,
    is_mut: bool,
) -> MirVal {
    let offset = start.filter(|&s| super::builtins::const_usize_node(func, s) != Some(0));
    if let Some(lo) = offset
        && let Op::Sub(hi, s) = func.nodes[len].op
        && s == lo
        && matches!(func.nodes[hi].op, Op::SliceLen(b) if b == buf)
    {
        return MirVal::SliceIter(buf, lo, hi, elem, lo, None, is_mut);
    }
    let zero = func.ci(region, ElemTy::U64, 0);
    MirVal::SliceIter(buf, zero, len, elem, zero, offset, is_mut)
}

pub(super) fn unwrap_val_refs(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    val: MirVal,
    state: &mut LowerState,
    depth: usize,
) -> Option<MirVal> {
    if depth >= 16 {
        return None;
    }
    match val {
        MirVal::PtrBox(inner) => unwrap_val_refs(ctx, mir_fn, region, *inner, state, depth + 1),
        MirVal::Ref(target) => {
            if let Some(&buf_id) = state.local_bufs.get(&target) {
                return Some(MirVal::Buf(buf_id));
            }
            let inner = state.locals.get(target).and_then(|v| v.as_ref()).cloned()?;
            unwrap_val_refs(ctx, mir_fn, region, inner, state, depth + 1)
        }
        MirVal::PlaceRef(p) => {
            let inner = read_place(ctx, mir_fn, region, &p, state).ok()?;
            unwrap_val_refs(ctx, mir_fn, region, inner, state, depth + 1)
        }
        other => Some(other),
    }
}

pub(super) fn fixed_array_operand_len(mir_fn: &MirFn, op: &MirOperand) -> Option<usize> {
    let (MirOperand::Copy(p) | MirOperand::Move(p)) = op else {
        return None;
    };
    let ty = if p.projs.is_empty() {
        mir_fn.locals.get(p.local).map(|d| &d.ty)
    } else {
        mir_fn
            .field_hints
            .iter()
            .find(|h| h.place == *p)
            .map(|h| &h.ty)
    };
    match ty {
        Some(
            super::super::MirTy::Ref(_, _, Some(n), false)
            | super::super::MirTy::NonScalarRef(_, Some(n), false),
        ) => Some(*n),
        _ => None,
    }
}

fn fixed_array_local_len_node(
    func: &mut Function,
    region: RegionId,
    mir_fn: &MirFn,
    local: usize,
) -> Option<NodeId> {
    match mir_fn.locals.get(local).map(|d| &d.ty) {
        Some(
            super::super::MirTy::Ref(_, _, Some(n), false)
            | super::super::MirTy::NonScalarRef(_, Some(n), false),
        ) => Some(func.ci(region, ElemTy::U64, *n as i64)),
        _ => None,
    }
}

pub(super) fn resolve_ptr_metadata_len(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    val: &MirVal,
    state: &mut LowerState,
    depth: usize,
) -> Option<NodeId> {
    if depth >= 16 {
        return None;
    }
    match val {
        MirVal::Buf(buf_id) => Some(crate::fe::buf_len_node(ctx.func, region, *buf_id)),
        MirVal::Subslice(_, _, len, _) => Some(*len),
        MirVal::OpaqueSliceLen(id) => Some(*id),
        MirVal::SliceMetaLen(n) => Some(ctx.ci(region, ElemTy::U64, *n as i64)),
        MirVal::ConstTable(_, len, _) => Some(ctx.ci(region, ElemTy::U64, *len as i64)),
        MirVal::SliceIter(_, idx, len, _, _, _, _) => {
            Some(remaining_len_node(ctx.func, region, *idx, *len))
        }
        MirVal::ConstSliceIter(_, len, _, idx, _) => {
            let ln = ctx
                .func
                .push_node(region, ElemTy::U64, Op::ConstInt(*len as i64));
            Some(remaining_len_node(ctx.func, region, *idx, ln))
        }
        MirVal::PtrBox(inner) => {
            resolve_ptr_metadata_len(ctx, mir_fn, region, inner, state, depth + 1)
        }
        MirVal::Ref(target) => {
            if let Some(&buf_id) = state.local_bufs.get(target) {
                return Some(crate::fe::buf_len_node(ctx.func, region, buf_id));
            }
            if let Some(inner) = state.locals.get(*target).and_then(|v| v.as_ref()).cloned()
                && let Some(node) =
                    resolve_ptr_metadata_len(ctx, mir_fn, region, &inner, state, depth + 1)
            {
                return Some(node);
            }
            fixed_array_local_len_node(ctx.func, region, mir_fn, *target)
        }
        MirVal::PlaceRef(p) => {
            if let Ok(inner) = read_place(ctx, mir_fn, region, p, state)
                && let Some(node) =
                    resolve_ptr_metadata_len(ctx, mir_fn, region, &inner, state, depth + 1)
            {
                return Some(node);
            }
            p.projs
                .is_empty()
                .then(|| fixed_array_local_len_node(ctx.func, region, mir_fn, p.local))
                .flatten()
        }
        _ => None,
    }
}

pub(super) fn iter_as_slice_val(
    func: &mut Function,
    region: RegionId,
    val: &MirVal,
) -> Option<MirVal> {
    match val {
        MirVal::SliceIter(buf, idx, len, elem, _, offset, _) => {
            let rem = remaining_len_node(func, region, *idx, *len);
            let start = match offset {
                None => Some(*idx),
                Some(off) => Some(func.op(region, ElemTy::U64, Op::Add(*off, *idx))),
            };
            Some(MirVal::Subslice(*buf, start, rem, *elem))
        }
        MirVal::ConstSliceIter(elem, len, bytes, idx, _) => {
            let Op::ConstInt(c) = func.nodes[*idx].op else {
                return None;
            };
            let pos = usize::try_from(c).ok()?.min(*len);
            let sz = super::const_table::elem_byte_size(*elem)?;
            let off_bytes = pos.checked_mul(sz)?;
            Some(MirVal::ConstTable(
                *elem,
                len - pos,
                bytes.get(off_bytes..)?.to_vec(),
            ))
        }
        MirVal::CharsIter(inner) => iter_as_slice_val(func, region, inner),
        _ => None,
    }
}

pub(super) fn eval_deref_arg_opt(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    state: &mut LowerState,
) -> Option<MirVal> {
    let val = eval_operand_val(ctx, mir_fn, region, op, state).ok()?;
    unwrap_val_refs(ctx, mir_fn, region, val, state, 0)
}

pub(super) fn resolve_iter_target(args: &[MirOperand], state: &LowerState) -> Option<usize> {
    match args.first() {
        Some(MirOperand::Copy(p) | MirOperand::Move(p)) if p.projs.is_empty() => {
            Some(match state.locals.get(p.local).and_then(|v| v.as_ref()) {
                Some(MirVal::Ref(target)) => *target,
                _ => p.local,
            })
        }
        _ => None,
    }
}

fn emit_step_u64(
    func: &mut Function,
    region: RegionId,
    idx: NodeId,
    step: NodeId,
    cond: NodeId,
) -> NodeId {
    let inc = func.op(region, ElemTy::U64, Op::Add(idx, step));
    func.op(
        region,
        ElemTy::U64,
        Op::Select {
            cond,
            t_val: inc,
            f_val: idx,
        },
    )
}

fn resolve_region_arg_node(ctx: &MirCtx<'_>, mut nid: NodeId) -> NodeId {
    let func = &*ctx.func;
    for _ in 0..8 {
        let Some(Op::RegionArg { region, index }) = func.nodes.get(nid).map(|n| &n.op) else {
            break;
        };
        if let Some(&next) = ctx
            .pending_region_inputs
            .get(region)
            .and_then(|v| v.get(*index))
        {
            nid = next;
            continue;
        }
        let next = match func.regions[*region].kind {
            RegionKind::ThetaBody { theta_node } => match &func.nodes[theta_node].op {
                Op::Theta { inputs, .. } => inputs.get(*index).copied(),
                _ => None,
            },
            RegionKind::GammaBranch { gamma_node, .. } => match &func.nodes[gamma_node].op {
                Op::Gamma { inputs, .. } => inputs.get(*index).copied(),
                _ => None,
            },
            _ => None,
        };
        match next {
            Some(n) => nid = n,
            None => break,
        }
    }
    nid
}

fn is_min_of_buf_len(ctx: &MirCtx<'_>, nid: NodeId, buf: u8) -> bool {
    let resolved = resolve_region_arg_node(ctx, nid);
    matches!(
        ctx.func.nodes.get(resolved).map(|n| &n.op),
        Some(Op::Min(a, b))
            if matches!(ctx.func.nodes[resolve_region_arg_node(ctx, *a)].op, Op::SliceLen(id) if id == buf)
                || matches!(ctx.func.nodes[resolve_region_arg_node(ctx, *b)].op, Op::SliceLen(id) if id == buf)
    )
}

fn read_iter_elem_at(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    iter: &MirVal,
    idx_node: NodeId,
    state: &mut LowerState,
) -> Option<(NodeId, NodeId)> {
    match iter {
        MirVal::SliceIter(buf, _, len, elem, _, offset, _) => {
            if let Some(off) = *offset {
                let abs_idx = ctx
                    .func
                    .push_node(region, ElemTy::U64, Op::Add(off, idx_node));
                let in_b =
                    ctx.func
                        .push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Ult, idx_node, *len));
                let buf_len = crate::fe::buf_len_node(ctx.func, region, *buf);
                let (_, v) =
                    emit_checked_slice_get(ctx, region, *buf, abs_idx, buf_len, *elem, state);
                Some((in_b, v))
            } else {
                let buf_len = crate::fe::buf_len_node(ctx.func, region, *buf);
                let resolved_len = resolve_region_arg_node(ctx, *len);
                if matches!(ctx.func.nodes[resolved_len].op, Op::SliceLen(b) if b == *buf) {
                    Some(emit_checked_slice_get(
                        ctx, region, *buf, idx_node, buf_len, *elem, state,
                    ))
                } else if is_min_of_buf_len(ctx, resolved_len, *buf) {
                    Some(emit_checked_slice_get(
                        ctx, region, *buf, idx_node, *len, *elem, state,
                    ))
                } else {
                    let in_b = ctx.func.push_node(
                        region,
                        ElemTy::Bool,
                        Op::Cmp(CmpKind::Ult, idx_node, *len),
                    );
                    let (_, v) =
                        emit_checked_slice_get(ctx, region, *buf, idx_node, buf_len, *elem, state);
                    Some((in_b, v))
                }
            }
        }
        MirVal::ConstSliceIter(elem, len, bytes, _, _) => {
            super::const_table::emit_checked_const_table_get(
                ctx.func, region, *elem, *len, bytes, idx_node,
            )
        }
        _ => None,
    }
}

fn iter_current_idx(iter: &MirVal) -> Option<NodeId> {
    match iter {
        MirVal::SliceIter(_, idx, _, _, _, _, _) | MirVal::ConstSliceIter(_, _, _, idx, _) => {
            Some(*idx)
        }
        _ => None,
    }
}

fn iter_with_pending_step(iter: MirVal, pending_step: NodeId) -> MirVal {
    match iter {
        MirVal::SliceIter(buf, idx, len, elem, _, offset, is_mut) => {
            MirVal::SliceIter(buf, idx, len, elem, pending_step, offset, is_mut)
        }
        MirVal::ConstSliceIter(elem, len, bytes, idx, _) => {
            MirVal::ConstSliceIter(elem, len, bytes, idx, pending_step)
        }
        other => other,
    }
}

fn decode_multibyte_utf8_in_region(
    ctx: &mut MirCtx<'_>,
    br: RegionId,
    iter: &MirVal,
    idx: NodeId,
    b0: NodeId,
    state: &mut LowerState,
) -> Option<(NodeId, NodeId)> {
    let one = ctx.ci(br, ElemTy::U64, 1);
    let two = ctx.ci(br, ElemTy::U64, 2);
    let three = ctx.ci(br, ElemTy::U64, 3);
    let i1 = ctx.op(br, ElemTy::U64, Op::Add(idx, one));
    let i2 = ctx.op(br, ElemTy::U64, Op::Add(idx, two));
    let i3 = ctx.op(br, ElemTy::U64, Op::Add(idx, three));
    let (_, b1_u8) = read_iter_elem_at(ctx, br, iter, i1, state)?;
    let (_, b2_u8) = read_iter_elem_at(ctx, br, iter, i2, state)?;
    let (_, b3_u8) = read_iter_elem_at(ctx, br, iter, i3, state)?;
    let c32 = |func: &mut Function, r: RegionId, v: NodeId| {
        func.op(
            r,
            ElemTy::U32,
            Op::Cast {
                val: v,
                to: ElemTy::U32,
                signed: false,
            },
        )
    };
    let b0_32 = c32(ctx.func, br, b0);
    let b1_32 = c32(ctx.func, br, b1_u8);
    let b2_32 = c32(ctx.func, br, b2_u8);
    let b3_32 = c32(ctx.func, br, b3_u8);
    let m3f = ctx.ci(br, ElemTy::U32, 0x3F);
    let m1f = ctx.ci(br, ElemTy::U32, 0x1F);
    let m0f = ctx.ci(br, ElemTy::U32, 0x0F);
    let m07 = ctx.ci(br, ElemTy::U32, 0x07);
    let s6 = ctx.ci(br, ElemTy::U32, 6);
    let s12 = ctx.ci(br, ElemTy::U32, 12);
    let s18 = ctx.ci(br, ElemTy::U32, 18);
    let c1 = ctx.op(br, ElemTy::U32, Op::BitAnd(b1_32, m3f));
    let c2 = ctx.op(br, ElemTy::U32, Op::BitAnd(b2_32, m3f));
    let c3 = ctx.op(br, ElemTy::U32, Op::BitAnd(b3_32, m3f));

    let h0_2 = ctx.op(br, ElemTy::U32, Op::BitAnd(b0_32, m1f));
    let p0_2 = ctx.op(br, ElemTy::U32, Op::Shl(h0_2, s6));
    let cp2 = ctx.op(br, ElemTy::U32, Op::BitOr(p0_2, c1));

    let h0_3 = ctx.op(br, ElemTy::U32, Op::BitAnd(b0_32, m0f));
    let p0_3 = ctx.op(br, ElemTy::U32, Op::Shl(h0_3, s12));
    let p1_3 = ctx.op(br, ElemTy::U32, Op::Shl(c1, s6));
    let p01_3 = ctx.op(br, ElemTy::U32, Op::BitOr(p0_3, p1_3));
    let cp3 = ctx.op(br, ElemTy::U32, Op::BitOr(p01_3, c2));

    let h0_4 = ctx.op(br, ElemTy::U32, Op::BitAnd(b0_32, m07));
    let p0_4 = ctx.op(br, ElemTy::U32, Op::Shl(h0_4, s18));
    let p1_4 = ctx.op(br, ElemTy::U32, Op::Shl(c1, s12));
    let p2_4 = ctx.op(br, ElemTy::U32, Op::Shl(c2, s6));
    let p01_4 = ctx.op(br, ElemTy::U32, Op::BitOr(p0_4, p1_4));
    let p23_4 = ctx.op(br, ElemTy::U32, Op::BitOr(p2_4, c3));
    let cp4 = ctx.op(br, ElemTy::U32, Op::BitOr(p01_4, p23_4));

    let e0 = ctx.ci(br, ElemTy::U32, 0xE0);
    let f0 = ctx.ci(br, ElemTy::U32, 0xF0);
    let is2 = ctx
        .func
        .push_node(br, ElemTy::Bool, Op::Cmp(CmpKind::Ult, b0_32, e0));
    let is3 = ctx
        .func
        .push_node(br, ElemTy::Bool, Op::Cmp(CmpKind::Ult, b0_32, f0));
    let four = ctx.ci(br, ElemTy::U64, 4);
    let cp34 = ctx.op(
        br,
        ElemTy::U32,
        Op::Select {
            cond: is3,
            t_val: cp3,
            f_val: cp4,
        },
    );
    let cp = ctx.op(
        br,
        ElemTy::U32,
        Op::Select {
            cond: is2,
            t_val: cp2,
            f_val: cp34,
        },
    );
    let st34 = ctx.op(
        br,
        ElemTy::U64,
        Op::Select {
            cond: is3,
            t_val: three,
            f_val: four,
        },
    );
    let step = ctx.op(
        br,
        ElemTy::U64,
        Op::Select {
            cond: is2,
            t_val: two,
            f_val: st34,
        },
    );
    Some((cp, step))
}

fn step_chars_iter(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    inner: MirVal,
    state: &mut LowerState,
) -> Result<(MirVal, NodeId, MirVal), FrontendError> {
    let idx = iter_current_idx(&inner)
        .ok_or_else(|| FrontendError::new("CharsIter missing inner index"))?;
    let (has_next, b0) = read_iter_elem_at(ctx, region, &inner, idx, state)
        .ok_or_else(|| FrontendError::new("CharsIter unsupported backing table"))?;
    let b0_32 = ctx.op(
        region,
        ElemTy::U32,
        Op::Cast {
            val: b0,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let c128 = ctx.ci(region, ElemTy::U32, 0x80);
    let is_ascii = ctx
        .func
        .push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Ult, b0_32, c128));
    let br0 = ctx.func.new_region(
        region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = ctx.func.new_region(
        region,
        RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let mut base_inputs = vec![state.mem, idx, b0];
    let (m0, i0, b0_0) = (
        ctx.func.add_region_arg(br0, ElemTy::MemToken, None),
        ctx.func.add_region_arg(br0, ElemTy::U64, None),
        ctx.func.add_region_arg(br0, ElemTy::U8, None),
    );
    let (m1, _i1, b0_1) = (
        ctx.func.add_region_arg(br1, ElemTy::MemToken, None),
        ctx.func.add_region_arg(br1, ElemTy::U64, None),
        ctx.func.add_region_arg(br1, ElemTy::U8, None),
    );
    let mut br0_iter = inner.clone();
    match &mut br0_iter {
        MirVal::SliceIter(_, _, len, _, _, offset, _) => {
            base_inputs.push(*len);
            *len = ctx.func.add_region_arg(br0, ElemTy::U64, None);
            let _ = ctx.func.add_region_arg(br1, ElemTy::U64, None);
            if let Some(off) = offset {
                base_inputs.push(*off);
                *off = ctx.func.add_region_arg(br0, ElemTy::U64, None);
                let _ = ctx.func.add_region_arg(br1, ElemTy::U64, None);
            }
        }
        MirVal::ConstSliceIter(_, _, _, _, _) => {}
        _ => return Err(FrontendError::new("CharsIter unsupported inner")),
    }
    let mut br0_state = LowerState {
        locals: Vec::new(),
        mem: m0,
        local_bufs: state.local_bufs.clone(),
        storage_live: Default::default(),
        div_assert: None,
        shift_assert: None,
        branch_guard: None,
        nonzero_guards: Default::default(),
    };
    let (cp0, step0) =
        decode_multibyte_utf8_in_region(ctx, br0, &br0_iter, i0, b0_0, &mut br0_state)
            .ok_or_else(|| FrontendError::new("CharsIter multibyte decode failed"))?;
    ctx.func.set_results(br0, vec![cp0, step0, br0_state.mem]);

    let cp1 = ctx.op(
        br1,
        ElemTy::U32,
        Op::Cast {
            val: b0_1,
            to: ElemTy::U32,
            signed: false,
        },
    );
    let step1 = ctx.ci(br1, ElemTy::U64, 1);
    ctx.func.set_results(br1, vec![cp1, step1, m1]);

    let g = ctx.op(
        region,
        ElemTy::U32,
        Op::Gamma {
            pred: is_ascii,
            inputs: base_inputs,
            branches: vec![br0, br1],
            output_tys: vec![ElemTy::U32, ElemTy::U64, ElemTy::MemToken],
        },
    );
    let ch = ctx
        .func
        .push_node(region, ElemTy::U32, Op::Project { owner: g, index: 0 });
    let step = ctx
        .func
        .push_node(region, ElemTy::U64, Op::Project { owner: g, index: 1 });
    state.mem = ctx
        .func
        .push_node(region, ElemTy::MemToken, Op::Project { owner: g, index: 2 });
    let next_idx = emit_step_u64(ctx.func, region, idx, step, has_next);
    Ok((
        MirVal::CharsIter(Box::new(iter_with_pending_step(inner, next_idx))),
        has_next,
        MirVal::Scalar(ch, ElemTy::U32),
    ))
}

pub(super) fn step_iterator(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    iter: MirVal,
    callee_hint: &str,
    state: &mut LowerState,
) -> Result<(MirVal, NodeId, MirVal), FrontendError> {
    step_iterator_inner(ctx, region, iter, callee_hint, state, false)
}

pub(super) fn step_iterator_in_bounds(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    iter: MirVal,
    callee_hint: &str,
    state: &mut LowerState,
) -> Result<(MirVal, NodeId, MirVal), FrontendError> {
    step_iterator_inner(ctx, region, iter, callee_hint, state, true)
}

fn step_iterator_inner(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    iter: MirVal,
    callee_hint: &str,
    state: &mut LowerState,
    trusted_in_bounds: bool,
) -> Result<(MirVal, NodeId, MirVal), FrontendError> {
    match iter {
        MirVal::Range(cur, end, ty, _) => {
            let cmp = cmp_kind_lt(ty.is_unsigned());
            let has_next = ctx
                .func
                .push_node(region, ElemTy::Bool, Op::Cmp(cmp, cur, end));
            let one = ctx.ci(region, ty, 1);
            let inc = ctx.op(region, ty, Op::Add(cur, one));
            let next_cur = ctx.op(
                region,
                ty,
                Op::Select {
                    cond: has_next,
                    t_val: inc,
                    f_val: cur,
                },
            );
            Ok((
                MirVal::Range(cur, end, ty, next_cur),
                has_next,
                MirVal::Scalar(cur, ty),
            ))
        }
        MirVal::SliceIter(buf, idx, len, elem, _, offset, is_mut) => {
            let resolved_len = resolve_region_arg_node(ctx, len);
            let direct_ok = trusted_in_bounds
                && offset.is_none()
                && !is_mut
                && (matches!(ctx.func.nodes[resolved_len].op, Op::SliceLen(b) if b == buf)
                    || is_min_of_buf_len(ctx, resolved_len, buf));
            let (has_next, out_v, next_idx) = if direct_ok {
                let buf_len = crate::fe::buf_len_node(ctx.func, region, buf);
                let chk =
                    ctx.func
                        .push_node(region, ElemTy::U64, Op::BoundsCheck { idx, len: buf_len });
                let loaded = ctx.op(
                    region,
                    elem,
                    Op::Load {
                        mem: state.mem,
                        buf,
                        idx: chk,
                    },
                );
                ctx.func.bind_proof_guard(region, loaded, chk);
                let one = ctx.ci(region, ElemTy::U64, 1);
                let inc = ctx.func.op(region, ElemTy::U64, Op::Add(idx, one));
                (ctx.ci(region, ElemTy::Bool, 1), loaded, inc)
            } else {
                let (hn, ov) = read_iter_elem_at(ctx, region, &iter, idx, state)
                    .ok_or_else(|| FrontendError::new("slice iter unsupported backing"))?;
                let one = ctx.ci(region, ElemTy::U64, 1);
                (hn, ov, emit_step_u64(ctx.func, region, idx, one, hn))
            };
            let item = if is_mut {
                let (raw_idx, guard_len) = match offset {
                    Some(off) => (
                        ctx.op(region, ElemTy::U64, Op::Add(off, idx)),
                        crate::fe::buf_len_node(ctx.func, region, buf),
                    ),
                    None => (idx, crate::fe::buf_len_node(ctx.func, region, buf)),
                };
                MirVal::MutSliceElem {
                    buf,
                    idx: raw_idx,
                    len: guard_len,
                    elem,
                    val: out_v,
                }
            } else {
                MirVal::BorrowedScalar(out_v, elem)
            };
            Ok((iter_with_pending_step(iter, next_idx), has_next, item))
        }
        MirVal::ConstSliceIter(elem, _, _, idx, _) => {
            let (has_next, out_v) = read_iter_elem_at(ctx, region, &iter, idx, state)
                .ok_or_else(|| FrontendError::new("slice iter unsupported backing"))?;
            let one = ctx.ci(region, ElemTy::U64, 1);
            let next_idx = emit_step_u64(ctx.func, region, idx, one, has_next);
            Ok((
                iter_with_pending_step(iter, next_idx),
                has_next,
                MirVal::BorrowedScalar(out_v, elem),
            ))
        }
        MirVal::CharsIter(inner) => step_chars_iter(ctx, region, *inner, state),
        MirVal::SliceChunks(buf, idx, len, chunk_size, static_chunk, elem, _) => {
            Ok(super::builtins::step_slice_chunks(
                ctx.func,
                region,
                callee_hint,
                buf,
                idx,
                len,
                chunk_size,
                static_chunk,
                elem,
            ))
        }
        MirVal::EnumerateIter(count, _, inner) => {
            let (next_inner, has_next, item) =
                step_iterator_inner(ctx, region, *inner, callee_hint, state, trusted_in_bounds)?;
            let one = ctx.ci(region, ElemTy::U64, 1);
            let inc = ctx.op(region, ElemTy::U64, Op::Add(count, one));
            let next_count = ctx.op(
                region,
                ElemTy::U64,
                Op::Select {
                    cond: has_next,
                    t_val: inc,
                    f_val: count,
                },
            );
            Ok((
                MirVal::EnumerateIter(count, next_count, Box::new(next_inner)),
                has_next,
                MirVal::Tuple(vec![MirVal::Scalar(count, ElemTy::U64), item]),
            ))
        }
        MirVal::CopiedIter(inner) => {
            let (next_inner, has_next, item) =
                step_iterator_inner(ctx, region, *inner, callee_hint, state, trusted_in_bounds)?;
            let copied_item = match item {
                MirVal::BorrowedScalar(n, ty)
                | MirVal::MutSliceElem {
                    val: n, elem: ty, ..
                } => MirVal::Scalar(n, ty),
                other => other,
            };
            Ok((
                MirVal::CopiedIter(Box::new(next_inner)),
                has_next,
                copied_item,
            ))
        }
        MirVal::ZipIter(a, b) => {
            let (next_a, has_a, item_a) =
                step_iterator_inner(ctx, region, *a, callee_hint, state, trusted_in_bounds)?;
            let (next_b, has_b, item_b) =
                step_iterator_inner(ctx, region, *b, callee_hint, state, trusted_in_bounds)?;
            let has_next = ctx
                .func
                .push_node(region, ElemTy::Bool, Op::BitAnd(has_a, has_b));
            Ok((
                MirVal::ZipIter(Box::new(next_a), Box::new(next_b)),
                has_next,
                MirVal::Tuple(vec![item_a, item_b]),
            ))
        }
        other => Err(FrontendError::new(format!(
            "unsupported iterator {other:?}"
        ))),
    }
}

pub(super) fn mir_callee_method(callee: &str) -> &str {
    let base = match callee.rsplit_once("::<") {
        Some((head, tail)) if tail.ends_with('>') => head,
        _ => callee,
    };
    base.rsplit("::").next().unwrap_or(base)
}

const fn cmp_kind_lt(unsigned: bool) -> crate::ir::CmpKind {
    if unsigned {
        crate::ir::CmpKind::Ult
    } else {
        crate::ir::CmpKind::Lt
    }
}

pub(super) fn emit_checked_slice_get(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    buf: u8,
    idx: NodeId,
    len: NodeId,
    elem: ElemTy,
    state: &mut LowerState,
) -> (NodeId, NodeId) {
    let (in_bounds, loaded) =
        emit_checked_slice_access(ctx, region, buf, idx, len, elem, None, state);
    (in_bounds, loaded.expect("load result"))
}

pub(super) fn emit_checked_slice_store(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    buf: u8,
    idx: NodeId,
    len: NodeId,
    val_node: NodeId,
    state: &mut LowerState,
) {
    let elem = ctx.func.nodes[val_node].ty;
    let _ = emit_checked_slice_access(ctx, region, buf, idx, len, elem, Some(val_node), state);
}

fn emit_checked_slice_access(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    buf: u8,
    idx: NodeId,
    len: NodeId,
    elem: ElemTy,
    store_val: Option<NodeId>,
    state: &mut LowerState,
) -> (NodeId, Option<NodeId>) {
    let in_bounds = ctx.cmp(region, crate::ir::CmpKind::Ult, idx, len);
    let br0 = ctx.func.new_region(
        region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 0,
        },
    );
    let br1 = ctx.func.new_region(
        region,
        crate::ir::RegionKind::GammaBranch {
            gamma_node: 0,
            branch_idx: 1,
        },
    );
    let m0 = ctx.func.add_region_arg(br0, ElemTy::MemToken, None);
    let _i0 = ctx.func.add_region_arg(br0, ElemTy::U64, None);
    let _l0 = ctx.func.add_region_arg(br0, ElemTy::U64, None);
    let _v0 = store_val.map(|v| ctx.func.add_region_arg(br0, ctx.func.nodes[v].ty, None));

    let m1 = ctx.func.add_region_arg(br1, ElemTy::MemToken, None);
    let i1 = ctx.func.add_region_arg(br1, ElemTy::U64, None);
    let l1 = ctx.func.add_region_arg(br1, ElemTy::U64, None);
    let v1 = store_val.map(|v| ctx.func.add_region_arg(br1, ctx.func.nodes[v].ty, None));
    let chk = ctx
        .func
        .push_node(br1, ElemTy::U64, Op::BoundsCheck { idx: i1, len: l1 });

    let mut inputs = vec![state.mem, idx, len];
    if let Some(val_node) = store_val {
        inputs.push(val_node);
        ctx.func.set_results(br0, vec![m0]);
        let stored = ctx.op(
            br1,
            ElemTy::MemToken,
            Op::Store {
                mem: m1,
                buf,
                idx: chk,
                val: v1.expect("store val arg"),
            },
        );
        ctx.func.bind_proof_guard(br1, stored, chk);
        ctx.func.set_results(br1, vec![stored]);
        let g = ctx.op(
            region,
            ElemTy::MemToken,
            Op::Gamma {
                pred: in_bounds,
                inputs,
                branches: vec![br0, br1],
                output_tys: vec![ElemTy::MemToken],
            },
        );
        state.mem =
            ctx.func
                .push_node(region, ElemTy::MemToken, Op::Project { owner: g, index: 0 });
        return (in_bounds, None);
    }

    let z0 = if elem == ElemTy::F64 {
        ctx.op(br0, elem, Op::ConstF64(0))
    } else if elem == ElemTy::F32 {
        ctx.op(br0, elem, Op::ConstF32(0))
    } else {
        ctx.ci(br0, elem, 0)
    };
    ctx.func.set_results(br0, vec![z0, m0]);
    let loaded = ctx.op(
        br1,
        elem,
        Op::Load {
            mem: m1,
            buf,
            idx: chk,
        },
    );
    ctx.func.bind_proof_guard(br1, loaded, chk);
    ctx.func.set_results(br1, vec![loaded, m1]);

    let g = ctx.op(
        region,
        elem,
        Op::Gamma {
            pred: in_bounds,
            inputs,
            branches: vec![br0, br1],
            output_tys: vec![elem, ElemTy::MemToken],
        },
    );
    let out_v = ctx
        .func
        .push_node(region, elem, Op::Project { owner: g, index: 0 });
    state.mem = ctx
        .func
        .push_node(region, ElemTy::MemToken, Op::Project { owner: g, index: 1 });
    (in_bounds, Some(out_v))
}
