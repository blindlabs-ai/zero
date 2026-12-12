//! Place projection and buffer resolution for MIR lowering.

use super::FnEmit;
use crate::ir::host_effect::{
    MIR_OPAQUE_CONST_INDEX, MIR_OPAQUE_DEREF, MIR_OPAQUE_DOWNCAST, MIR_OPAQUE_ENUM_FIELD,
    MIR_OPAQUE_FIELD, MIR_OPAQUE_INDEX,
};
use crate::ir::{ElemTy, NodeId, Op, RegionId};

use super::super::{MirFn, MirOperand, MirPlace, MirProj};
use super::place_host::{emit_host_val_and_barrier, emit_opaque_proj, opaque_top_val_for_ty};
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;

pub(super) fn read_place(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    place: &MirPlace,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    read_place_depth(ctx, mir_fn, region, place, state, 0)
}

fn read_place_depth(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    place: &MirPlace,
    state: &mut LowerState,
    depth: usize,
) -> Result<MirVal, FrontendError> {
    if depth > 16 {
        return Err(FrontendError::new(format!(
            "MIR PlaceRef deref cycle on _{}",
            place.local
        )));
    }
    if place.projs.is_empty() {
        return read_local_or_init(ctx, mir_fn, region, place.local, state);
    }
    let has_buf_or_subslice = state.local_bufs.contains_key(&place.local)
        || matches!(
            state.locals.get(place.local),
            Some(Some(MirVal::Subslice(_, _, _, _) | MirVal::Ref(_)))
        );
    if state.local_bufs.contains_key(&place.local)
        && matches!(state.locals.get(place.local), Some(Some(MirVal::Ref(_))))
    {
        if place.projs.as_slice() == [MirProj::Deref, MirProj::Field(0)] {
            if is_scalar_field0_wrapper(mir_fn, place.local) {
                let zero = ctx.func.push_node(region, ElemTy::U64, Op::ConstInt(0));
                return read_buf_idx_node(ctx, region, place.local, zero, state);
            }
            return Ok(MirVal::Ref(place.local));
        }
        if let [MirProj::Deref, MirProj::Field(0), MirProj::Index(idx_local)] =
            place.projs.as_slice()
        {
            return read_buf_index(ctx, region, place.local, *idx_local, state);
        }
        if let [MirProj::Deref, MirProj::Field(0), MirProj::ConstIndex(c)] = place.projs.as_slice()
        {
            let cnode = ctx
                .func
                .push_node(region, ElemTy::U64, Op::ConstInt(*c as i64));
            return read_buf_idx_node(ctx, region, place.local, cnode, state);
        }
    }
    if has_buf_or_subslice
        && place.projs.len() == 2
        && matches!(place.projs[0], MirProj::Deref)
        && matches!(place.projs[1], MirProj::Index(_))
    {
        if let MirProj::Index(idx_local) = place.projs[1] {
            return read_buf_index(ctx, region, place.local, idx_local, state);
        }
    }
    if has_buf_or_subslice && place.projs.len() == 1 {
        if let MirProj::Index(idx_local) = place.projs[0] {
            return read_buf_index(ctx, region, place.local, idx_local, state);
        }
    }

    let mut cur = read_local_or_init(ctx, mir_fn, region, place.local, state)?;
    for proj in &place.projs {
        cur = match proj {
            MirProj::Deref => match cur {
                MirVal::BorrowedScalar(n, ty) => MirVal::Scalar(n, ty),
                MirVal::MutSliceElem { val, elem, .. } => MirVal::Scalar(val, elem),
                MirVal::PtrBox(inner) => *inner,
                ct @ (MirVal::ConstTable(_, _, _)
                | MirVal::SliceMetaLen(_)
                | MirVal::Subslice(_, _, _, _)) => ct,
                MirVal::Ref(target) => {
                    if state.local_bufs.contains_key(&target) {
                        MirVal::Ref(target)
                    } else {
                        read_local_or_init(ctx, mir_fn, region, target, state)?
                    }
                }
                MirVal::PlaceRef(inner) => {
                    read_place_depth(ctx, mir_fn, region, &inner, state, depth + 1)?
                }
                ref other if ctx.permissive => {
                    emit_opaque_proj(ctx, region, other, MIR_OPAQUE_DEREF, state)
                }
                _ => {
                    return Err(FrontendError::new(format!(
                        "unsupported deref _{}",
                        place.local
                    )));
                }
            },
            MirProj::Field(field) => match cur {
                MirVal::Ref(target) => {
                    if *field == 0
                        && state.local_bufs.contains_key(&target)
                        && !is_scalar_field0_wrapper(mir_fn, target)
                    {
                        MirVal::Ref(target)
                    } else {
                        match read_local_or_init(ctx, mir_fn, region, target, state)? {
                            MirVal::Tuple(items) => {
                                if let Some(v) = items.get(*field).cloned() {
                                    v
                                } else if ctx.permissive {
                                    opaque_top_val_for_ty(ctx, region, None, state)
                                } else {
                                    return Err(FrontendError::new(format!(
                                        "tuple field {field} OOB"
                                    )));
                                }
                            }
                            MirVal::PtrBox(inner) => match *inner {
                                MirVal::Tuple(items) => {
                                    if let Some(v) = items.get(*field).cloned() {
                                        v
                                    } else if ctx.permissive {
                                        opaque_top_val_for_ty(ctx, region, None, state)
                                    } else {
                                        return Err(FrontendError::new(format!(
                                            "tuple field {field} OOB"
                                        )));
                                    }
                                }
                                ref other if ctx.permissive => {
                                    emit_opaque_proj(ctx, region, other, MIR_OPAQUE_FIELD, state)
                                }
                                _ => {
                                    return Err(FrontendError::new(format!(
                                        "field access on non-tuple _{}",
                                        place.local
                                    )));
                                }
                            },
                            ref other if ctx.permissive => {
                                emit_opaque_proj(ctx, region, other, MIR_OPAQUE_FIELD, state)
                            }
                            _ => {
                                return Err(FrontendError::new(format!(
                                    "field access on non-tuple _{}",
                                    place.local
                                )));
                            }
                        }
                    }
                }
                MirVal::Tuple(items) => {
                    if let Some(v) = items.get(*field).cloned() {
                        v
                    } else if ctx.permissive {
                        opaque_top_val_for_ty(ctx, region, None, state)
                    } else {
                        return Err(FrontendError::new(format!("tuple field {field} OOB")));
                    }
                }
                MirVal::Enum(_, payload) => match *payload {
                    MirVal::Tuple(items) => {
                        if let Some(v) = items.get(*field).cloned() {
                            v
                        } else if ctx.permissive {
                            opaque_top_val_for_ty(ctx, region, None, state)
                        } else {
                            return Err(FrontendError::new(format!("enum field {field} OOB")));
                        }
                    }
                    other if *field == 0 => other,
                    ref other if ctx.permissive => {
                        emit_opaque_proj(ctx, region, other, MIR_OPAQUE_ENUM_FIELD, state)
                    }
                    _ => return Err(FrontendError::new(format!("enum field {field} OOB"))),
                },
                MirVal::Option(_, payload) if *field == 0 => *payload,
                ref other if ctx.permissive => {
                    emit_opaque_proj(ctx, region, other, MIR_OPAQUE_FIELD, state)
                }
                _ => {
                    return Err(FrontendError::new(format!(
                        "field access on non-tuple _{}",
                        place.local
                    )));
                }
            },
            MirProj::Downcast(variant) => match cur {
                MirVal::Option(_, _) | MirVal::Enum(_, _) => cur,
                MirVal::Either(_, v0, v1) => {
                    let short = variant.rsplit("::").next().unwrap_or(variant);
                    let selected = if matches!(short, "Err" | "Break") {
                        *v1
                    } else {
                        *v0
                    };
                    MirVal::Tuple(vec![selected])
                }
                ref other if ctx.permissive => {
                    emit_opaque_proj(ctx, region, other, MIR_OPAQUE_DOWNCAST, state)
                }
                _ => {
                    return Err(FrontendError::new(format!(
                        "downcast on non-option _{} (ty {:?})",
                        place.local,
                        mir_fn.locals.get(place.local).map(|d| &d.ty)
                    )));
                }
            },
            MirProj::Index(idx_local) => match cur {
                MirVal::Ref(target) => read_buf_index(ctx, region, target, *idx_local, state)?,
                MirVal::Buf(buf_id) => {
                    let idx_node = read_idx_local(*idx_local, state)?;
                    read_buf_id_idx_node(ctx, region, buf_id, idx_node, state)
                }
                MirVal::Subslice(buf, start, len, elem) => {
                    let idx_node = read_idx_local(*idx_local, state)?;
                    read_subslice_idx_node(ctx, region, (buf, start, len, elem), idx_node, state)
                }
                MirVal::ConstTable(elem, len, ref bytes) => {
                    let idx_node = read_idx_local(*idx_local, state)?;
                    if let Some(v) = super::const_table::eval_const_table_index(
                        ctx.func, region, elem, len, bytes, idx_node,
                    ) {
                        v
                    } else if ctx.permissive {
                        emit_opaque_proj(
                            ctx,
                            region,
                            &MirVal::Scalar(idx_node, ElemTy::U64),
                            MIR_OPAQUE_INDEX,
                            state,
                        )
                    } else {
                        return Err(FrontendError::new("const table index out of range"));
                    }
                }
                MirVal::Tuple(ref items) => {
                    let idx_node = read_idx_local(*idx_local, state)?;
                    if let Some(v) =
                        super::bit_bytes::read_tuple_index(ctx.func, region, items, idx_node)
                    {
                        v
                    } else if ctx.permissive {
                        emit_opaque_proj(
                            ctx,
                            region,
                            &MirVal::Scalar(idx_node, ElemTy::U64),
                            MIR_OPAQUE_INDEX,
                            state,
                        )
                    } else {
                        return Err(FrontendError::new("tuple index out of range"));
                    }
                }
                ref other if ctx.permissive => {
                    emit_opaque_proj(ctx, region, other, MIR_OPAQUE_INDEX, state)
                }
                _ => {
                    return Err(FrontendError::new(format!(
                        "local _{} does not point to a buffer",
                        place.local
                    )));
                }
            },
            MirProj::ConstIndex(cidx) => {
                let cnode = ctx
                    .func
                    .push_node(region, ElemTy::U64, Op::ConstInt(*cidx as i64));
                match cur {
                    MirVal::Ref(target) => read_buf_idx_node(ctx, region, target, cnode, state)?,
                    MirVal::Buf(buf_id) => read_buf_id_idx_node(ctx, region, buf_id, cnode, state),
                    MirVal::Subslice(buf, start, len, elem) => {
                        read_subslice_idx_node(ctx, region, (buf, start, len, elem), cnode, state)
                    }
                    MirVal::ConstTable(elem, len, ref bytes) => {
                        if let Some(v) = super::const_table::eval_const_table_index(
                            ctx.func, region, elem, len, bytes, cnode,
                        ) {
                            v
                        } else if ctx.permissive {
                            emit_opaque_proj(
                                ctx,
                                region,
                                &MirVal::Scalar(cnode, ElemTy::U64),
                                MIR_OPAQUE_CONST_INDEX,
                                state,
                            )
                        } else {
                            return Err(FrontendError::new("const table index OOB"));
                        }
                    }
                    MirVal::Tuple(items) => {
                        if let Some(v) = items.get(*cidx).cloned() {
                            v
                        } else if ctx.permissive {
                            opaque_top_val_for_ty(ctx, region, None, state)
                        } else {
                            return Err(FrontendError::new(format!(
                                "tuple const index {cidx} OOB"
                            )));
                        }
                    }
                    ref other if ctx.permissive => {
                        emit_opaque_proj(ctx, region, other, MIR_OPAQUE_CONST_INDEX, state)
                    }
                    _ => return Err(FrontendError::new("const index on unsupported value")),
                }
            }
        };
    }
    Ok(cur)
}

fn read_local_or_init(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    id: usize,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    if let Some(Some(v)) = state.locals.get(id) {
        return Ok(v.clone());
    }
    if ctx.permissive {
        let val = opaque_top_val_for_ty(ctx, region, mir_fn.locals.get(id).map(|d| &d.ty), state);
        while state.locals.len() <= id {
            state.locals.push(None);
        }
        state.locals[id] = Some(val.clone());
        return Ok(val);
    }
    Err(FrontendError::new(format!("uninitialized local _{id}")))
}

fn read_idx_local(idx_local: usize, state: &LowerState) -> Result<NodeId, FrontendError> {
    match state.locals.get(idx_local).and_then(|v| v.as_ref()) {
        Some(MirVal::Scalar(id, _)) => Ok(*id),
        _ => Err(FrontendError::new(format!(
            "missing index local _{idx_local}"
        ))),
    }
}

fn read_buf_index(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    base: usize,
    idx_local: usize,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    let idx_node = read_idx_local(idx_local, state)?;
    read_buf_idx_node(ctx, region, base, idx_node, state)
}

fn emit_checked_buf_op(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    buf_id: u8,
    idx_node: NodeId,
    store_val: Option<NodeId>,
    state: &mut LowerState,
) -> MirVal {
    let elem = ctx.func.bufs[usize::from(buf_id)].elem_ty;
    let len_node = crate::fe::buf_len_node(ctx.func, region, buf_id);
    let checked = ctx.op(
        region,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: idx_node,
            len: len_node,
        },
    );
    if let Some(val_node) = store_val {
        let stored = ctx.op(
            region,
            ElemTy::MemToken,
            Op::Store {
                mem: state.mem,
                buf: buf_id,
                idx: checked,
                val: val_node,
            },
        );
        ctx.func.bind_proof_guard(region, stored, checked);
        state.mem = stored;
        MirVal::Unit
    } else {
        let loaded = ctx.op(
            region,
            elem,
            Op::Load {
                mem: state.mem,
                buf: buf_id,
                idx: checked,
            },
        );
        ctx.func.bind_proof_guard(region, loaded, checked);
        MirVal::Scalar(loaded, elem)
    }
}

fn resolve_local_or_place_buf(base: usize, state: &LowerState) -> Result<u8, FrontendError> {
    resolve_local_buf(base, state).or_else(|_| {
        resolve_place_buf_depth(
            &MirPlace {
                local: base,
                projs: Vec::new(),
            },
            state,
            0,
        )
    })
}

fn read_buf_id_idx_node(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    buf_id: u8,
    idx_node: NodeId,
    state: &mut LowerState,
) -> MirVal {
    emit_checked_buf_op(ctx, region, buf_id, idx_node, None, state)
}

fn read_subslice_idx_node(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    (buf, start, len, elem): (u8, Option<NodeId>, NodeId, ElemTy),
    idx_node: NodeId,
    state: &mut LowerState,
) -> MirVal {
    let sub_chk = ctx.op(region, ElemTy::U64, Op::BoundsCheck { idx: idx_node, len });
    if let Some(st) = start {
        let abs_idx = ctx
            .func
            .push_node(region, ElemTy::U64, Op::Add(st, sub_chk));
        let buf_len = crate::fe::buf_len_node(ctx.func, region, buf);
        let (_, loaded) =
            super::iter::emit_checked_slice_get(ctx, region, buf, abs_idx, buf_len, elem, state);
        MirVal::Scalar(loaded, elem)
    } else {
        let loaded = ctx.op(
            region,
            elem,
            Op::Load {
                mem: state.mem,
                buf,
                idx: sub_chk,
            },
        );
        ctx.func.bind_proof_guard(region, loaded, sub_chk);
        MirVal::Scalar(loaded, elem)
    }
}

fn read_buf_idx_node(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    base: usize,
    idx_node: NodeId,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    if let Some(sub) = resolve_local_subslice(base, state) {
        return Ok(read_subslice_idx_node(ctx, region, sub, idx_node, state));
    }
    let Ok(buf_id) = resolve_local_or_place_buf(base, state) else {
        if ctx.permissive {
            return Ok(emit_opaque_proj(
                ctx,
                region,
                &MirVal::Scalar(idx_node, ElemTy::U64),
                MIR_OPAQUE_INDEX,
                state,
            ));
        }
        return Err(FrontendError::new(format!(
            "local _{base} does not point to a buffer"
        )));
    };
    Ok(read_buf_id_idx_node(ctx, region, buf_id, idx_node, state))
}

pub(super) fn write_place(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    place: &MirPlace,
    val: MirVal,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    write_place_depth(ctx, mir_fn, region, place, val, state, 0)
}

fn write_place_depth(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    place: &MirPlace,
    val: MirVal,
    state: &mut LowerState,
    depth: usize,
) -> Result<(), FrontendError> {
    if depth > 16 {
        return Err(FrontendError::new(format!(
            "MIR PlaceRef write cycle on _{}",
            place.local
        )));
    }
    if place.projs.is_empty() {
        while state.locals.len() <= place.local {
            state.locals.push(None);
        }
        if let MirVal::Buf(buf_id) = val {
            state.local_bufs.insert(place.local, buf_id);
            state.locals[place.local] = Some(MirVal::Ref(place.local));
            return Ok(());
        }
        state.locals[place.local] = Some(val);
        return Ok(());
    }
    let is_ref_buf = state.local_bufs.contains_key(&place.local)
        && matches!(state.locals.get(place.local), Some(Some(MirVal::Ref(_))));
    let index_proj = match place.projs.as_slice() {
        [MirProj::Deref, MirProj::Index(i)] | [MirProj::Index(i)] => {
            Some(read_idx_local(*i, state)?)
        }
        [MirProj::Deref, MirProj::Field(0), MirProj::Index(i)] if is_ref_buf => {
            Some(read_idx_local(*i, state)?)
        }
        [MirProj::Deref, MirProj::ConstIndex(c)] | [MirProj::ConstIndex(c)] => Some(
            ctx.func
                .push_node(region, ElemTy::U64, Op::ConstInt(*c as i64)),
        ),
        [MirProj::Deref, MirProj::Field(0), MirProj::ConstIndex(c)] if is_ref_buf => Some(
            ctx.func
                .push_node(region, ElemTy::U64, Op::ConstInt(*c as i64)),
        ),
        [MirProj::Deref, MirProj::Field(0)] if is_ref_buf => {
            Some(ctx.func.push_node(region, ElemTy::U64, Op::ConstInt(0)))
        }
        _ => None,
    };
    if let Some(idx_node) = index_proj {
        return write_buf_idx_node(ctx, region, place.local, idx_node, val, state);
    }

    if let Some((last, prefix)) = place.projs.split_last()
        && matches!(last, MirProj::Index(_) | MirProj::ConstIndex(_))
    {
        let prefix_place = MirPlace {
            local: place.local,
            projs: prefix.to_vec(),
        };
        if let Ok(buf_id) = resolve_place_buf_depth(&prefix_place, state, depth + 1) {
            let idx_node = match last {
                MirProj::Index(i) => read_idx_local(*i, state)?,
                MirProj::ConstIndex(c) => {
                    ctx.func
                        .push_node(region, ElemTy::U64, Op::ConstInt(*c as i64))
                }
                _ => unreachable!(),
            };
            return write_buf_id_idx_node(ctx, region, buf_id, idx_node, val, state);
        }
    }

    if place.projs.first() == Some(&MirProj::Deref) {
        if place.projs.len() == 1
            && let Some(Some(MirVal::MutSliceElem {
                buf,
                idx,
                len,
                elem,
                ..
            })) = state.locals.get(place.local).cloned()
        {
            let val_node = match val {
                MirVal::Scalar(id, _) => id,
                _ => {
                    return Err(FrontendError::new("store non-scalar into mut slice elem"));
                }
            };
            let coerced =
                crate::fe::kernel_fe::shared::coerce_node(ctx.func, region, val_node, elem);
            let chk = ctx.op(region, ElemTy::U64, Op::BoundsCheck { idx, len });
            let stored = ctx.op(
                region,
                ElemTy::MemToken,
                Op::Store {
                    mem: state.mem,
                    buf,
                    idx: chk,
                    val: coerced,
                },
            );
            ctx.func.bind_proof_guard(region, stored, chk);
            state.mem = stored;
            state.locals[place.local] = Some(MirVal::MutSliceElem {
                buf,
                idx,
                len,
                elem,
                val: coerced,
            });
            return Ok(());
        }
        if let Some(Some(MirVal::PlaceRef(inner))) = state.locals.get(place.local).cloned() {
            let mut combined = inner;
            combined.projs.extend(place.projs[1..].iter().cloned());
            return write_place_depth(ctx, mir_fn, region, &combined, val, state, depth + 1);
        }
        if let Some(Some(MirVal::Ref(target))) = state.locals.get(place.local).cloned() {
            let mut combined = MirPlace {
                local: target,
                projs: Vec::new(),
            };
            combined.projs.extend(place.projs[1..].iter().cloned());
            return write_place_depth(ctx, mir_fn, region, &combined, val, state, depth + 1);
        }
    }

    if ctx.permissive
        || matches!(
            state.locals.get(place.local),
            Some(Some(MirVal::PtrBox(_) | MirVal::Tuple(_)))
        )
    {
        while state.locals.len() <= place.local {
            state.locals.push(None);
        }
        let existing = state.locals[place.local].take();
        let updated = update_nested_val(existing, &place.projs, val);
        state.locals[place.local] = Some(updated);
        return Ok(());
    }
    Err(FrontendError::new(format!(
        "unsupported write place {place:?} in {}",
        mir_fn.name
    )))
}

fn update_nested_val(existing: Option<MirVal>, projs: &[MirProj], val: MirVal) -> MirVal {
    if projs.is_empty() {
        return val;
    }
    match &projs[0] {
        MirProj::Deref => match existing {
            Some(MirVal::PtrBox(inner)) => {
                MirVal::PtrBox(Box::new(update_nested_val(Some(*inner), &projs[1..], val)))
            }
            other => update_nested_val(other, &projs[1..], val),
        },
        MirProj::Downcast(_) => match existing {
            Some(MirVal::Enum(disc, payload)) => MirVal::Enum(
                disc,
                Box::new(update_nested_val(Some(*payload), &projs[1..], val)),
            ),
            Some(MirVal::Option(is_some, payload)) => MirVal::Option(
                is_some,
                Box::new(update_nested_val(Some(*payload), &projs[1..], val)),
            ),
            other => update_nested_val(other, &projs[1..], val),
        },
        MirProj::Field(idx) => {
            if let Some(MirVal::Enum(disc, payload)) = existing {
                let updated_payload = update_nested_val(Some(*payload), projs, val);
                return MirVal::Enum(disc, Box::new(updated_payload));
            }
            let mut items = match existing {
                Some(MirVal::Tuple(v)) => v,
                Some(other) if *idx == 0 => vec![other],
                _ => Vec::new(),
            };
            while items.len() <= *idx {
                items.push(MirVal::Unit);
            }
            let inner = items[*idx].clone();
            items[*idx] = update_nested_val(Some(inner), &projs[1..], val);
            MirVal::Tuple(items)
        }
        MirProj::Index(_) | MirProj::ConstIndex(_) => val,
    }
}

fn extract_store_scalar_or_barrier(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    idx_node: NodeId,
    val: MirVal,
    state: &mut LowerState,
) -> Result<Option<NodeId>, FrontendError> {
    match val {
        MirVal::Scalar(id, _) => Ok(Some(id)),
        _ if ctx.permissive => {
            let _ = emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::U64,
                MIR_OPAQUE_INDEX,
                vec![idx_node],
                state,
            );
            Ok(None)
        }
        _ => Err(FrontendError::new("store non-scalar into buffer")),
    }
}

fn write_buf_idx_node(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    base: usize,
    idx_node: NodeId,
    val: MirVal,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let Some(val_node) =
        extract_store_scalar_or_barrier(ctx, region, idx_node, val.clone(), state)?
    else {
        return Ok(());
    };
    if let Some((buf_id, start, len, elem)) = resolve_local_subslice(base, state) {
        let coerced = crate::fe::kernel_fe::shared::coerce_node(ctx.func, region, val_node, elem);
        let sub_chk = ctx.op(region, ElemTy::U64, Op::BoundsCheck { idx: idx_node, len });
        if let Some(st) = start {
            let abs_idx = ctx
                .func
                .push_node(region, ElemTy::U64, Op::Add(st, sub_chk));
            let buf_len = crate::fe::buf_len_node(ctx.func, region, buf_id);
            super::iter::emit_checked_slice_store(
                ctx, region, buf_id, abs_idx, buf_len, coerced, state,
            );
        } else {
            let stored = ctx.op(
                region,
                ElemTy::MemToken,
                Op::Store {
                    mem: state.mem,
                    buf: buf_id,
                    idx: sub_chk,
                    val: coerced,
                },
            );
            ctx.func.bind_proof_guard(region, stored, sub_chk);
            state.mem = stored;
        }
        return Ok(());
    }
    let Ok(buf_id) = resolve_local_or_place_buf(base, state) else {
        if ctx.permissive {
            let _ = emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::U64,
                MIR_OPAQUE_INDEX,
                vec![idx_node, val_node],
                state,
            );
            return Ok(());
        }
        return Err(FrontendError::new(format!(
            "local _{base} does not point to a buffer"
        )));
    };
    write_buf_id_idx_node(ctx, region, buf_id, idx_node, val, state)
}

fn write_buf_id_idx_node(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    buf_id: u8,
    idx_node: NodeId,
    val: MirVal,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let Some(val_node) = extract_store_scalar_or_barrier(ctx, region, idx_node, val, state)? else {
        return Ok(());
    };
    let _ = emit_checked_buf_op(ctx, region, buf_id, idx_node, Some(val_node), state);
    Ok(())
}

pub(super) fn resolve_operand_buf(
    op: &MirOperand,
    state: &LowerState,
) -> Result<u8, FrontendError> {
    match op {
        MirOperand::Copy(p) | MirOperand::Move(p) => resolve_place_buf_depth(p, state, 0),
        _ => Err(FrontendError::new(format!(
            "expected buf operand, got {op:?}"
        ))),
    }
}

fn resolve_place_buf_depth(
    place: &MirPlace,
    state: &LowerState,
    depth: usize,
) -> Result<u8, FrontendError> {
    if depth > 16 {
        return Err(FrontendError::new(format!(
            "MIR PlaceRef buf cycle on _{}",
            place.local
        )));
    }
    if place.projs.is_empty() || place.projs == [MirProj::Deref] {
        if let Ok(b) = resolve_local_buf(place.local, state) {
            return Ok(b);
        }
    }
    let mut cur = state.locals.get(place.local).and_then(|v| v.as_ref());
    for (idx, proj) in place.projs.iter().enumerate() {
        cur = match proj {
            MirProj::Deref => match cur {
                Some(MirVal::PtrBox(inner)) => Some(inner.as_ref()),
                Some(MirVal::Ref(target)) => {
                    if idx + 1 == place.projs.len()
                        && let Some(&b) = state.local_bufs.get(target)
                    {
                        return Ok(b);
                    }
                    state.locals.get(*target).and_then(|v| v.as_ref())
                }
                Some(MirVal::PlaceRef(inner)) => {
                    let mut combined = inner.clone();
                    combined
                        .projs
                        .extend(place.projs[idx + 1..].iter().cloned());
                    return resolve_place_buf_depth(&combined, state, depth + 1);
                }
                _ => None,
            },
            MirProj::Field(field) => match cur {
                Some(MirVal::Ref(target))
                    if *field == 0 && state.local_bufs.contains_key(target) =>
                {
                    cur
                }
                Some(MirVal::Ref(target)) => {
                    match state.locals.get(*target).and_then(|v| v.as_ref()) {
                        Some(MirVal::Tuple(items)) => items.get(*field),
                        Some(MirVal::PtrBox(inner)) => match inner.as_ref() {
                            MirVal::Tuple(items) => items.get(*field),
                            _ => None,
                        },
                        _ => None,
                    }
                }
                Some(MirVal::PtrBox(inner)) => match inner.as_ref() {
                    MirVal::Tuple(items) => items.get(*field),
                    _ => None,
                },
                Some(MirVal::Tuple(items)) => items.get(*field),
                Some(MirVal::Enum(_, payload)) => match payload.as_ref() {
                    MirVal::Tuple(items) => items.get(*field),
                    other if *field == 0 => Some(other),
                    _ => None,
                },
                Some(MirVal::Option(_, payload)) if *field == 0 => Some(payload.as_ref()),
                _ => None,
            },
            MirProj::Downcast(_) => match cur {
                Some(MirVal::Enum(_, _) | MirVal::Option(_, _)) => cur,
                _ => None,
            },
            MirProj::ConstIndex(cidx) => match cur {
                Some(MirVal::Tuple(items)) => items.get(*cidx),
                _ => None,
            },
            MirProj::Index(_) => None,
        };
    }
    match cur {
        Some(MirVal::Buf(b)) => Ok(*b),
        Some(MirVal::Ref(target)) => resolve_local_buf(*target, state),
        Some(MirVal::PlaceRef(inner)) => resolve_place_buf_depth(inner, state, depth + 1),
        _ => Err(FrontendError::new(format!(
            "local _{} does not point to a buffer",
            place.local
        ))),
    }
}

fn resolve_local_subslice(
    mut id: usize,
    state: &LowerState,
) -> Option<(u8, Option<NodeId>, NodeId, ElemTy)> {
    for _ in 0..16 {
        match state.locals.get(id).and_then(|v| v.as_ref()) {
            Some(MirVal::Subslice(b, st, len, elem)) => return Some((*b, *st, *len, *elem)),
            Some(MirVal::Ref(target)) if *target != id => id = *target,
            Some(MirVal::PlaceRef(p)) if p.projs.is_empty() || p.projs == [MirProj::Deref] => {
                id = p.local;
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn resolve_local_buf(id: usize, state: &LowerState) -> Result<u8, FrontendError> {
    if let Some(&b) = state.local_bufs.get(&id) {
        return Ok(b);
    }
    if let Some(Some(MirVal::Buf(b))) = state.locals.get(id) {
        return Ok(*b);
    }
    if let Some(Some(MirVal::Ref(target))) = state.locals.get(id) {
        if let Some(&b) = state.local_bufs.get(target) {
            return Ok(b);
        }
    }
    Err(FrontendError::new(format!(
        "local _{id} does not point to a buffer"
    )))
}

fn is_scalar_field0_wrapper(mir_fn: &MirFn, local: usize) -> bool {
    let Some(decl) = mir_fn.locals.get(local) else {
        return false;
    };
    let inner = match &decl.ty {
        super::super::MirTy::PtrTo(_, inner) => inner.as_ref(),
        other => other,
    };
    matches!(
        inner,
        super::super::MirTy::Tuple(fields)
            if fields.len() == 1 && matches!(fields[0], super::super::MirTy::Scalar(_))
    )
}
