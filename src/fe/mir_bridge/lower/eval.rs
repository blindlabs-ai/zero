//! Statement, rvalue, operand, and assert lowering for MIR CFG segments.

use super::FnEmit;
use crate::ir::host_effect::{
    MIR_OPAQUE_CONST, MIR_OPAQUE_DISCRIMINANT, MIR_OPAQUE_OPERAND, MIR_OPAQUE_PTR_META,
};
use crate::ir::{
    BufAccess, BufDecl, CmpKind, ElemTy, Function, NodeId, ObligationKind, Op, RegionId,
};

use super::super::{MirBinOp, MirFn, MirOperand, MirRvalue, MirStmt, MirTy};
use super::place::{read_place, resolve_operand_buf, write_place};
use super::place_host::emit_host_val_and_barrier;
use super::shape::default_val_for_ty;
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;

pub(super) fn apply_stmt(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    stmt: &MirStmt,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    match stmt {
        MirStmt::StorageLive(id) => {
            state.storage_live.insert(*id);
            Ok(())
        }
        MirStmt::StorageDead(id) => {
            state.storage_live.remove(id);
            Ok(())
        }
        MirStmt::Assign(place, rval) => {
            let dest_ty = if place.projs.is_empty() {
                mir_fn.locals.get(place.local).map(|d| &d.ty)
            } else {
                None
            };
            let val = eval_rvalue_with_dest(ctx, mir_fn, region, rval, dest_ty, state)?;
            write_place(ctx, mir_fn, region, place, val, state)
        }
    }
}

fn eval_rvalue_with_dest(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    rval: &MirRvalue,
    dest_ty: Option<&MirTy>,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    match rval {
        MirRvalue::Use(MirOperand::ConstNone) => {
            let inner_ty = match dest_ty {
                Some(MirTy::OptionTy(inner)) => Some(inner.as_ref()),
                _ => None,
            };
            Ok(pure_option_none(ctx.func, region, inner_ty))
        }
        MirRvalue::Use(MirOperand::ConstAlloc(alloc_id, ty))
            if matches!(ty, MirTy::Opaque) && dest_ty.is_some() =>
        {
            if let Some(bytes) = mir_fn.allocs.get(alloc_id)
                && let Some(dty) = dest_ty
                && let Some(val) = try_const_alloc_val(ctx.func, region, dty, bytes)
            {
                return Ok(val);
            }
            let id = eval_opaque_const_with_ty(ctx, region, ElemTy::I64, state)?;
            Ok(MirVal::Scalar(id, ElemTy::I64))
        }
        MirRvalue::Use(op) => eval_operand_val(ctx, mir_fn, region, op, state),
        MirRvalue::Binary(binop, lhs, rhs) => {
            let (a, b) = if !matches!(binop, MirBinOp::Shl | MirBinOp::Shr) {
                match (lhs, rhs) {
                    (MirOperand::ConstOpaque, other)
                        if !matches!(other, MirOperand::ConstOpaque) =>
                    {
                        let b = eval_operand_node(ctx, mir_fn, region, other, state)?;
                        let peer_ty = ctx.func.nodes[b].ty;
                        let a = eval_opaque_const_with_ty(ctx, region, peer_ty, state)?;
                        (a, b)
                    }
                    (other, MirOperand::ConstOpaque)
                        if !matches!(other, MirOperand::ConstOpaque) =>
                    {
                        let a = eval_operand_node(ctx, mir_fn, region, other, state)?;
                        let peer_ty = ctx.func.nodes[a].ty;
                        let b = eval_opaque_const_with_ty(ctx, region, peer_ty, state)?;
                        (a, b)
                    }
                    _ => (
                        eval_operand_node(ctx, mir_fn, region, lhs, state)?,
                        eval_operand_node(ctx, mir_fn, region, rhs, state)?,
                    ),
                }
            } else {
                (
                    eval_operand_node(ctx, mir_fn, region, lhs, state)?,
                    eval_operand_node(ctx, mir_fn, region, rhs, state)?,
                )
            };
            let ty = ctx.func.nodes[a].ty;
            let unsigned = ty.is_unsigned();
            match binop {
                MirBinOp::AddOv | MirBinOp::SubOv | MirBinOp::MulOv => {
                    let op = match binop {
                        MirBinOp::AddOv => Op::Add(a, b),
                        MirBinOp::SubOv => Op::Sub(a, b),
                        _ => Op::Mul(a, b),
                    };
                    let res = ctx.op_checked(region, ty, op, false);
                    let ov = super::overflow::compute_overflow_flag(
                        ctx.func,
                        region,
                        *binop,
                        ty,
                        (a, b),
                        ctx.permissive,
                        &mut state.mem,
                    )?;
                    Ok(MirVal::Tuple(vec![
                        MirVal::Scalar(res, ty),
                        MirVal::Scalar(ov, ElemTy::Bool),
                    ]))
                }
                _ => {
                    let (op, out_ty) = match binop {
                        MirBinOp::Add => (Op::Add(a, b), ty),
                        MirBinOp::Sub => (Op::Sub(a, b), ty),
                        MirBinOp::Mul => (Op::Mul(a, b), ty),
                        MirBinOp::Div => (Op::Div(a, b), ty),
                        MirBinOp::Rem => (Op::Rem(a, b), ty),
                        MirBinOp::BitAnd => (Op::BitAnd(a, b), ty),
                        MirBinOp::BitOr => (Op::BitOr(a, b), ty),
                        MirBinOp::BitXor => (Op::BitXor(a, b), ty),
                        MirBinOp::Shl => (Op::Shl(a, b), ty),
                        MirBinOp::Shr => {
                            if unsigned {
                                (Op::Ushr(a, b), ty)
                            } else {
                                (Op::Shr(a, b), ty)
                            }
                        }
                        MirBinOp::Eq => (Op::Cmp(CmpKind::Eq, a, b), ElemTy::Bool),
                        MirBinOp::Ne => (Op::Cmp(CmpKind::Ne, a, b), ElemTy::Bool),
                        MirBinOp::Lt => (
                            Op::Cmp(if unsigned { CmpKind::Ult } else { CmpKind::Lt }, a, b),
                            ElemTy::Bool,
                        ),
                        MirBinOp::Le => (
                            Op::Cmp(if unsigned { CmpKind::Ule } else { CmpKind::Le }, a, b),
                            ElemTy::Bool,
                        ),
                        MirBinOp::Gt => (
                            Op::Cmp(if unsigned { CmpKind::Ugt } else { CmpKind::Gt }, a, b),
                            ElemTy::Bool,
                        ),
                        MirBinOp::Ge => (
                            Op::Cmp(if unsigned { CmpKind::Uge } else { CmpKind::Ge }, a, b),
                            ElemTy::Bool,
                        ),
                        MirBinOp::AddOv | MirBinOp::SubOv | MirBinOp::MulOv => unreachable!(),
                    };
                    let guard = match binop {
                        MirBinOp::Div | MirBinOp::Rem => state
                            .nonzero_guards
                            .get(&b)
                            .copied()
                            .or(state.div_assert)
                            .or(state.branch_guard),
                        MirBinOp::Shl | MirBinOp::Shr => {
                            state.shift_assert.or(state.branch_guard).or_else(|| {
                                crate::fe::kernel_fe::shared::bitmask_shift_guard(
                                    ctx.func,
                                    region,
                                    b,
                                    ty,
                                    &mut state.mem,
                                )
                            })
                        }
                        _ => None,
                    };
                    let id = ctx.op(region, out_ty, op);
                    if let Some(g) = guard {
                        if crate::fe::is_guard_candidate(ctx.func, g) {
                            ctx.func.bind_proof_guard(region, id, g);
                        }
                    }
                    Ok(MirVal::Scalar(id, out_ty))
                }
            }
        }
        MirRvalue::UnaryNeg(op) => {
            let a = eval_operand_node(ctx, mir_fn, region, op, state)?;
            let ty = ctx.func.nodes[a].ty;
            let id = ctx.op(region, ty, Op::Neg(a));
            Ok(MirVal::Scalar(id, ty))
        }
        MirRvalue::UnaryNot(op) => {
            let a = eval_operand_node(ctx, mir_fn, region, op, state)?;
            let ty = ctx.func.nodes[a].ty;
            let id = if ty == ElemTy::Bool {
                let z = ctx.ci(region, ElemTy::Bool, 0);
                ctx.func
                    .push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Eq, a, z))
            } else {
                ctx.op(region, ty, Op::BitNot(a))
            };
            Ok(MirVal::Scalar(id, ty))
        }
        MirRvalue::Cast(op, to) => {
            let a = eval_operand_node(ctx, mir_fn, region, op, state)?;
            let from = ctx.func.nodes[a].ty;
            if !((from.is_int() || (ctx.permissive && from == ElemTy::Ptr)) && to.is_int()) {
                return Err(FrontendError::new(format!("bad cast `{from:?}->{to:?}`")));
            }
            let id = ctx.op(
                region,
                *to,
                Op::Cast {
                    val: a,
                    to: *to,
                    signed: from.is_signed(),
                },
            );
            Ok(MirVal::Scalar(id, *to))
        }
        MirRvalue::PtrMetadata(op) => {
            if let Ok(buf_id) = resolve_operand_buf(op, state) {
                let node = crate::fe::buf_len_node(ctx.func, region, buf_id);
                Ok(MirVal::Scalar(node, ElemTy::U64))
            } else if let Ok(val) = eval_operand_val(ctx, mir_fn, region, op, state)
                && let Some(node) =
                    super::iter::resolve_ptr_metadata_len(ctx, mir_fn, region, &val, state, 0)
            {
                Ok(MirVal::Scalar(node, ElemTy::U64))
            } else if let Some(n) = super::iter::fixed_array_operand_len(mir_fn, op) {
                let node = ctx
                    .func
                    .push_node(region, ElemTy::U64, Op::ConstInt(n as i64));
                Ok(MirVal::Scalar(node, ElemTy::U64))
            } else if ctx.permissive {
                let fx = emit_host_val_and_barrier(
                    ctx,
                    region,
                    ElemTy::U64,
                    MIR_OPAQUE_PTR_META,
                    Vec::new(),
                    state,
                );
                Ok(MirVal::Scalar(fx, ElemTy::U64))
            } else {
                Err(FrontendError::new("PtrMetadata on non-buffer"))
            }
        }
        MirRvalue::Discriminant(place) => {
            let val = read_place(ctx, mir_fn, region, place, state)?;
            match val {
                MirVal::Option(is_some, _) => Ok(MirVal::Scalar(is_some, ElemTy::Bool)),
                MirVal::Either(disc, _, _) | MirVal::Enum(disc, _) => {
                    Ok(MirVal::Scalar(disc, ElemTy::I64))
                }
                MirVal::Scalar(id, ty) => Ok(MirVal::Scalar(id, ty)),
                other if ctx.permissive => {
                    let mut nodes = Vec::new();
                    other.collect_nodes(&mut nodes);
                    let fx_args: Vec<NodeId> = nodes
                        .into_iter()
                        .filter(|(_, ty)| !ty.is_float())
                        .take(4)
                        .map(|(nid, _)| nid)
                        .collect();
                    let fx = emit_host_val_and_barrier(
                        ctx,
                        region,
                        ElemTy::I64,
                        MIR_OPAQUE_DISCRIMINANT,
                        fx_args,
                        state,
                    );
                    Ok(MirVal::Scalar(fx, ElemTy::I64))
                }
                _ => Err(FrontendError::new(format!(
                    "discriminant on unsupported place {place:?}"
                ))),
            }
        }
        MirRvalue::Ref(place) => {
            if place.projs.is_empty() {
                if state.local_bufs.contains_key(&place.local) {
                    return Ok(MirVal::Ref(place.local));
                }
                if let Some(Some(MirVal::Ref(target))) = state.locals.get(place.local) {
                    return Ok(MirVal::Ref(*target));
                }
                return Ok(MirVal::Ref(place.local));
            }
            if place.projs == [super::super::MirProj::Deref] {
                if let Some(Some(MirVal::Ref(target))) = state.locals.get(place.local) {
                    return Ok(MirVal::Ref(*target));
                }
                if state.local_bufs.contains_key(&place.local) {
                    return Ok(MirVal::Ref(place.local));
                }
                if let Some(Some(sub @ MirVal::Subslice(_, _, _, _))) =
                    state.locals.get(place.local)
                {
                    return Ok(sub.clone());
                }
            }
            Ok(MirVal::PlaceRef(place.clone()))
        }
        MirRvalue::TupleAgg(ops) => {
            let mut vals = Vec::with_capacity(ops.len());
            for o in ops {
                vals.push(eval_operand_val(ctx, mir_fn, region, o, state)?);
            }
            Ok(MirVal::Tuple(vals))
        }
        MirRvalue::AdtAgg(variant, ops, _) => {
            let short = variant.rsplit("::").next().unwrap_or(variant);
            let is_option_dest = matches!(dest_ty, Some(MirTy::OptionTy(_)))
                || (dest_ty.is_none() && variant.contains("Option"));
            if is_option_dest && short == "None" && ops.is_empty() {
                let inner_ty = match dest_ty {
                    Some(MirTy::OptionTy(inner)) => Some(inner.as_ref()),
                    _ => None,
                };
                return Ok(pure_option_none(ctx.func, region, inner_ty));
            }
            if is_option_dest && short == "Some" && ops.len() == 1 {
                let is_some = ctx.ci(region, ElemTy::Bool, 1);
                let payload = eval_operand_val(ctx, mir_fn, region, &ops[0], state)?;
                return Ok(MirVal::Option(is_some, Box::new(payload)));
            }
            let mut vals = Vec::with_capacity(ops.len());
            for o in ops {
                vals.push(eval_operand_val(ctx, mir_fn, region, o, state)?);
            }
            let is_either_dest = matches!(dest_ty, Some(MirTy::Either(_, _)))
                || matches!(short, "Ok" | "Err" | "Continue" | "Break");
            if is_either_dest {
                let is_alt = matches!(short, "Err" | "Break");
                let disc = ctx
                    .func
                    .push_node(region, ElemTy::I64, Op::ConstInt(i64::from(is_alt)));
                let (ty0, ty1) = match dest_ty {
                    Some(MirTy::Either(v0, v1)) => (Some(v0.as_ref()), Some(v1.as_ref())),
                    _ => (None, None),
                };
                let arg_val = match vals.len() {
                    0 => MirVal::Unit,
                    1 => vals.into_iter().next().unwrap_or(MirVal::Unit),
                    _ => MirVal::Tuple(vals),
                };
                let (v0, v1) = if is_alt {
                    (
                        default_val_for_ty(ctx.func, region, ty0).unwrap_or(MirVal::Unit),
                        arg_val,
                    )
                } else {
                    (
                        arg_val,
                        default_val_for_ty(ctx.func, region, ty1).unwrap_or(MirVal::Unit),
                    )
                };
                return Ok(MirVal::Either(disc, Box::new(v0), Box::new(v1)));
            }
            if matches!(short, "Less" | "Equal" | "Greater") && ops.is_empty() {
                let tag = variant_disc_hint(variant);
                let id = ctx.ci(region, ElemTy::I8, tag);
                return Ok(MirVal::Scalar(id, ElemTy::I8));
            }
            if !variant.contains("::")
                || variant.starts_with("{closure@")
                || matches!(dest_ty, Some(MirTy::Tuple(_)))
                || super::struct_scalar::is_braced_struct_variant(variant)
            {
                return Ok(MirVal::Tuple(vals));
            }
            let payload = if vals.len() == 1 {
                vals.into_iter().next().unwrap_or(MirVal::Unit)
            } else {
                MirVal::Tuple(vals)
            };
            let tag = variant_disc_hint(variant);
            let disc = ctx.ci(region, ElemTy::I64, tag);
            Ok(MirVal::Enum(disc, Box::new(payload)))
        }
        MirRvalue::RangeAgg(start, end, ty) => {
            let st = eval_operand_node(ctx, mir_fn, region, start, state)?;
            let en = eval_operand_node(ctx, mir_fn, region, end, state)?;
            Ok(MirVal::Range(st, en, *ty, st))
        }
        MirRvalue::RangeToAgg(end, ty) => {
            let en = eval_operand_node(ctx, mir_fn, region, end, state)?;
            Ok(MirVal::RangeTo(en, *ty))
        }
        MirRvalue::RangeFromAgg(start, ty) => {
            let st = eval_operand_node(ctx, mir_fn, region, start, state)?;
            Ok(MirVal::RangeFrom(st, *ty))
        }
        MirRvalue::RepeatAgg(val, count) => {
            let v = eval_operand_val(ctx, mir_fn, region, val, state)?;
            if ctx.func.bufs.len() < 250 {
                let (elem_ty, domain) = match v {
                    MirVal::Scalar(_, e) => (e, e.natural_domain()),
                    _ => (ElemTy::I64, ElemTy::I64.natural_domain()),
                };
                let bname = format!("arr_{}", ctx.func.bufs.len());
                let alias_group =
                    crate::fe::kernel_fe::shared::next_unique_alias_group(&ctx.func.bufs);
                let buf_id = ctx.func.add_buf(BufDecl {
                    id: 0,
                    name: bname,
                    access: BufAccess::MutNoAlias,
                    elem_ty,
                    lanes: (*count).min(usize::from(u16::MAX)) as u16,
                    static_len: Some(*count),
                    domain,
                    pre_init: true,
                    alias_group,
                });
                if let MirVal::Scalar(val_node, scalar_ty) = v
                    && *count > 0
                    && !matches!(
                        ctx.func.nodes[val_node].op,
                        Op::ConstInt(0) | Op::ConstF32(0)
                    )
                {
                    emit_repeat_fill_theta(
                        ctx.func,
                        region,
                        buf_id,
                        *count,
                        val_node,
                        scalar_ty,
                        &mut state.mem,
                    );
                }
                Ok(MirVal::Buf(buf_id))
            } else {
                Ok(MirVal::Tuple(vec![v; *count]))
            }
        }
    }
}

fn emit_repeat_fill_theta(
    func: &mut Function,
    region: RegionId,
    buf_id: u8,
    count: usize,
    val_node: NodeId,
    elem_ty: ElemTy,
    mem: &mut NodeId,
) {
    let zero_idx = func.ci(region, ElemTy::U64, 0);
    let theta_body = func.new_theta_body(region);
    let m_arg = func.add_region_arg(theta_body, ElemTy::MemToken, None);
    let i_arg = func.add_region_arg(theta_body, ElemTy::U64, None);
    let v_arg = func.add_region_arg(theta_body, elem_ty, None);
    let len_n = func.ci(theta_body, ElemTy::U64, count as i64);
    let chk = func.bounds_check_len(theta_body, i_arg, len_n);
    let mut stored = m_arg;
    let _ = func.store_guarded(theta_body, &mut stored, buf_id, chk, v_arg);
    let one = func.ci(theta_body, ElemTy::U64, 1);
    let next_i = func.op(theta_body, ElemTy::U64, Op::Add(i_arg, one));
    let cont = func.cmp(theta_body, CmpKind::Ult, next_i, len_n);
    func.set_results(theta_body, vec![cont, stored, next_i, v_arg]);
    let outs = func.emit_theta_projs(
        region,
        vec![*mem, zero_idx, val_node],
        theta_body,
        &[ElemTy::MemToken, ElemTy::U64, elem_ty],
    );
    *mem = outs[0];
}

pub(super) fn pure_option_none(
    func: &mut Function,
    region: RegionId,
    inner_ty: Option<&MirTy>,
) -> MirVal {
    let is_some = func.ci(region, ElemTy::Bool, 0);
    let payload = default_val_for_ty(func, region, inner_ty).unwrap_or(MirVal::Unit);
    MirVal::Option(is_some, Box::new(payload))
}

fn variant_disc_hint(variant: &str) -> i64 {
    let short = variant.rsplit("::").next().unwrap_or(variant);
    match short {
        "None" | "Ok" | "Zero" | "Continue" | "Equal" => 0,
        "Some" | "Err" | "One" | "Break" | "Greater" => 1,
        "Less" => -1,
        _ => 0,
    }
}

fn try_const_alloc_val(
    func: &mut Function,
    region: RegionId,
    ty: &MirTy,
    bytes: &[u8],
) -> Option<MirVal> {
    if let Some(val) = super::const_table::eval_const_table_alloc(func, region, ty, bytes) {
        return Some(val);
    }
    match ty {
        MirTy::Ref(_, _, Some(n), false) | MirTy::NonScalarRef(_, Some(n), false) => {
            Some(MirVal::SliceMetaLen(*n))
        }
        _ => None,
    }
}

fn eval_opaque_const_with_ty(
    ctx: &mut MirCtx<'_>,
    region: RegionId,
    ty: ElemTy,
    state: &mut LowerState,
) -> Result<NodeId, FrontendError> {
    if ctx.permissive {
        Ok(emit_host_val_and_barrier(
            ctx,
            region,
            ty,
            MIR_OPAQUE_CONST,
            Vec::new(),
            state,
        ))
    } else {
        Err(FrontendError::new("opaque MIR constant in strict mode"))
    }
}

pub(super) fn eval_operand_val(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    match op {
        MirOperand::Copy(p) | MirOperand::Move(p) => read_place(ctx, mir_fn, region, p, state),
        MirOperand::ConstInt(v, ty) => {
            let id = ctx.ci(region, *ty, *v);
            Ok(MirVal::Scalar(id, *ty))
        }
        MirOperand::ConstF32(bits) => {
            let id = ctx.op(region, ElemTy::F32, Op::ConstF32(*bits));
            Ok(MirVal::Scalar(id, ElemTy::F32))
        }
        MirOperand::ConstUnit => Ok(MirVal::Unit),
        MirOperand::ConstNone => Ok(pure_option_none(ctx.func, region, None)),
        MirOperand::ConstRange(start, end, ty) => {
            let st = ctx.ci(region, *ty, *start);
            let en = ctx.ci(region, *ty, *end);
            Ok(MirVal::Range(st, en, *ty, st))
        }
        MirOperand::ConstAlloc(alloc_id, ty) => {
            if let Some(bytes) = mir_fn.allocs.get(alloc_id)
                && let Some(val) = try_const_alloc_val(ctx.func, region, ty, bytes)
            {
                return Ok(val);
            }
            let id = eval_opaque_const_with_ty(ctx, region, ElemTy::I64, state)?;
            Ok(MirVal::Scalar(id, ElemTy::I64))
        }
        MirOperand::ConstTable(elem, len, bytes) => {
            Ok(MirVal::ConstTable(*elem, *len, bytes.clone()))
        }
        MirOperand::ConstOpaque => {
            let id = eval_opaque_const_with_ty(ctx, region, ElemTy::I64, state)?;
            Ok(MirVal::Scalar(id, ElemTy::I64))
        }
    }
}

pub(super) fn eval_operand_node(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    state: &mut LowerState,
) -> Result<NodeId, FrontendError> {
    let val = eval_operand_val(ctx, mir_fn, region, op, state)?;
    eval_val_to_node(ctx, mir_fn, region, val, state, 0)
}

fn eval_val_to_node(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    val: MirVal,
    state: &mut LowerState,
    depth: usize,
) -> Result<NodeId, FrontendError> {
    if depth >= 16 {
        return Err(FrontendError::new("operand deref recursion exceeded"));
    }
    match val {
        MirVal::Scalar(id, _) | MirVal::BorrowedScalar(id, _) | MirVal::OpaqueSliceLen(id) => {
            Ok(id)
        }
        MirVal::Option(is_some, _) => Ok(is_some),
        MirVal::Either(disc, _, _) | MirVal::Enum(disc, _) => Ok(disc),
        MirVal::PtrBox(inner) => eval_val_to_node(ctx, mir_fn, region, *inner, state, depth + 1),
        MirVal::Buf(buf_id) | MirVal::Subslice(buf_id, _, _, _) => {
            Ok(ctx.op(region, ElemTy::Ptr, Op::BufPtr(buf_id)))
        }
        MirVal::Ref(target) => {
            if let Some(&buf_id) = state.local_bufs.get(&target) {
                return Ok(ctx.op(region, ElemTy::Ptr, Op::BufPtr(buf_id)));
            }
            if let Some(inner) = state.locals.get(target).and_then(|v| v.as_ref()).cloned() {
                return eval_val_to_node(ctx, mir_fn, region, inner, state, depth + 1);
            }
            if ctx.permissive {
                Ok(emit_host_val_and_barrier(
                    ctx,
                    region,
                    ElemTy::I64,
                    MIR_OPAQUE_OPERAND,
                    Vec::new(),
                    state,
                ))
            } else {
                Err(FrontendError::new(format!(
                    "expected scalar operand, got dangling ref _{target}"
                )))
            }
        }
        MirVal::PlaceRef(p) => {
            let inner = read_place(ctx, mir_fn, region, &p, state)?;
            eval_val_to_node(ctx, mir_fn, region, inner, state, depth + 1)
        }
        other if ctx.permissive => {
            let mut nodes = Vec::new();
            other.collect_nodes(&mut nodes);
            let fx_args: Vec<NodeId> = nodes
                .into_iter()
                .filter(|(_, ty)| !ty.is_float())
                .take(4)
                .map(|(nid, _)| nid)
                .collect();
            Ok(emit_host_val_and_barrier(
                ctx,
                region,
                ElemTy::I64,
                MIR_OPAQUE_OPERAND,
                fx_args,
                state,
            ))
        }
        other => Err(FrontendError::new(format!(
            "expected scalar operand, got {other:?}"
        ))),
    }
}

pub(super) fn emit_mir_assert(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    cond: &MirOperand,
    expected: bool,
    msg: &str,
    state: &mut LowerState,
) -> Result<(), FrontendError> {
    let raw_cond = eval_operand_node(ctx, mir_fn, region, cond, state)?;
    let check_cond = if expected {
        raw_cond
    } else {
        ctx.not_bool(region, raw_cond)
    };
    let (assert_node, kind_tag) = if msg.contains("index out of bounds") {
        let slice_buf = match ctx.func.nodes[check_cond].op {
            Op::Cmp(_, _, len_id) => match ctx.func.nodes[len_id].op {
                Op::SliceLen(b) if usize::from(b) < ctx.func.bufs.len() => Some(b),
                _ => None,
            },
            _ => None,
        };
        if let Some(buf) = slice_buf {
            (
                ctx.sassert(
                    region,
                    &mut state.mem,
                    check_cond,
                    ObligationKind::BufferBounds { buf, k: 0 },
                ),
                0u8,
            )
        } else {
            (
                ctx.sassert(
                    region,
                    &mut state.mem,
                    check_cond,
                    ObligationKind::ExplicitAssert,
                ),
                1u8,
            )
        }
    } else if msg.contains("divide") || msg.contains("remainder") {
        (
            ctx.sassert(region, &mut state.mem, check_cond, ObligationKind::DivZero),
            2u8,
        )
    } else if msg.contains("shift") {
        let width = infer_shift_width(ctx.func, mir_fn, check_cond, raw_cond);
        (
            ctx.sassert(
                region,
                &mut state.mem,
                check_cond,
                ObligationKind::ShiftBounds { width },
            ),
            3u8,
        )
    } else if msg.contains("overflow") {
        let (signed, bits) = infer_overflow_ty(ctx.func, mir_fn, cond, raw_cond, msg);
        (
            ctx.sassert(
                region,
                &mut state.mem,
                check_cond,
                ObligationKind::IntegerOverflow { signed, bits },
            ),
            4u8,
        )
    } else {
        (
            ctx.sassert(
                region,
                &mut state.mem,
                check_cond,
                ObligationKind::ExplicitAssert,
            ),
            1u8,
        )
    };
    match kind_tag {
        2 => state.div_assert = Some(assert_node),
        3 => state.shift_assert = Some(assert_node),
        1 => state.branch_guard = Some(assert_node),
        _ => {}
    }
    Ok(())
}

fn unwrap_const_int(func: &Function, id: NodeId, depth: usize) -> Option<i64> {
    if depth >= 4 {
        return None;
    }
    match func.nodes.get(id)?.op {
        Op::ConstInt(v) => Some(v),
        Op::Cast { val, .. } => unwrap_const_int(func, val, depth + 1),
        _ => None,
    }
}

fn shift_width_from_node(func: &Function, id: NodeId, depth: usize) -> Option<u8> {
    if depth >= 8 {
        return None;
    }
    match func.nodes.get(id)?.op {
        Op::Cmp(kind, lhs, rhs) => {
            if matches!(kind, CmpKind::Eq | CmpKind::Ne) {
                if unwrap_const_int(func, rhs, 0) == Some(0) {
                    if let Some(w) = shift_width_from_node(func, lhs, depth + 1) {
                        return Some(w);
                    }
                }
                if unwrap_const_int(func, lhs, 0) == Some(0) {
                    if let Some(w) = shift_width_from_node(func, rhs, depth + 1) {
                        return Some(w);
                    }
                }
            }
            for cand in [rhs, lhs] {
                if let Some(c) = unwrap_const_int(func, cand, 0) {
                    if matches!(
                        kind,
                        CmpKind::Lt | CmpKind::Ult | CmpKind::Ge | CmpKind::Uge
                    ) && (1..=128).contains(&c)
                    {
                        return Some(c as u8);
                    }
                    if matches!(
                        kind,
                        CmpKind::Le | CmpKind::Ule | CmpKind::Gt | CmpKind::Ugt
                    ) && (0..128).contains(&c)
                    {
                        return Some((c + 1) as u8);
                    }
                }
            }
            None
        }
        Op::BitAnd(a, b) | Op::BitOr(a, b) => shift_width_from_node(func, a, depth + 1)
            .or_else(|| shift_width_from_node(func, b, depth + 1)),
        Op::Cast { val, .. } => shift_width_from_node(func, val, depth + 1),
        Op::Select { t_val, f_val, .. } => shift_width_from_node(func, t_val, depth + 1)
            .or_else(|| shift_width_from_node(func, f_val, depth + 1)),
        _ => None,
    }
}

fn infer_shift_width(func: &Function, mir_fn: &MirFn, check_cond: NodeId, raw_cond: NodeId) -> u8 {
    if let Some(w) = shift_width_from_node(func, raw_cond, 0)
        .or_else(|| shift_width_from_node(func, check_cond, 0))
    {
        return w;
    }
    let mut found: Option<u8> = None;
    for blk in &mir_fn.blocks {
        for stmt in &blk.stmts {
            if let MirStmt::Assign(_, MirRvalue::Binary(MirBinOp::Shl | MirBinOp::Shr, lhs, _)) =
                stmt
            {
                let w = match lhs {
                    MirOperand::ConstInt(_, ty) => Some(ty.bits()),
                    MirOperand::Copy(p) | MirOperand::Move(p) => {
                        match mir_fn.locals.get(p.local).map(|d| &d.ty) {
                            Some(MirTy::Scalar(ty)) if ty.is_int() => Some(ty.bits()),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(bits) = w.filter(|&b| b >= 8) {
                    if found.is_some_and(|prev| prev != bits) {
                        return 32;
                    }
                    found = Some(bits);
                }
            }
        }
    }
    found.unwrap_or(32)
}

fn parse_scalar_bits_token(tok: &str) -> Option<(bool, u8)> {
    match tok {
        "i8" => Some((true, 8)),
        "u8" => Some((false, 8)),
        "i16" => Some((true, 16)),
        "u16" => Some((false, 16)),
        "i32" => Some((true, 32)),
        "u32" => Some((false, 32)),
        "i64" | "isize" => Some((true, 64)),
        "u64" | "usize" => Some((false, 64)),
        "i128" => Some((true, 128)),
        "u128" => Some((false, 128)),
        _ => None,
    }
}

fn overflow_ty_from_node(func: &Function, id: NodeId, depth: usize) -> Option<(bool, u8)> {
    if depth >= 8 {
        return None;
    }
    let node = func.nodes.get(id)?;
    match &node.op {
        Op::Cast { val, to, .. } => {
            let vty = func.nodes.get(*val)?.ty;
            if *to == ElemTy::I64 && vty.is_int() && vty != ElemTy::Bool {
                return Some((vty.is_signed(), vty.bits()));
            }
            if to.is_int() && *to != ElemTy::Bool {
                return Some((to.is_signed(), to.bits()));
            }
            None
        }
        Op::BitOr(a, b) | Op::BitAnd(a, b) | Op::Add(a, b) | Op::Sub(a, b) | Op::Mul(a, b) => {
            overflow_ty_from_node(func, *a, depth + 1)
                .or_else(|| overflow_ty_from_node(func, *b, depth + 1))
        }
        Op::Cmp(_, a, b) => overflow_ty_from_node(func, *a, depth + 1)
            .or_else(|| overflow_ty_from_node(func, *b, depth + 1))
            .or_else(|| {
                let ta = func.nodes.get(*a)?.ty;
                (ta.is_int() && ta != ElemTy::Bool).then(|| (ta.is_signed(), ta.bits()))
            })
            .or_else(|| {
                let tb = func.nodes.get(*b)?.ty;
                (tb.is_int() && tb != ElemTy::Bool).then(|| (tb.is_signed(), tb.bits()))
            }),
        Op::Project { owner, .. } => overflow_ty_from_node(func, *owner, depth + 1),
        Op::Gamma { inputs, .. } => inputs.get(1).and_then(|&nid| {
            let ty = func.nodes.get(nid)?.ty;
            (ty.is_int() && ty != ElemTy::Bool).then(|| (ty.is_signed(), ty.bits()))
        }),
        Op::Select { t_val, f_val, .. } => overflow_ty_from_node(func, *t_val, depth + 1)
            .or_else(|| overflow_ty_from_node(func, *f_val, depth + 1)),
        _ => None,
    }
}

fn infer_overflow_ty(
    func: &Function,
    mir_fn: &MirFn,
    cond: &MirOperand,
    raw_cond: NodeId,
    msg: &str,
) -> (bool, u8) {
    for tok in msg.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(pair) = parse_scalar_bits_token(tok) {
            return pair;
        }
    }
    if let MirOperand::Copy(p) | MirOperand::Move(p) = cond
        && let Some(decl) = mir_fn.locals.get(p.local)
    {
        if let MirTy::Tuple(elems) = &decl.ty
            && let Some(MirTy::Scalar(ty)) = elems.first()
            && ty.is_int()
            && *ty != ElemTy::Bool
        {
            return (ty.is_signed(), ty.bits());
        }
        if let MirTy::Scalar(ty) = decl.ty
            && ty.is_int()
            && ty != ElemTy::Bool
        {
            return (ty.is_signed(), ty.bits());
        }
    }
    overflow_ty_from_node(func, raw_cond, 0).unwrap_or((true, 64))
}
