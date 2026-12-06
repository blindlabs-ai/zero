//! Native lowering for `Result`, `ControlFlow`, `Try::branch`, `FromResidual`, and `Option` helpers.

use super::FnEmit;
use crate::ir::{CmpKind, ElemTy, Op, RegionId};

use super::super::{MirFn, MirOperand, MirPlace, MirTy};
use super::eval::{eval_operand_val, pure_option_none};
use super::place::{read_place, write_place};
use super::shape::default_val_for_ty;
use super::{LowerState, MirCtx, MirVal};
use crate::fe::FrontendError;
use crate::fe::kernel_fe::shared::ensure_bool;

pub(super) fn try_lower_adt_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    let method = callee
        .rsplit_once("::<")
        .filter(|(_, tail)| tail.ends_with('>'))
        .map_or(callee, |(head, _)| head)
        .rsplit("::")
        .next()
        .unwrap_or(callee);

    if (callee.contains("Try>::branch") || method == "branch") && args.len() == 1 {
        let val = eval_operand_val(ctx, mir_fn, region, &args[0], state)?;
        let out = match val {
            MirVal::Either(disc, v0, v1) => {
                let one = ctx.ci(region, ElemTy::I64, 1);
                let brk = MirVal::Either(one, Box::new(MirVal::Unit), v1);
                MirVal::Either(disc, v0, Box::new(brk))
            }
            MirVal::Option(is_some, payload) => {
                let zero = ctx.ci(region, ElemTy::I64, 0);
                let one = ctx.ci(region, ElemTy::I64, 1);
                let disc = ctx.op(
                    region,
                    ElemTy::I64,
                    Op::Select {
                        cond: is_some,
                        t_val: zero,
                        f_val: one,
                    },
                );
                let none_res = pure_option_none(ctx.func, region, None);
                MirVal::Either(disc, payload, Box::new(none_res))
            }
            _ => return Ok(false),
        };
        write_place(ctx, mir_fn, region, dest, out, state)?;
        return Ok(true);
    }

    if (callee.contains("FromResidual") || method == "from_residual") && args.len() == 1 {
        let val = eval_operand_val(ctx, mir_fn, region, &args[0], state)?;
        let dest_ty = mir_fn.locals.get(dest.local).map(|d| &d.ty);
        if matches!(dest_ty, Some(MirTy::OptionTy(_))) || matches!(val, MirVal::Option(_, _)) {
            let inner_ty = match dest_ty {
                Some(MirTy::OptionTy(inner)) => Some(inner.as_ref()),
                _ => None,
            };
            let out = pure_option_none(ctx.func, region, inner_ty);
            write_place(ctx, mir_fn, region, dest, out, state)?;
            return Ok(true);
        }
        let err_val = match val {
            MirVal::Either(_, _, v1) => *v1,
            other => other,
        };
        let ty0 = match dest_ty {
            Some(MirTy::Either(v0, _)) => Some(v0.as_ref()),
            _ => None,
        };
        let one = ctx.ci(region, ElemTy::I64, 1);
        let v0 = default_val_for_ty(ctx.func, region, ty0).unwrap_or(MirVal::Unit);
        let out = MirVal::Either(one, Box::new(v0), Box::new(err_val));
        write_place(ctx, mir_fn, region, dest, out, state)?;
        return Ok(true);
    }

    if matches!(method, "is_some" | "is_none") && args.len() == 1 {
        let val = deref_arg(ctx, mir_fn, region, &args[0], state)?;
        if let MirVal::Option(is_some, _) = val {
            let b = ensure_bool(ctx.func, region, is_some, ElemTy::Bool, method != "is_some");
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(b, ElemTy::Bool),
                state,
            )?;
            return Ok(true);
        }
    }

    if matches!(method, "is_ok" | "is_err") && args.len() == 1 {
        let val = deref_arg(ctx, mir_fn, region, &args[0], state)?;
        if let MirVal::Either(disc, _, _) = val {
            let z = ctx.ci(region, ElemTy::I64, 0);
            let cmp = if method == "is_ok" {
                CmpKind::Eq
            } else {
                CmpKind::Ne
            };
            let b = ctx
                .func
                .push_node(region, ElemTy::Bool, Op::Cmp(cmp, disc, z));
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Scalar(b, ElemTy::Bool),
                state,
            )?;
            return Ok(true);
        }
    }

    if matches!(method, "ok" | "err") && args.len() == 1 {
        let val = eval_operand_val(ctx, mir_fn, region, &args[0], state)?;
        if let MirVal::Either(disc, v0, v1) = val {
            let z = ctx.ci(region, ElemTy::I64, 0);
            let cmp = if method == "ok" {
                CmpKind::Eq
            } else {
                CmpKind::Ne
            };
            let is_some = ctx
                .func
                .push_node(region, ElemTy::Bool, Op::Cmp(cmp, disc, z));
            let payload = if method == "ok" { v0 } else { v1 };
            write_place(
                ctx,
                mir_fn,
                region,
                dest,
                MirVal::Option(is_some, payload),
                state,
            )?;
            return Ok(true);
        }
    }

    if method == "ok_or" && args.len() == 2 {
        let opt = eval_operand_val(ctx, mir_fn, region, &args[0], state)?;
        let err = eval_operand_val(ctx, mir_fn, region, &args[1], state)?;
        if let MirVal::Option(is_some, payload) = opt {
            let zero = ctx.ci(region, ElemTy::I64, 0);
            let one = ctx.ci(region, ElemTy::I64, 1);
            let disc = ctx.op(
                region,
                ElemTy::I64,
                Op::Select {
                    cond: is_some,
                    t_val: zero,
                    f_val: one,
                },
            );
            let out = MirVal::Either(disc, payload, Box::new(err));
            write_place(ctx, mir_fn, region, dest, out, state)?;
            return Ok(true);
        }
    }

    if method == "unwrap_or" && args.len() == 2 {
        let val = eval_operand_val(ctx, mir_fn, region, &args[0], state)?;
        let def = eval_operand_val(ctx, mir_fn, region, &args[1], state)?;
        match (val, def) {
            (MirVal::Option(is_some, payload), MirVal::Scalar(d, ty)) => {
                if let MirVal::Scalar(p, pty) = *payload
                    && pty == ty
                {
                    let sel = ctx.op(
                        region,
                        ty,
                        Op::Select {
                            cond: is_some,
                            t_val: p,
                            f_val: d,
                        },
                    );
                    write_place(ctx, mir_fn, region, dest, MirVal::Scalar(sel, ty), state)?;
                    return Ok(true);
                }
            }
            (MirVal::Either(disc, v0, _), MirVal::Scalar(d, ty)) => {
                if let MirVal::Scalar(p, pty) = *v0
                    && pty == ty
                {
                    let z = ctx.ci(region, ElemTy::I64, 0);
                    let is_ok =
                        ctx.func
                            .push_node(region, ElemTy::Bool, Op::Cmp(CmpKind::Eq, disc, z));
                    let sel = ctx.op(
                        region,
                        ty,
                        Op::Select {
                            cond: is_ok,
                            t_val: p,
                            f_val: d,
                        },
                    );
                    write_place(ctx, mir_fn, region, dest, MirVal::Scalar(sel, ty), state)?;
                    return Ok(true);
                }
            }
            _ => {}
        }
    }

    Ok(false)
}

fn deref_arg(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    state: &mut LowerState,
) -> Result<MirVal, FrontendError> {
    let val = eval_operand_val(ctx, mir_fn, region, op, state)?;
    match val {
        MirVal::PtrBox(inner) => Ok(*inner),
        MirVal::Ref(target) => Ok(state
            .locals
            .get(target)
            .and_then(|v| v.as_ref())
            .cloned()
            .unwrap_or(MirVal::Unit)),
        MirVal::PlaceRef(place) => read_place(ctx, mir_fn, region, &place, state),
        other => Ok(other),
    }
}
