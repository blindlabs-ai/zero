//! Pure integer bit-manipulation and endian-conversion MIR builtins.

use super::FnEmit;
use crate::fe::FrontendError;
use crate::fe::kernel_fe::shared::coerce_node;
use crate::ir::{CmpKind, ElemTy, Function, NodeId, Op, RegionId};

use super::super::{MirFn, MirOperand, MirPlace, MirTy};
use super::eval::{eval_operand_node, eval_operand_val};
use super::place::write_place;
use super::{LowerState, MirCtx, MirVal};

fn unsigned_counterpart(ty: ElemTy) -> Option<ElemTy> {
    const MAP: [ElemTy; 4] = [ElemTy::U8, ElemTy::U16, ElemTy::U32, ElemTy::U64];
    (ty.is_int() && ty != ElemTy::Bool).then(|| MAP[usize::from(ty.scale_shift())])
}

fn emit_byte_swap(f: &mut Function, r: RegionId, ty: ElemTy, raw: NodeId) -> Option<NodeId> {
    let uty = unsigned_counterpart(ty)?;
    let nbytes = usize::from(uty.bytes());
    if nbytes <= 1 {
        return Some(raw);
    }
    let u = coerce_node(f, r, raw, uty);
    let mask = f.ci(r, uty, 0xFF);
    let mut acc: Option<NodeId> = None;
    for i in 0..nbytes {
        let src_sh = i * 8;
        let dst_sh = (nbytes - 1 - i) * 8;
        let shifted = if src_sh == 0 {
            u
        } else {
            let s = f.ci(r, uty, src_sh as i64);
            f.op(r, uty, Op::Ushr(u, s))
        };
        let byte = f.op(r, uty, Op::BitAnd(shifted, mask));
        let placed = if dst_sh == 0 {
            byte
        } else {
            let s = f.ci(r, uty, dst_sh as i64);
            f.op(r, uty, Op::Shl(byte, s))
        };
        acc = Some(match acc {
            Some(prev) => f.op(r, uty, Op::BitOr(prev, placed)),
            None => placed,
        });
    }
    acc.map(|v| coerce_node(f, r, v, ty))
}

fn emit_rotate(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    raw: NodeId,
    amt: NodeId,
    left: bool,
    mem: &mut NodeId,
) -> Option<NodeId> {
    let uty = unsigned_counterpart(ty)?;
    let bits = i64::from(uty.bits());
    let u = if uty.bits() < 64 {
        f.op(
            r,
            uty,
            Op::Cast {
                val: raw,
                to: uty,
                signed: false,
            },
        )
    } else {
        coerce_node(f, r, raw, uty)
    };
    let sh_raw = coerce_node(f, r, amt, ElemTy::U32);
    let mask = f.ci(r, ElemTy::U32, bits - 1);
    let sh = f.op(r, ElemTy::U32, Op::BitAnd(sh_raw, mask));
    let w = f.ci(r, ElemTy::U32, bits);
    let inv_raw = f.op(r, ElemTy::U32, Op::Sub(w, sh));
    let safe_inv = f.op(r, ElemTy::U32, Op::BitAnd(inv_raw, mask));
    let g_sh = f.sassert_shift_bounds(r, mem, sh, uty.bits());
    let g_inv = f.sassert_shift_bounds(r, mem, safe_inv, uty.bits());
    let (hi_sh, lo_sh, g_hi, g_lo) = if left {
        (sh, safe_inv, g_sh, g_inv)
    } else {
        (safe_inv, sh, g_inv, g_sh)
    };
    let hi = f.op(r, uty, Op::Shl(u, hi_sh));
    f.bind_proof_guard(r, hi, g_hi);
    let lo = f.op(r, uty, Op::Ushr(u, lo_sh));
    f.bind_proof_guard(r, lo, g_lo);
    let res = f.op(r, uty, Op::BitOr(hi, lo));
    if ty.bits() < 64 {
        Some(f.op(
            r,
            ty,
            Op::Cast {
                val: res,
                to: ty,
                signed: ty.is_signed(),
            },
        ))
    } else {
        Some(coerce_node(f, r, res, ty))
    }
}

fn emit_inverted_bit_count(
    f: &mut Function,
    r: RegionId,
    ty: ElemTy,
    raw: NodeId,
    method: &str,
) -> Option<NodeId> {
    let uty = unsigned_counterpart(ty)?;
    let w = u32::from(uty.bits());
    let u = coerce_node(f, r, raw, uty);
    let u64_v = coerce_node(f, r, u, ElemTy::U64);
    let inv64 = f.op(r, ElemTy::U64, Op::BitNot(u64_v));
    if w == 64 {
        let op = match method {
            "leading_ones" => Op::Lzcnt(inv64),
            "trailing_ones" => Op::Tzcnt(inv64),
            _ => Op::Popcnt(inv64),
        };
        return Some(f.op(r, ElemTy::U32, op));
    }
    let mask_w = (1u64 << w) - 1;
    let mask_node = f.ci(r, ElemTy::U64, mask_w as i64);
    Some(match method {
        "count_zeros" => {
            let masked = f.op(r, ElemTy::U64, Op::BitAnd(inv64, mask_node));
            f.op(r, ElemTy::U32, Op::Popcnt(masked))
        }
        "trailing_ones" => {
            let hi_ones = f.ci(r, ElemTy::U64, (!mask_w) as i64);
            let padded = f.op(r, ElemTy::U64, Op::BitOr(inv64, hi_ones));
            f.op(r, ElemTy::U32, Op::Tzcnt(padded))
        }
        _ => {
            let masked = f.op(r, ElemTy::U64, Op::BitAnd(inv64, mask_node));
            let sh_node = f.ci(r, ElemTy::U64, i64::from(64 - w));
            let shifted = f.op(r, ElemTy::U64, Op::Shl(masked, sh_node));
            let sentinel = f.ci(r, ElemTy::U64, (1u64 << (63 - w)) as i64);
            let padded = f.op(r, ElemTy::U64, Op::BitOr(shifted, sentinel));
            f.op(r, ElemTy::U32, Op::Lzcnt(padded))
        }
    })
}

fn parse_num_impl_ty(callee: &str) -> Option<ElemTy> {
    let after = callee.split("<impl ").nth(1)?;
    let ty_str = after.split('>').next()?.trim();
    ElemTy::from_rust_name(ty_str).filter(|e| e.is_int() && *e != ElemTy::Bool)
}

fn extract_byte_nodes(
    f: &mut Function,
    r: RegionId,
    val: &MirVal,
    n: usize,
) -> Option<Vec<NodeId>> {
    match val {
        MirVal::Tuple(items) if items.len() == n => {
            let mut out = Vec::with_capacity(n);
            for item in items {
                let MirVal::Scalar(id, _) = item else {
                    return None;
                };
                out.push(coerce_node(f, r, *id, ElemTy::U8));
            }
            Some(out)
        }
        MirVal::ConstTable(ElemTy::U8, len, bytes) if *len == n && bytes.len() >= n => Some(
            bytes[..n]
                .iter()
                .map(|&b| f.ci(r, ElemTy::U8, i64::from(b)))
                .collect(),
        ),
        _ => None,
    }
}

pub(super) fn try_lower_bit_bytes_call(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    callee: &str,
    args: &[MirOperand],
    dest: &MirPlace,
    state: &mut LowerState,
) -> Result<bool, FrontendError> {
    if !(callee.starts_with("core::num::")
        || callee.starts_with("std::num::")
        || callee.starts_with("core::f32::")
        || callee.starts_with("std::f32::")
        || callee.starts_with("core::f64::")
        || callee.starts_with("std::f64::"))
    {
        return Ok(false);
    }
    let method = super::iter::mir_callee_method(callee);
    let little_endian = cfg!(target_endian = "little");

    if matches!(method, "from_le_bytes" | "from_be_bytes" | "from_ne_bytes") && args.len() == 1 {
        let to_ty = parse_num_impl_ty(callee).or_else(|| match mir_fn.locals.get(dest.local) {
            Some(d) => match d.ty {
                MirTy::Scalar(e) if e.is_int() && e != ElemTy::Bool => Some(e),
                _ => None,
            },
            None => None,
        });
        let Some(to_ty) = to_ty else {
            return Ok(false);
        };
        let Some(uty) = unsigned_counterpart(to_ty) else {
            return Ok(false);
        };
        let n = usize::from(uty.bytes());
        if let Ok(arg_val) = eval_operand_val(ctx, mir_fn, region, &args[0], state)
            && let Some(bytes) = extract_byte_nodes(ctx.func, region, &arg_val, n)
        {
            let is_le = method == "from_le_bytes" || (method == "from_ne_bytes" && little_endian);
            let mut acc: Option<NodeId> = None;
            for (i, b) in bytes.into_iter().enumerate() {
                let wide = coerce_node(ctx.func, region, b, uty);
                let sh = if is_le { i * 8 } else { (n - 1 - i) * 8 };
                let shifted = if sh == 0 {
                    wide
                } else {
                    let s = ctx.func.ci(region, uty, sh as i64);
                    ctx.func.op(region, uty, Op::Shl(wide, s))
                };
                acc = Some(match acc {
                    Some(prev) => ctx.func.op(region, uty, Op::BitOr(prev, shifted)),
                    None => shifted,
                });
            }
            if let Some(res) = acc {
                let final_node = coerce_node(ctx.func, region, res, to_ty);
                write_place(
                    ctx,
                    mir_fn,
                    region,
                    dest,
                    MirVal::Scalar(final_node, to_ty),
                    state,
                )?;
                return Ok(true);
            }
        }
        return Ok(false);
    }

    if matches!(method, "to_le_bytes" | "to_be_bytes" | "to_ne_bytes") && args.len() == 1 {
        let Ok(raw) = eval_operand_node(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let ty = ctx.func.nodes[raw].ty;
        let Some(uty) = unsigned_counterpart(ty) else {
            return Ok(false);
        };
        let n = usize::from(uty.bytes());
        let u = coerce_node(ctx.func, region, raw, uty);
        let is_le = method == "to_le_bytes" || (method == "to_ne_bytes" && little_endian);
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let sh = if is_le { i * 8 } else { (n - 1 - i) * 8 };
            let shifted = if sh == 0 {
                u
            } else {
                let s = ctx.func.ci(region, uty, sh as i64);
                ctx.func.op(region, uty, Op::Ushr(u, s))
            };
            let b = coerce_node(ctx.func, region, shifted, ElemTy::U8);
            vals.push(MirVal::Scalar(b, ElemTy::U8));
        }
        write_place(ctx, mir_fn, region, dest, MirVal::Tuple(vals), state)?;
        return Ok(true);
    }

    if matches!(method, "rotate_left" | "rotate_right") && args.len() == 2 {
        let Ok(raw) = eval_operand_node(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let Ok(amt) = eval_operand_node(ctx, mir_fn, region, &args[1], state) else {
            return Ok(false);
        };
        let ty = ctx.func.nodes[raw].ty;
        if let Some(res) = emit_rotate(
            ctx.func,
            region,
            ty,
            raw,
            amt,
            method == "rotate_left",
            &mut state.mem,
        ) {
            write_place(ctx, mir_fn, region, dest, MirVal::Scalar(res, ty), state)?;
            return Ok(true);
        }
        return Ok(false);
    }

    if matches!(
        method,
        "swap_bytes"
            | "to_le"
            | "from_le"
            | "to_be"
            | "from_be"
            | "leading_ones"
            | "trailing_ones"
            | "count_zeros"
            | "is_power_of_two"
    ) && args.len() == 1
    {
        let Ok(raw) = eval_operand_node(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let ty = ctx.func.nodes[raw].ty;
        if !ty.is_int() || ty == ElemTy::Bool {
            return Ok(false);
        }
        let res = match method {
            "to_le" | "from_le" if little_endian => raw,
            "to_be" | "from_be" if !little_endian => raw,
            "swap_bytes" | "to_le" | "from_le" | "to_be" | "from_be" => {
                let Some(sw) = emit_byte_swap(ctx.func, region, ty, raw) else {
                    return Ok(false);
                };
                sw
            }
            "leading_ones" | "trailing_ones" | "count_zeros" => {
                let Some(cnt) = emit_inverted_bit_count(ctx.func, region, ty, raw, method) else {
                    return Ok(false);
                };
                cnt
            }
            "is_power_of_two" if ty.is_unsigned() => {
                let z = ctx.func.ci(region, ty, 0);
                let one = ctx.func.ci(region, ty, 1);
                let nz = ctx.func.cmp(region, CmpKind::Ne, raw, z);
                let xm1 = ctx.func.op(region, ty, Op::Sub(raw, one));
                let masked = ctx.func.op(region, ty, Op::BitAnd(raw, xm1));
                let eq0 = ctx.func.cmp(region, CmpKind::Eq, masked, z);
                ctx.func.op(region, ElemTy::Bool, Op::BitAnd(nz, eq0))
            }
            _ => return Ok(false),
        };
        let out_ty = ctx.func.nodes[res].ty;
        write_place(
            ctx,
            mir_fn,
            region,
            dest,
            MirVal::Scalar(res, out_ty),
            state,
        )?;
        return Ok(true);
    }

    if method == "to_bits" && args.len() == 1 {
        let Ok(raw) = eval_operand_node(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let to = match ctx.func.nodes[raw].ty {
            ElemTy::F32 => Some(ElemTy::U32),
            ElemTy::F64 => Some(ElemTy::U64),
            _ => None,
        };
        if let Some(to) = to {
            let res = ctx.op(
                region,
                to,
                Op::Cast {
                    val: raw,
                    to,
                    signed: false,
                },
            );
            write_place(ctx, mir_fn, region, dest, MirVal::Scalar(res, to), state)?;
            return Ok(true);
        }
    }

    if method == "from_bits" && args.len() == 1 {
        let Ok(raw) = eval_operand_node(ctx, mir_fn, region, &args[0], state) else {
            return Ok(false);
        };
        let to = match (
            callee.contains("f64"),
            callee.contains("f32"),
            ctx.func.nodes[raw].ty,
        ) {
            (false, true, ElemTy::U32) => Some(ElemTy::F32),
            (true, false, ElemTy::U64) => Some(ElemTy::F64),
            _ => None,
        };
        if let Some(to) = to {
            let res = ctx.op(
                region,
                to,
                Op::Cast {
                    val: raw,
                    to,
                    signed: false,
                },
            );
            write_place(ctx, mir_fn, region, dest, MirVal::Scalar(res, to), state)?;
            return Ok(true);
        }
    }

    Ok(false)
}

pub(super) fn lower_cast_or_transmute_rvalue(
    ctx: &mut MirCtx<'_>,
    mir_fn: &MirFn,
    region: RegionId,
    op: &MirOperand,
    to: ElemTy,
    state: &mut LowerState,
    is_transmute: bool,
) -> Result<MirVal, FrontendError> {
    let mut a = eval_operand_node(ctx, mir_fn, region, op, state)?;
    let from = ctx.func.nodes[a].ty;
    if is_transmute {
        let is_bitcast_ty = |t: ElemTy| t.is_float() || (t.is_int() && t != ElemTy::Bool);
        // Directional `Bool -> U8|I8` is total and zero-extending (`false -> 0, true -> 1`);
        // reverse `U8|I8 -> Bool` is UB on bytes >= 2 and stays strictly rejected.
        let is_bool_to_byte = from == ElemTy::Bool && matches!(to, ElemTy::U8 | ElemTy::I8);
        let float_tgt_ok = !to.is_float()
            || matches!(
                (from, to),
                (ElemTy::U32 | ElemTy::F32, ElemTy::F32)
                    | (ElemTy::U64 | ElemTy::F64, ElemTy::F64)
            );
        if !is_bool_to_byte
            && (!is_bitcast_ty(from)
                || !is_bitcast_ty(to)
                || from.bits() != to.bits()
                || !float_tgt_ok)
        {
            return Err(FrontendError::new(format!(
                "bad transmute `{from:?}->{to:?}`"
            )));
        }
    } else if !(((from.is_int() || (ctx.permissive && from == ElemTy::Ptr))
        && (to.is_int() || (from.is_int() && from != ElemTy::Bool && to.is_float())))
        || (from.is_float() && to.is_float()))
    {
        return Err(FrontendError::new(format!("bad cast `{from:?}->{to:?}`")));
    }
    let mut cast_signed = from.is_signed();
    if from == ElemTy::U64 && to.is_float() {
        a = ctx.op(
            region,
            ElemTy::I64,
            Op::Cast {
                val: a,
                to: ElemTy::I64,
                signed: false,
            },
        );
        cast_signed = false;
    } else if matches!(from, ElemTy::U8 | ElemTy::U16 | ElemTy::U32) && to.is_float() {
        a = ctx.op(
            region,
            ElemTy::I64,
            Op::Cast {
                val: a,
                to: ElemTy::I64,
                signed: false,
            },
        );
        cast_signed = true;
    } else if matches!(from, ElemTy::I8 | ElemTy::I16) && to.is_float() {
        a = ctx.op(
            region,
            ElemTy::I32,
            Op::Cast {
                val: a,
                to: ElemTy::I32,
                signed: true,
            },
        );
        cast_signed = true;
    }
    let id = ctx.op(
        region,
        to,
        Op::Cast {
            val: a,
            to,
            signed: cast_signed,
        },
    );
    Ok(MirVal::Scalar(id, to))
}

pub(super) fn read_tuple_index(
    f: &mut Function,
    r: RegionId,
    items: &[MirVal],
    idx_node: NodeId,
) -> Option<MirVal> {
    if items.is_empty() {
        return None;
    }
    if let Op::ConstInt(c) = f.nodes.get(idx_node)?.op
        && let Ok(u) = usize::try_from(c)
    {
        return items.get(u).cloned();
    }
    if items.len() > 64 {
        return None;
    }
    let MirVal::Scalar(_, first_ty) = items[0] else {
        return None;
    };
    let mut ids = Vec::with_capacity(items.len());
    for item in items {
        let MirVal::Scalar(id, ty) = *item else {
            return None;
        };
        if ty != first_ty {
            return None;
        }
        ids.push(id);
    }
    let len_node = f.ci(r, ElemTy::U64, items.len() as i64);
    let idx_u64 = coerce_node(f, r, idx_node, ElemTy::U64);
    let safe_idx = f.op(
        r,
        ElemTy::U64,
        Op::BoundsCheck {
            idx: idx_u64,
            len: len_node,
        },
    );
    let mut acc = *ids.last()?;
    for (i, &id) in ids.iter().enumerate().rev().skip(1) {
        let ci = f.ci(r, ElemTy::U64, i as i64);
        let eq = f.cmp(r, CmpKind::Eq, safe_idx, ci);
        acc = f.op(
            r,
            first_ty,
            Op::Select {
                cond: eq,
                t_val: id,
                f_val: acc,
            },
        );
    }
    Some(MirVal::Scalar(acc, first_ty))
}
